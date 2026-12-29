#!/usr/bin/env python3
"""
Non-AI Camera Sensor & Lens Dust Removal CLI (Physical Flat-Field + Wavelet Biharmonic/Neumann PDE).

Strictly deterministic image processing — ZERO generative AI / neural networks.

Subcommands:
  calibrate   Build multi-frame parallax-aligned RAW flat-field model (+ optional RAW->JPG distortion).
  clean-raw   Batch-clean RAW files (NEF/ARW/CR2/CR3/DNG/RAF/ORF/RW2) into standard Bayer DNGs.
  clean-jpg   Batch-clean JPG/PNG/TIFF files (with optional paired RAW tone-curve & distortion alignment).
  single      Clean a single photo without a multi-frame calibration stack.
  preview     Generate before/after and mask diagnostic previews for a single photo.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    grey_closing,
    label,
    map_coordinates,
    uniform_filter,
    zoom,
)
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

RAW_EXTS = {".nef", ".arw", ".cr2", ".cr3", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# General Utilities & Metadata Readers
# ---------------------------------------------------------------------------
def extract_number(path: str) -> Optional[int]:
    m = re.search(r"(\d+)(?=\.[^.]+$)", os.path.basename(path))
    return int(m.group(1)) if m else None


def collect_files(folder: str, exts: set, start: Optional[int], end: Optional[int]) -> List[str]:
    all_files = sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in exts
    )
    if start is None and end is None:
        return all_files
    out = []
    for p in all_files:
        n = extract_number(p)
        if n is None:
            continue
        if start is not None and n < start:
            continue
        if end is not None and n > end:
            continue
        out.append(p)
    return out


def find_matching_raw(jpg_path: str, raw_dir: Optional[str]) -> Optional[str]:
    if not raw_dir or not os.path.isdir(raw_dir):
        return None
    stem = os.path.splitext(os.path.basename(jpg_path))[0]
    for ext in RAW_EXTS:
        for cand_ext in (ext, ext.upper()):
            cand = os.path.join(raw_dir, stem + cand_ext)
            if os.path.exists(cand):
                return cand
    return None


def read_raw_exif(path: str) -> dict:
    import tifffile

    meta = {
        "make": "CAMERA",
        "model": "RAW",
        "orient": 1,
        "datetime": "",
        "fn": 16.0,
        "fl": 50.0,
    }
    try:
        with tifffile.TiffFile(path) as tif:
            p0 = tif.pages[0]
            if "Make" in p0.tags:
                meta["make"] = str(p0.tags["Make"].value).strip()
            if "Model" in p0.tags:
                meta["model"] = str(p0.tags["Model"].value).strip()
            if "Orientation" in p0.tags:
                meta["orient"] = int(p0.tags["Orientation"].value)
            if "DateTime" in p0.tags:
                meta["datetime"] = str(p0.tags["DateTime"].value).strip()
            if "ExifTag" in p0.tags:
                exif = p0.tags["ExifTag"].value
                if "FNumber" in exif:
                    fn = exif["FNumber"]
                    meta["fn"] = round(fn[0] / fn[1], 1) if isinstance(fn, tuple) and fn[1] else float(fn)
                if "FocalLength" in exif:
                    fl = exif["FocalLength"]
                    meta["fl"] = round(fl[0] / fl[1], 1) if isinstance(fl, tuple) and fl[1] else float(fl)
    except Exception:
        pass
    return meta


def read_img_exif(im: Image.Image) -> Tuple[float, float, int]:
    exif = im.getexif()
    orient = int(exif.get(274, 1))
    exif_ifd = exif.get_ifd(0x8769)
    fn = round(float(exif_ifd.get(33437, 16.0)), 1)
    fl = round(float(exif_ifd.get(37386, 50.0)), 1)
    return fn, fl, orient


def fast_blur(arr: np.ndarray, k: int = 61) -> np.ndarray:
    return uniform_filter(uniform_filter(arr, size=k, mode="nearest"), size=k, mode="nearest")


def warp_radial(img: np.ndarray, scale: float, order: int = 1) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return img.copy()
    h, w = img.shape
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy = (np.arange(h, dtype=np.float32) - cy) * scale + cy
    xx = (np.arange(w, dtype=np.float32) - cx) * scale + cx
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    return map_coordinates(img, [gy, gx], order=order, mode="nearest")


def richardson_lucy_gaussian(img: np.ndarray, sigma: float, n_iter: int = 9) -> np.ndarray:
    est = np.maximum(img.copy(), 1e-6)
    for _ in range(n_iter):
        conv = gaussian_filter(est, sigma=sigma) + 1e-7
        est = est * gaussian_filter(img / conv, sigma=sigma)
    return est


def build_aperture_t_map(log_t_ref: np.ndarray, feather: np.ndarray, fn_ref: float, fn_target: float) -> np.ndarray:
    """Physically adapt reference-aperture dust map to target F-number via PSF deconvolution/convolution."""
    A_ref = np.clip(1.0 - np.exp(log_t_ref), 0.0, 0.99)
    ratio = fn_target / max(fn_ref, 1.0)
    if abs(ratio - 1.0) < 0.08:
        A_out = A_ref
    elif ratio > 1.0:
        # Narrower aperture (e.g. f/22 from f/16): sharper & deeper shadow via RL deconvolution
        sig = float(np.clip(3.8 * (ratio - 1.0) / 0.375, 1.2, 5.0))
        A_out = np.clip(richardson_lucy_gaussian(A_ref, sigma=sig, n_iter=9), 0.0, 0.85) * (feather > 0.01)
    else:
        # Wider aperture (e.g. f/10 or f/5 from f/16): wider & softer shadow via Gaussian convolution
        inv_r = fn_ref / max(fn_target, 1.0)
        sig = float(np.clip(8.5 * (inv_r - 1.0) / 0.6, 1.5, 25.0))
        A_out = gaussian_filter(A_ref, sigma=sig)
    return np.clip(1.0 - A_out, 0.12, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Core PDE Solver: 4th-Order Biharmonic (∇⁴u = 0) + Neumann-at-Ridge Laplace
# ---------------------------------------------------------------------------
def solve_pde_patch_neumann(
    patch: np.ndarray,
    mask_bool: np.ndarray,
    invalid_boundary_bool: np.ndarray,
) -> np.ndarray:
    """
    Hybrid exact sparse PDE solver on a 2D multi-channel patch (H, W, C):
    - Open sky/clouds (not touching invalid_boundary_bool):
      13-point 4th-order Biharmonic equation (∇⁴u = 0), matching both value and gradient.
    - Dust touching sharp subject edges (snow ridge, roof, bird shield):
      5-point Laplace equation (∇²u = 0) with homogeneous Neumann BC (∂u/∂n = 0) on
      invalid_boundary_bool so only clean sky Dirichlet pixels are read (zero ringing/bleed).
    """
    H, W, C = patch.shape
    ys, xs = np.where(mask_bool)
    n = len(ys)
    if n == 0:
        return patch

    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)

    near_invalid = np.any(binary_dilation(mask_bool, iterations=3) & invalid_boundary_bool)
    A = lil_matrix((n, n), dtype=np.float64)
    b = np.zeros((n, C), dtype=np.float64)

    if near_invalid:
        n_dirichlet = 0
        for k in range(n):
            y, x = int(ys[k]), int(xs[k])
            deg = 0.0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W:
                    nb = idx_map[ny, nx]
                    if nb >= 0:
                        deg += 1.0
                        A[k, nb] = -1.0
                    elif not invalid_boundary_bool[ny, nx]:
                        deg += 1.0
                        b[k] += patch[ny, nx]
                        n_dirichlet += 1
            if deg == 0.0:
                A[k, k] = 1.0
                b[k] = patch[y, x]
            else:
                A[k, k] = deg
        if n_dirichlet < 3:
            return patch
    else:
        stencil = [
            (0, 0, 20.0),
            (-1, 0, -8.0), (1, 0, -8.0), (0, -1, -8.0), (0, 1, -8.0),
            (-1, -1, 2.0), (-1, 1, 2.0), (1, -1, 2.0), (1, 1, 2.0),
            (-2, 0, 1.0), (2, 0, 1.0), (0, -2, 1.0), (0, 2, 1.0),
        ]
        for k in range(n):
            y, x = int(ys[k]), int(xs[k])
            if y < 2 or y >= H - 2 or x < 2 or x >= W - 2:
                deg = 0.0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        deg += 1.0
                        nb = idx_map[ny, nx]
                        if nb >= 0:
                            A[k, nb] = -1.0
                        else:
                            b[k] += patch[ny, nx]
                A[k, k] = deg
            else:
                for dy, dx, c_val in stencil:
                    ny, nx = y + dy, x + dx
                    if dy == 0 and dx == 0:
                        A[k, k] = c_val
                    else:
                        nb = idx_map[ny, nx]
                        if nb >= 0:
                            A[k, nb] = c_val
                        else:
                            b[k] -= c_val * patch[ny, nx]

    sol = spsolve(A.tocsr(), b)
    if sol.ndim == 1:
        sol = sol[:, None]
    if not np.all(np.isfinite(sol)):
        return patch
    out = patch.copy()
    out[ys, xs] = sol
    return out


# ---------------------------------------------------------------------------
# Smooth-Sky Faint-Dust Detector + Subject/Bird Shield (Shared for RAW & JPG)
# ---------------------------------------------------------------------------
def build_sky_dust_and_shields(
    lum_disp: np.ndarray,
    sat_mask: np.ndarray,
    T_prior: Optional[np.ndarray],
    bth_thresh: float = 0.0110,
    enable_sky_detect: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      solid_sky_mask: bool mask of dust spots/fibers in smooth sky/near-ridge for wavelet-PDE repair
      invalid_pde_boundary: bool mask of sharp subjects & birds excluded from PDE Dirichlet boundary
      bird_shield: bool mask of protected dark silhouettes/birds (for mask visualization)
    """
    lum_sm = gaussian_filter(lum_disp, sigma=1.5)
    gx = np.abs(np.diff(lum_sm, axis=1, prepend=lum_sm[:, :1]))
    gy = np.abs(np.diff(lum_sm, axis=0, prepend=lum_sm[:1, :]))
    grad_mag = np.hypot(gx, gy)

    gx_raw = np.abs(np.diff(lum_disp, axis=1, prepend=lum_disp[:, :1]))
    gy_raw = np.abs(np.diff(lum_disp, axis=0, prepend=lum_disp[:1, :]))
    grad_raw = np.hypot(gx_raw, gy_raw)

    if T_prior is not None:
        known_dust_area = binary_dilation(T_prior < 0.96, iterations=6)
    else:
        known_dust_area = np.zeros_like(lum_disp, dtype=bool)

    sharp_edges = ((grad_mag > 0.032) | (grad_raw > 0.068)) & (~known_dust_area)

    sky_bg = uniform_filter(lum_sm, size=61, mode="nearest")
    dark_bird_like = (
        ((lum_sm < sky_bg * 0.72) & binary_dilation(grad_mag > 0.024, iterations=4))
        | ((lum_disp < sky_bg * 0.78) & (grad_raw > 0.048))
    ) & (~known_dust_area)
    bird_shield = binary_dilation(dark_bird_like, iterations=12)

    tex_energy = uniform_filter(grad_mag, size=35, mode="nearest")
    ridge_wall = binary_dilation(sharp_edges, iterations=1) | bird_shield
    invalid_pde_boundary = binary_dilation(sharp_edges, iterations=3) | bird_shield
    smooth_sky_zone = (
        (~binary_dilation(sharp_edges, iterations=6))
        & (~bird_shield)
        & (~binary_dilation(sat_mask, iterations=4))
        & (tex_energy < 0.010)
    )

    faint_mask = np.zeros_like(lum_disp, dtype=bool)
    fiber_tail = np.zeros_like(lum_disp, dtype=bool)
    prior_solid = (
        binary_fill_holes(binary_dilation(T_prior < 0.988, iterations=6))
        if T_prior is not None
        else np.zeros_like(lum_disp, dtype=bool)
    )

    if enable_sky_detect:
        lum_for_det = gaussian_filter(lum_disp, sigma=2.0)
        valid_sky = (~binary_dilation(sharp_edges, iterations=4)).astype(np.float32)
        denom_sky = np.maximum(gaussian_filter(valid_sky, sigma=35.0), 1e-4)
        sky_trend = gaussian_filter(lum_for_det * valid_sky, sigma=35.0) / denom_sky
        resid = lum_for_det - sky_trend

        bth = grey_closing(resid, size=(27, 27)) - resid
        bth_wide = grey_closing(resid, size=(43, 43)) - resid

        bth_w_thresh = bth_thresh * 1.23
        faint_seed = smooth_sky_zone & ((bth > bth_thresh) | (bth_wide > bth_w_thresh)) & (resid < -bth_thresh * 0.50)
        faint_grow = smooth_sky_zone & ((bth > bth_thresh * 0.45) | (bth_wide > bth_w_thresh * 0.48)) & (resid < -bth_thresh * 0.22)

        lbl_f, _ = label(binary_closing(faint_grow, iterations=2))
        for i, slc in enumerate(find_objects(lbl_f), 1):
            if slc is None:
                continue
            m = lbl_f[slc] == i
            if 8 <= int(np.sum(m)) <= 3000 and int(np.sum(faint_seed[slc] & m)) >= 4:
                faint_mask[slc] |= binary_fill_holes(m)

        if T_prior is not None:
            fiber_tail = (~ridge_wall) & (bth > 0.007) & (resid < -0.004) & binary_dilation(prior_solid, iterations=18)

    sky_dust_mask = binary_dilation(faint_mask | prior_solid | fiber_tail, iterations=5) & (~ridge_wall)
    lbl_s, _ = label(sky_dust_mask)
    solid_sky_mask = np.zeros_like(sky_dust_mask)
    for i, slc in enumerate(find_objects(lbl_s), 1):
        if slc is None:
            continue
        m = lbl_s[slc] == i
        if int(np.sum(m)) >= 10:
            solid_sky_mask[slc] |= binary_fill_holes(m) & (~ridge_wall[slc])

    return solid_sky_mask, invalid_pde_boundary, bird_shield


def repair_low_freq_pde(
    I_low_half: np.ndarray,
    solid_sky_mask: np.ndarray,
    invalid_pde_boundary: np.ndarray,
) -> Tuple[np.ndarray, int]:
    H, W = solid_sky_mask.shape
    I_low_rep = I_low_half.copy()
    lbl_b, _ = label(solid_sky_mask)
    n_zones = 0
    for i, slc in enumerate(find_objects(lbl_b), 1):
        if slc is None:
            continue
        y0, y1 = max(0, slc[0].start - 8), min(H, slc[0].stop + 8)
        x0, x1 = max(0, slc[1].start - 8), min(W, slc[1].stop + 8)
        sub_m = lbl_b[y0:y1, x0:x1] == i
        sub_inv = invalid_pde_boundary[y0:y1, x0:x1]
        sub_patch = I_low_rep[y0:y1, x0:x1].astype(np.float64)
        solved = solve_pde_patch_neumann(sub_patch, sub_m, sub_inv)
        I_low_rep[y0:y1, x0:x1][sub_m] = solved[sub_m].astype(np.float32)
        n_zones += 1
    return I_low_rep, n_zones


# ---------------------------------------------------------------------------
# Subcommand 1: calibrate (Multi-Frame RAW Dust + Parallax + RAW->JPG Distortion)
# ---------------------------------------------------------------------------
def cmd_calibrate(args: argparse.Namespace) -> None:
    import rawpy

    t0 = time.time()
    raw_files = collect_files(args.raw_dir, RAW_EXTS, args.start, args.end)
    if len(raw_files) < 5:
        sys.exit(f"ERROR: Need at least 5 RAW files for multi-frame calibration, found {len(raw_files)}.")

    # Inspect F-numbers & focal lengths
    records = []
    for p in raw_files:
        meta = read_raw_exif(p)
        records.append((p, meta["fn"], meta["fl"]))

    fn_counts = Counter(r[1] for r in records)
    fn_ref = float(args.ref_fnumber) if args.ref_fnumber else fn_counts.most_common(1)[0][0]
    ref_recs = [r for r in records if abs(r[1] - fn_ref) < 0.6]
    print(f"[calibrate] {len(raw_files)} RAWs found; reference aperture f/{fn_ref} (n={len(ref_recs)})", flush=True)

    # Load half-res linear log luminance for all reference-aperture RAWs
    logs, sats, fls = [], [], []
    raw_h, raw_w = 0, 0
    for p, fn, fl in ref_recs:
        with rawpy.imread(p) as raw:
            vis = raw.raw_image_visible.astype(np.float32)
            raw_h, raw_w = vis.shape
            bl = float(np.mean(raw.black_level_per_channel))
            wl = float(raw.white_level)
            img = (vis[0::2, 0::2] + vis[0::2, 1::2] + vis[1::2, 0::2] + vis[1::2, 1::2]) * 0.25 - bl
            img = np.clip(img, 1.0, wl - bl)
        logs.append(np.log(img))
        sats.append((img > (wl - bl) * 0.92) | (img < 20.0))
        fls.append(fl)

    H, W = logs[0].shape
    cy0, cx0 = (H - 1) * 0.5, (W - 1) * 0.5

    # Pass 0: Unaligned high-pass median to discover outer anchor dust spots for zoom parallax calibration
    hps0 = []
    for lg, st in zip(logs, sats):
        hp = lg - fast_blur(lg, k=61)
        hp[st] = 0.0
        hps0.append(hp)
    med0 = np.median(np.stack(hps0, axis=0), axis=0)
    med0_sm = gaussian_filter(med0, 1.0)

    # Auto-fit radial exit-pupil parallax s(fl) if focal lengths span > 15%
    fl_arr = np.array(fls, dtype=np.float64)
    fl_min, fl_max = float(fl_arr.min()), float(fl_arr.max())
    if fl_max > fl_min * 1.15 and len(ref_recs) >= 10:
        # Pick up to 8 strongest outer dust spots (r > 0.35 * r_max) as parallax anchors
        yy, xx = np.mgrid[0:H, 0:W]
        r_norm = np.hypot(yy - cy0, xx - cx0) / np.hypot(cy0, cx0)
        cand_m = (med0_sm < -0.025) & (r_norm > 0.35)
        lbl_a, _ = label(cand_m)
        anchors = []
        for i, slc in enumerate(find_objects(lbl_a), 1):
            if slc is None:
                continue
            m = lbl_a[slc] == i
            if int(np.sum(m)) >= 4:
                val = float(med0_sm[slc][m].min())
                cy = int((slc[0].start + slc[0].stop) * 0.5)
                cx = int((slc[1].start + slc[1].stop) * 0.5)
                anchors.append((val, cy, cx))
        anchors.sort()
        anchors = [(y, x) for _, y, x in anchors[:8]]

        # Build up to 5 focal-length quantile bins
        edges = np.unique(np.quantile(fl_arr, np.linspace(0, 1, 6)))
        if len(edges) >= 3 and len(anchors) >= 2:
            bin_meds, bin_fls = [], []
            for bi in range(len(edges) - 1):
                lo, hi = edges[bi], edges[bi + 1]
                idxs = [k for k, fl in enumerate(fls) if (lo <= fl <= hi if bi == len(edges) - 2 else lo <= fl < hi)]
                if len(idxs) >= 2:
                    bin_meds.append(gaussian_filter(np.median(np.stack([hps0[k] for k in idxs], axis=0), axis=0), 1.0))
                    bin_fls.append(float(np.mean([fls[k] for k in idxs])))
            ref_idx = len(bin_meds) // 2

            def find_peak(m_img, ye, xe, rad=28):
                y0, y1 = max(0, ye - rad), min(H, ye + rad)
                x0, x1 = max(0, xe - rad), min(W, xe + rad)
                patch = -m_img[y0:y1, x0:x1]
                iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
                return y0 + iy, x0 + ix, float(patch[iy, ix])

            ref_pos = [find_peak(bin_meds[ref_idx], y, x) for y, x in anchors]
            raw_fl_knots = np.array(bin_fls, dtype=np.float64)
            raw_s_knots = []
            for bm in bin_meds:
                ratios = []
                for (ry, rx, rv), (ye, xe) in zip(ref_pos, anchors):
                    y, x, v = find_peak(bm, int(ry), int(rx))
                    if v > 0.020 and rv > 0.020:
                        ratios.append(np.hypot(y - cy0, x - cx0) / max(np.hypot(ry - cy0, rx - cx0), 1.0))
                raw_s_knots.append(float(np.median(ratios)) if ratios else 1.0)
            raw_s_knots = np.array(raw_s_knots, dtype=np.float64)
            print(f"[calibrate] Exit-pupil parallax knots: fl={np.round(raw_fl_knots,1)} -> s={np.round(raw_s_knots,5)}", flush=True)
        else:
            raw_fl_knots = np.array([fl_min, fl_max], dtype=np.float64)
            raw_s_knots = np.array([1.0, 1.0], dtype=np.float64)
    else:
        raw_fl_knots = np.array([fl_min, fl_max + 1.0], dtype=np.float64)
        raw_s_knots = np.array([1.0, 1.0], dtype=np.float64)

    # Pass 1: Parallax-aligned robust Z-score
    logs_w, sats_w, hps1 = [], [], []
    for lg, st, fl in zip(logs, sats, fls):
        s = float(np.interp(fl, raw_fl_knots, raw_s_knots))
        lw = warp_radial(lg, s, order=1)
        sw = warp_radial(st.astype(np.float32), s, order=1) > 0.2
        hp = lw - fast_blur(lw, k=61)
        hp[sw] = 0.0
        logs_w.append(lw)
        sats_w.append(sw)
        hps1.append(hp)

    stack = np.stack(hps1, axis=0)
    N = stack.shape[0]
    med = np.median(stack, axis=0)
    mad = np.median(np.abs(stack - med[None, :, :]), axis=0)
    z_sm = gaussian_filter(med / ((1.4826 * mad + 1e-4) / np.sqrt(N)), sigma=1.0)
    med_sm = gaussian_filter(med, sigma=1.0)

    seed = (z_sm < -4.8) & (med_sm < -0.012)
    grow = (z_sm < -3.0) & (med_sm < -0.008)
    lbl_g, _ = label(grow)
    clean_core = np.zeros_like(seed)
    n_spots = 0
    for i, slc in enumerate(find_objects(lbl_g), 1):
        if slc is None:
            continue
        m = lbl_g[slc] == i
        n_seed = int(np.sum(seed[slc] & m))
        if n_seed >= 3 or (n_seed >= 1 and float(z_sm[slc][m].min()) < -6.0):
            clean_core[slc] |= m
            n_spots += 1

    core_fused = binary_closing(clean_core, iterations=8)
    dil = binary_dilation(core_fused, iterations=14)
    inv_m = (~dil).astype(np.float32)

    # Pass 2: Halo-free transmission via masked normalized convolution
    hps2 = []
    for lw, sw in zip(logs_w, sats_w):
        valid = inv_m * (~sw).astype(np.float32)
        denom = np.maximum(fast_blur(valid, k=61), 1e-4)
        bg = fast_blur(lw * valid, k=61) / denom
        hp = lw - bg
        hp[sw] = 0.0
        hps2.append(hp)

    med2 = np.median(np.stack(hps2, axis=0), axis=0)
    feather = np.clip(gaussian_filter(binary_dilation(core_fused, iterations=10).astype(np.float32), sigma=3.5) * 1.25, 0.0, 1.0)
    log_t_ref = np.minimum(gaussian_filter(med2, sigma=0.7), 0.0) * feather
    print(f"[calibrate] Isolated {n_spots} multi-frame dust spots/fibers (min T={np.exp(log_t_ref.min()):.3f})", flush=True)

    # Optional: Calibrate RAW->JPG in-camera lens distortion curve (k1(fl), k2(fl))
    dist_fl = np.array([fl_min, fl_max + 1.0], dtype=np.float64)
    dist_k1 = np.array([1.0, 1.0], dtype=np.float64)
    dist_k2 = np.array([0.0, 0.0], dtype=np.float64)
    crop_margins = np.array([0, 0, raw_h, raw_w], dtype=np.int32)

    if args.jpg_dir and os.path.isdir(args.jpg_dir):
        pairs = []
        for p, fn, fl in records:
            stem = os.path.splitext(os.path.basename(p))[0]
            for ext in (".JPG", ".jpg", ".JPEG", ".jpeg"):
                jp = os.path.join(args.jpg_dir, stem + ext)
                if os.path.exists(jp):
                    pairs.append((fl, p, jp))
                    break
        if pairs:
            pairs.sort(key=lambda x: x[0])
            # Pick up to 7 evenly spaced focal-length pairs
            sel_idxs = np.unique(np.linspace(0, len(pairs) - 1, min(7, len(pairs))).astype(int))
            d_fl, d_k1, d_k2 = [], [], []
            for si in sel_idxs:
                fl_p, rp, jp = pairs[si]
                with rawpy.imread(rp) as raw:
                    vis = raw.raw_image_visible.astype(np.float32)
                    bl = float(np.mean(raw.black_level_per_channel))
                    ct = int(raw.sizes.crop_top_margin)
                    cl = int(raw.sizes.crop_left_margin)
                    ch = int(raw.sizes.crop_height)
                    cw = int(raw.sizes.crop_width)
                    crop_margins = np.array([ct, cl, ch, cw], dtype=np.int32)
                    r_img = ((vis[0::2, 0::2] + vis[0::2, 1::2] + vis[1::2, 0::2] + vis[1::2, 1::2]) * 0.25 - bl)
                    r_img = r_img[ct // 2 : (ct + ch) // 2, cl // 2 : (cl + cw) // 2]
                    r_log = np.log(np.clip(r_img, 1.0, 1e6))
                    r_edge = gaussian_filter(
                        np.abs(np.diff(r_log, axis=1, prepend=r_log[:, :1]))
                        + np.abs(np.diff(r_log, axis=0, prepend=r_log[:1, :])),
                        1.5,
                    )
                with Image.open(jp) as im:
                    arr = np.array(im.resize((r_edge.shape[1], r_edge.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
                    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
                    lum = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
                    j_log = np.log(np.clip(lum, 1e-4, 1.0))
                    j_edge = gaussian_filter(
                        np.abs(np.diff(j_log, axis=1, prepend=j_log[:, :1]))
                        + np.abs(np.diff(j_log, axis=0, prepend=j_log[:1, :])),
                        1.5,
                    )
                hj, wj = j_edge.shape
                cyj, cxj = (hj - 1) * 0.5, (wj - 1) * 0.5
                ys, xs = np.where(j_edge > np.percentile(j_edge, 99.5))
                vj = j_edge[ys, xs]
                vj /= np.linalg.norm(vj) + 1e-8
                dy, dx = ys.astype(np.float32) - cyj, xs.astype(np.float32) - cxj
                r2n = (dy * dy + dx * dx) / (cyj * cyj + cxj * cxj)

                best_c, best_p = -1e9, (1.0, 0.0)
                for k1 in np.linspace(0.955, 1.025, 36):
                    for k2 in np.linspace(-0.04, 0.04, 33):
                        fac = k1 + k2 * r2n
                        s = map_coordinates(r_edge, [dy * fac + cyj, dx * fac + cxj], order=1, mode="nearest")
                        c = float(np.dot(s, vj)) / (np.linalg.norm(s) + 1e-8)
                        if c > best_c:
                            best_c, best_p = c, (k1, k2)
                k1_0, k2_0 = best_p
                for k1 in np.linspace(k1_0 - 0.004, k1_0 + 0.004, 17):
                    for k2 in np.linspace(k2_0 - 0.005, k2_0 + 0.005, 21):
                        fac = k1 + k2 * r2n
                        s = map_coordinates(r_edge, [dy * fac + cyj, dx * fac + cxj], order=1, mode="nearest")
                        c = float(np.dot(s, vj)) / (np.linalg.norm(s) + 1e-8)
                        if c > best_c:
                            best_c, best_p = c, (k1, k2)
                d_fl.append(fl_p)
                d_k1.append(best_p[0])
                d_k2.append(best_p[1])
                print(f"[calibrate] RAW->JPG distortion fl={fl_p:5.1f}mm: k1={best_p[0]:.5f}, k2={best_p[1]:+.5f} (corr={best_c:.4f})", flush=True)
            dist_fl = np.array(d_fl, dtype=np.float64)
            dist_k1 = np.array(d_k1, dtype=np.float64)
            dist_k2 = np.array(d_k2, dtype=np.float64)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_model)), exist_ok=True)
    np.savez_compressed(
        args.out_model,
        log_t_ref=log_t_ref.astype(np.float32),
        feather=feather.astype(np.float32),
        fn_ref=np.array([fn_ref], dtype=np.float64),
        raw_fl_knots=raw_fl_knots,
        raw_s_knots=raw_s_knots,
        dist_fl=dist_fl,
        dist_k1=dist_k1,
        dist_k2=dist_k2,
        crop_margins=crop_margins,
    )
    print(f"[OK] Saved calibration model to {args.out_model} in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Subcommand 2: clean-raw (Batch RAW -> 14/16-bit Bayer DNG)
# ---------------------------------------------------------------------------
def to_srational(vals, denom=10000):
    out = []
    for v in vals:
        out.extend([int(round(float(v) * denom)), denom])
    return tuple(out)


def to_rational(vals, denom=1000000):
    out = []
    for v in vals:
        out.extend([int(round(float(v) * denom)), denom])
    return tuple(out)


def cmd_clean_raw(args: argparse.Namespace) -> None:
    import rawpy
    import tifffile

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    raw_files = collect_files(args.raw_dir, RAW_EXTS, args.start, args.end)
    if not raw_files:
        sys.exit(f"ERROR: No RAW files found in {args.raw_dir}")

    model = np.load(args.model) if args.model else None
    t_cache: Dict[float, np.ndarray] = {}

    for idx, nef_path in enumerate(raw_files, 1):
        meta = read_raw_exif(nef_path)
        fn, fl = meta["fn"], meta["fl"]

        with rawpy.imread(nef_path) as raw:
            bayer = raw.raw_image_visible.copy()
            bl_per_ch = tuple(int(x) for x in raw.black_level_per_channel)
            wl_val = int(raw.white_level)
            M_xyz2cam = raw.rgb_xyz_matrix[:3, :3].copy().astype(np.float64)
            wb = np.array(raw.camera_whitebalance[:3], dtype=np.float64)
            cmap = {ord("R"): 0, ord("G"): 1, ord("B"): 2}
            cfa_bytes = bytes([cmap[raw.color_desc[i]] for i in raw.raw_pattern.flatten()])
            crop_left = int(raw.sizes.crop_left_margin)
            crop_top = int(raw.sizes.crop_top_margin)
            crop_w = int(raw.sizes.crop_width)
            crop_h = int(raw.sizes.crop_height)

        bl_val = float(bl_per_ch[0])
        planes = np.stack(
            [
                bayer[0::2, 0::2].astype(np.float32) - bl_val,
                bayer[0::2, 1::2].astype(np.float32) - bl_val,
                bayer[1::2, 0::2].astype(np.float32) - bl_val,
                bayer[1::2, 1::2].astype(np.float32) - bl_val,
            ],
            axis=2,
        )
        H_r, W_r = planes.shape[:2]

        T_prior = None
        if model is not None:
            fn_key = round(fn, 1)
            if fn_key not in t_cache:
                t_cache[fn_key] = build_aperture_t_map(
                    model["log_t_ref"], model["feather"], float(model["fn_ref"][0]), fn_key
                )
            s_raw = float(np.interp(fl, model["raw_fl_knots"], model["raw_s_knots"]))
            T_prior = warp_radial(t_cache[fn_key], 1.0 / s_raw, order=1)
            if T_prior.shape != (H_r, W_r):
                T_prior = zoom(T_prior, (H_r / T_prior.shape[0], W_r / T_prior.shape[1]), order=1)

        sat_mask = np.max(planes, axis=2) > (wl_val - bl_val) * 0.92
        wb_norm = wb / max(wb[1], 1e-6)
        lum_lin = (
            0.299 * np.clip(planes[:, :, 0] * wb_norm[0], 0.0, None)
            + 0.587 * np.clip(0.5 * (planes[:, :, 1] + planes[:, :, 2]), 0.0, None)
            + 0.114 * np.clip(planes[:, :, 3] * wb_norm[2], 0.0, None)
        )
        lum_disp = np.clip(lum_lin / (float(np.percentile(lum_lin, 99.5)) + 1e-3), 0.0, 1.0) ** (1.0 / 2.2)

        if fn < args.skip_f_below:
            planes_final = planes.copy()
            if T_prior is not None:
                valid_px = (T_prior < 0.999) & (~sat_mask)
                planes_final[valid_px] = np.maximum(planes[valid_px], 0.0) / T_prior[valid_px][:, None]
                pct_mod = float(np.sum(valid_px)) / T_prior.size * 100.0
            else:
                pct_mod = 0.0
            n_zones = 0
        else:
            solid_sky_mask, invalid_pde, _ = build_sky_dust_and_shields(
                lum_disp,
                sat_mask,
                T_prior,
                bth_thresh=args.bth_thresh,
                enable_sky_detect=not args.no_sky_detect,
            )
            if T_prior is not None:
                T_subj = np.where(solid_sky_mask | sat_mask, 1.0, T_prior)
                planes_base = np.where((T_subj < 0.999)[:, :, None], np.maximum(planes, 0.0) / T_subj[:, :, None], planes)
                mod_mask = (T_subj < 0.999) | solid_sky_mask
            else:
                planes_base = planes
                mod_mask = solid_sky_mask

            sig_half = args.wavelet_sigma * 0.5
            I_low = gaussian_filter(planes_base, sigma=(sig_half, sig_half, 0.0))
            I_low_rep, n_zones = repair_low_freq_pde(I_low, solid_sky_mask, invalid_pde)
            delta_low = I_low_rep - I_low
            planes_final = planes.copy()
            planes_final[mod_mask] = planes_base[mod_mask] + delta_low[mod_mask]
            pct_mod = float(np.sum(mod_mask)) / (H_r * W_r) * 100.0

        bayer_clean = bayer.copy()
        bayer_clean[0::2, 0::2] = np.clip(np.round(planes_final[:, :, 0] + bl_val), 0, wl_val).astype(np.uint16)
        bayer_clean[0::2, 1::2] = np.clip(np.round(planes_final[:, :, 1] + bl_val), 0, wl_val).astype(np.uint16)
        bayer_clean[1::2, 0::2] = np.clip(np.round(planes_final[:, :, 2] + bl_val), 0, wl_val).astype(np.uint16)
        bayer_clean[1::2, 1::2] = np.clip(np.round(planes_final[:, :, 3] + bl_val), 0, wl_val).astype(np.uint16)

        as_shot = wb[1] / wb
        as_shot = as_shot / np.max(as_shot)
        extratags = [
            (254, 4, 1, 0, True),
            (271, 2, 0, meta["make"], True),
            (272, 2, 0, meta["model"], True),
            (274, 3, 1, meta["orient"], True),
            (33421, 3, 2, (2, 2), True),
            (33422, 1, 4, cfa_bytes, True),
            (50706, 1, 4, (1, 4, 0, 0), True),
            (50707, 1, 4, (1, 1, 0, 0), True),
            (50708, 2, 0, f"{meta['make']} {meta['model']}", True),
            (50710, 1, 3, (0, 1, 2), True),
            (50711, 3, 1, 1, True),
            (50713, 3, 2, (2, 2), True),
            (50714, 3, 4, bl_per_ch, True),
            (50717, 3, 1, wl_val, True),
            (50719, 4, 2, (crop_left, crop_top), True),
            (50720, 4, 2, (crop_w, crop_h), True),
            (50721, 10, 9, to_srational(M_xyz2cam.flatten()), True),
            (50728, 5, 3, to_rational(as_shot), True),
            (50778, 3, 1, 21, True),
        ]
        if meta["datetime"]:
            extratags.append((306, 2, 0, meta["datetime"], True))

        stem = os.path.splitext(os.path.basename(nef_path))[0]
        out_path = os.path.join(args.out_dir, f"{stem}.dng")
        tifffile.imwrite(out_path, bayer_clean, photometric=32803, compression=None, extratags=extratags)
        print(f"[{idx:2d}/{len(raw_files)}] {stem}.dng (F={fn}, fl={int(fl)}mm, zones={n_zones:3d}, mod={pct_mod:.2f}%)", flush=True)

    print(f"[OK] Cleaned {len(raw_files)} RAWs -> {args.out_dir} in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Tone-Curve & Distortion Helpers for JPG/PNG/TIFF
# ---------------------------------------------------------------------------
def fit_camera_tone_curve(raw_path: str, jpg_arr_u8: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    import rawpy

    with rawpy.imread(raw_path) as raw:
        lin16 = raw.postprocess(
            use_camera_wb=True, gamma=(1, 1), no_auto_bright=True, output_bps=16, half_size=True, user_flip=0
        )
    r_sub = lin16[::4, ::4, :].astype(np.float64) / 65535.0
    j_sub = jpg_arr_u8[::8, ::8, :].astype(np.float64)
    qs = np.linspace(0.001, 0.999, 256)
    y_grid = np.arange(256, dtype=np.float64)
    curves = []
    for c in range(3):
        x_q = np.quantile(r_sub[:, :, c], qs)
        y_q = np.quantile(j_sub[:, :, c], qs)
        x_for_y = np.interp(y_grid, y_q, x_q)
        x_for_y = np.maximum(np.maximum.accumulate(gaussian_filter(x_for_y, 2.5)), 1e-6)
        curves.append((y_grid, x_for_y))
    return curves


def default_srgb_curves() -> List[Tuple[np.ndarray, np.ndarray]]:
    y_grid = np.arange(256, dtype=np.float64)
    u = y_grid / 255.0
    x_for_y = np.maximum(np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4), 1e-6)
    return [(y_grid, x_for_y.copy()) for _ in range(3)]


def warp_model_to_jpg_half(model, fn: float, fl: float, H_j: int, W_j: int, t_cache: dict) -> np.ndarray:
    fn_key = round(fn, 1)
    if fn_key not in t_cache:
        t_cache[fn_key] = build_aperture_t_map(
            model["log_t_ref"], model["feather"], float(model["fn_ref"][0]), fn_key
        )
    T_raw = t_cache[fn_key]
    H_r, W_r = T_raw.shape
    cy_j, cx_j = (H_j - 1) * 0.5, (W_j - 1) * 0.5
    cy_r, cx_r = (H_r - 1) * 0.5, (W_r - 1) * 0.5
    gy_j, gx_j = np.meshgrid(
        np.arange(H_j, dtype=np.float32) - cy_j, np.arange(W_j, dtype=np.float32) - cx_j, indexing="ij"
    )
    r2_norm = (gy_j * gy_j + gx_j * gx_j) / max(cy_j * cy_j + cx_j * cx_j, 1.0)
    k1 = float(np.interp(fl, model["dist_fl"], model["dist_k1"]))
    k2 = float(np.interp(fl, model["dist_fl"], model["dist_k2"]))
    s_raw = float(np.interp(fl, model["raw_fl_knots"], model["raw_s_knots"]))
    fac = (k1 + k2 * r2_norm) / s_raw
    return map_coordinates(T_raw, [gy_j * fac + cy_r, gx_j * fac + cx_r], order=1, mode="nearest")


def clean_one_rgb(
    arr: np.ndarray,
    fn: float,
    fl: float,
    curves: List[Tuple[np.ndarray, np.ndarray]],
    model,
    t_cache: dict,
    bth_thresh: float,
    wavelet_sigma: float,
    skip_f_below: float,
    enable_sky_detect: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    H_full, W_full, _ = arr.shape
    H_even, W_even = (H_full // 2) * 2, (W_full // 2) * 2
    arr_e = arr[:H_even, :W_even]
    H_j, W_j = H_even // 2, W_even // 2

    lin = np.empty((H_even, W_even, 3), dtype=np.float32)
    for c in range(3):
        lin[:, :, c] = curves[c][1][arr_e[:, :, c]].astype(np.float32)

    T_prior = warp_model_to_jpg_half(model, fn, fl, H_j, W_j, t_cache) if model is not None else None

    if fn < skip_f_below and T_prior is not None:
        T_full = zoom(T_prior, 2.0, order=1)
        dust_px = T_full < 0.999
        out_e = arr_e.copy()
        if np.any(dust_px):
            lin_corr = lin[dust_px] / T_full[dust_px][:, None]
            for c in range(3):
                y_grid, x_for_y = curves[c]
                out_e[dust_px, c] = np.clip(np.round(np.interp(lin_corr[:, c], x_for_y, y_grid)), 0, 255).astype(np.uint8)
        out = arr.copy()
        out[:H_even, :W_even] = out_e
        empty_m = np.zeros((H_j, W_j), dtype=bool)
        return out, empty_m, empty_m, 0, float(np.sum(dust_px)) / T_full.size * 100.0

    arr_half = (
        0.25
        * (
            arr_e[0::2, 0::2].astype(np.float32)
            + arr_e[0::2, 1::2].astype(np.float32)
            + arr_e[1::2, 0::2].astype(np.float32)
            + arr_e[1::2, 1::2].astype(np.float32)
        )
        / 255.0
    )
    lum_srgb = 0.299 * arr_half[:, :, 0] + 0.587 * arr_half[:, :, 1] + 0.114 * arr_half[:, :, 2]
    sat_mask = np.max(arr_half, axis=2) > 0.96

    solid_sky_mask, invalid_pde, bird_shield = build_sky_dust_and_shields(
        lum_srgb,
        sat_mask,
        T_prior,
        bth_thresh=bth_thresh,
        enable_sky_detect=enable_sky_detect,
    )

    if T_prior is not None:
        T_subj_half = np.where(solid_sky_mask | sat_mask, 1.0, T_prior)
        T_subj_full = zoom(T_subj_half, 2.0, order=1)
        lin_base = lin / T_subj_full[:, :, None]
        ff_changed = T_subj_full < 0.999
    else:
        lin_base = lin
        ff_changed = np.zeros((H_even, W_even), dtype=bool)

    I_low_full = gaussian_filter(lin_base, sigma=(wavelet_sigma, wavelet_sigma, 0.0))
    I_low_half = 0.25 * (
        I_low_full[0::2, 0::2] + I_low_full[0::2, 1::2] + I_low_full[1::2, 0::2] + I_low_full[1::2, 1::2]
    )
    I_low_rep, n_zones = repair_low_freq_pde(I_low_half, solid_sky_mask, invalid_pde)
    delta_low_full = zoom(I_low_rep - I_low_half, (2.0, 2.0, 1.0), order=1)
    lin_final = np.clip(lin_base + delta_low_full, 0.0, 10.0)

    changed = ff_changed | (np.max(np.abs(delta_low_full), axis=2) > 1e-6)
    out_e = arr_e.copy()
    if np.any(changed):
        for c in range(3):
            y_grid, x_for_y = curves[c]
            out_e[changed, c] = np.clip(np.round(np.interp(lin_final[changed, c], x_for_y, y_grid)), 0, 255).astype(
                np.uint8
            )
    out = arr.copy()
    out[:H_even, :W_even] = out_e
    pct_mod = float(np.sum(changed)) / (H_even * W_even) * 100.0
    return out, solid_sky_mask, bird_shield, n_zones, pct_mod


# ---------------------------------------------------------------------------
# Subcommand 3: clean-jpg
# ---------------------------------------------------------------------------
def cmd_clean_jpg(args: argparse.Namespace) -> None:
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    img_files = collect_files(args.jpg_dir, IMG_EXTS, args.start, args.end)
    if not img_files:
        sys.exit(f"ERROR: No JPG/PNG/TIFF files found in {args.jpg_dir}")

    model = np.load(args.model) if args.model else None
    t_cache: Dict[float, np.ndarray] = {}
    last_curves = default_srgb_curves()

    for idx, p in enumerate(img_files, 1):
        with Image.open(p) as im:
            exif_bytes = im.info.get("exif")
            icc_profile = im.info.get("icc_profile")
            fn, fl, _ = read_img_exif(im)
            arr = np.array(im.convert("RGB"))

        raw_pair = find_matching_raw(p, args.raw_dir)
        if raw_pair:
            curves = fit_camera_tone_curve(raw_pair, arr)
            last_curves = curves
        else:
            curves = last_curves

        out_arr, _, _, n_zones, pct_mod = clean_one_rgb(
            arr, fn, fl, curves, model, t_cache,
            bth_thresh=args.bth_thresh,
            wavelet_sigma=args.wavelet_sigma,
            skip_f_below=args.skip_f_below,
            enable_sky_detect=not args.no_sky_detect,
        )

        out_p = os.path.join(args.out_dir, os.path.basename(p))
        save_kwargs = {}
        if os.path.splitext(out_p)[1].lower() in (".jpg", ".jpeg"):
            save_kwargs.update({"quality": args.quality, "subsampling": 0})
        if exif_bytes:
            save_kwargs["exif"] = exif_bytes
        if icc_profile:
            save_kwargs["icc_profile"] = icc_profile
        Image.fromarray(out_arr).save(out_p, **save_kwargs)
        print(f"[{idx:2d}/{len(img_files)}] {os.path.basename(p)} (F={fn}, fl={int(fl)}mm, zones={n_zones:3d}, mod={pct_mod:.2f}%)", flush=True)

    print(f"[OK] Cleaned {len(img_files)} images -> {args.out_dir} in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Subcommand 4 & 5: single & preview
# ---------------------------------------------------------------------------
def cmd_single(args: argparse.Namespace) -> None:
    t0 = time.time()
    model = np.load(args.model) if args.model else None
    t_cache: Dict[float, np.ndarray] = {}
    with Image.open(args.input) as im:
        exif_bytes = im.info.get("exif")
        icc_profile = im.info.get("icc_profile")
        fn, fl, _ = read_img_exif(im)
        arr = np.array(im.convert("RGB"))

    curves = fit_camera_tone_curve(args.raw_pair, arr) if args.raw_pair else default_srgb_curves()
    out_arr, _, _, n_zones, pct_mod = clean_one_rgb(
        arr, fn, fl, curves, model, t_cache,
        bth_thresh=args.bth_thresh,
        wavelet_sigma=args.wavelet_sigma,
        skip_f_below=args.skip_f_below,
        enable_sky_detect=not args.no_sky_detect,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_kwargs = {}
    if os.path.splitext(args.output)[1].lower() in (".jpg", ".jpeg"):
        save_kwargs.update({"quality": args.quality, "subsampling": 0})
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    Image.fromarray(out_arr).save(args.output, **save_kwargs)
    print(f"[OK] Saved {args.output} (zones={n_zones}, mod={pct_mod:.2f}%) in {time.time() - t0:.1f}s")


def cmd_preview(args: argparse.Namespace) -> None:
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    model = np.load(args.model) if args.model else None
    t_cache: Dict[float, np.ndarray] = {}
    with Image.open(args.input) as im:
        fn, fl, orient = read_img_exif(im)
        arr = np.array(im.convert("RGB"))

    curves = fit_camera_tone_curve(args.raw_pair, arr) if args.raw_pair else default_srgb_curves()
    out_arr, sky_m, bird_m, n_zones, pct_mod = clean_one_rgb(
        arr, fn, fl, curves, model, t_cache,
        bth_thresh=args.bth_thresh,
        wavelet_sigma=args.wavelet_sigma,
        skip_f_below=args.skip_f_below,
        enable_sky_detect=not args.no_sky_detect,
    )

    def orient_img(a):
        im_o = Image.fromarray(a)
        if orient == 3:
            return im_o.rotate(180, expand=True)
        if orient == 6:
            return im_o.rotate(-90, expand=True)
        if orient == 8:
            return im_o.rotate(90, expand=True)
        return im_o

    stem = os.path.splitext(os.path.basename(args.input))[0]
    im_orig = orient_img(arr)
    im_clean = orient_img(out_arr)

    H_even, W_even = (arr.shape[0] // 2) * 2, (arr.shape[1] // 2) * 2
    mask_vis = arr[:H_even:2, :W_even:2].copy()
    mask_vis[sky_m] = [255, 50, 50]
    mask_vis[bird_m] = [50, 255, 50]
    im_mask = orient_img(mask_vis)

    im_clean_s = im_clean.copy()
    im_clean_s.thumbnail((1600, 1600))
    im_clean_s.save(os.path.join(args.out_dir, f"{stem}_clean.jpg"), quality=95)

    im_mask_s = im_mask.copy()
    im_mask_s.thumbnail((1600, 1600))
    im_mask_s.save(os.path.join(args.out_dir, f"{stem}_mask.jpg"), quality=92)

    w0, h0 = im_orig.size
    im_o = im_orig.resize((900, int(900 * h0 / w0)), Image.LANCZOS)
    im_c = im_clean.resize((900, int(900 * h0 / w0)), Image.LANCZOS)
    sbs = Image.new("RGB", (1806, im_o.height), (255, 255, 255))
    sbs.paste(im_o, (0, 0))
    sbs.paste(im_c, (906, 0))
    sbs.save(os.path.join(args.out_dir, f"{stem}_before_after.jpg"), quality=95)
    print(f"[OK] Preview saved to {args.out_dir} (zones={n_zones}, mod={pct_mod:.2f}%) in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Non-AI Sensor & Lens Dust Removal (Flat-Field + Wavelet Biharmonic/Neumann PDE)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common_tuning(sp, default_bth=0.0110):
        sp.add_argument("--bth-thresh", type=float, default=default_bth, help="Black Top-Hat faint-dust threshold")
        sp.add_argument("--wavelet-sigma", type=float, default=4.0, help="Wavelet split sigma in full-res pixels")
        sp.add_argument("--skip-f-below", type=float, default=6.0, help="Skip sky top-hat for wide apertures below F")
        sp.add_argument("--no-sky-detect", action="store_true", help="Use only multi-frame flat-field prior")

    p_cal = sub.add_parser("calibrate", help="Build multi-frame parallax-aligned RAW dust model (+ optional RAW->JPG distortion)")
    p_cal.add_argument("--raw-dir", required=True)
    p_cal.add_argument("--jpg-dir", default=None)
    p_cal.add_argument("--out-model", required=True)
    p_cal.add_argument("--start", type=int, default=None)
    p_cal.add_argument("--end", type=int, default=None)
    p_cal.add_argument("--ref-fnumber", type=float, default=None)
    p_cal.set_defaults(func=cmd_calibrate)

    p_raw = sub.add_parser("clean-raw", help="Batch-clean RAW files into standard Bayer DNGs")
    p_raw.add_argument("--raw-dir", required=True)
    p_raw.add_argument("--out-dir", required=True)
    p_raw.add_argument("--model", default=None)
    p_raw.add_argument("--start", type=int, default=None)
    p_raw.add_argument("--end", type=int, default=None)
    add_common_tuning(p_raw, default_bth=0.0115)
    p_raw.set_defaults(func=cmd_clean_raw)

    p_jpg = sub.add_parser("clean-jpg", help="Batch-clean JPG/PNG/TIFF files")
    p_jpg.add_argument("--jpg-dir", required=True)
    p_jpg.add_argument("--raw-dir", default=None, help="Optional matched RAW dir for exact camera tone-curve inversion")
    p_jpg.add_argument("--out-dir", required=True)
    p_jpg.add_argument("--model", default=None)
    p_jpg.add_argument("--start", type=int, default=None)
    p_jpg.add_argument("--end", type=int, default=None)
    p_jpg.add_argument("--quality", type=int, default=96)
    add_common_tuning(p_jpg, default_bth=0.0110)
    p_jpg.set_defaults(func=cmd_clean_jpg)

    p_sin = sub.add_parser("single", help="Clean a single JPG/PNG/TIFF photo")
    p_sin.add_argument("--input", required=True)
    p_sin.add_argument("--output", required=True)
    p_sin.add_argument("--raw-pair", default=None)
    p_sin.add_argument("--model", default=None)
    p_sin.add_argument("--quality", type=int, default=96)
    add_common_tuning(p_sin, default_bth=0.0110)
    p_sin.set_defaults(func=cmd_single)

    p_pre = sub.add_parser("preview", help="Generate before/after and mask preview for visual verification")
    p_pre.add_argument("--input", required=True)
    p_pre.add_argument("--out-dir", required=True)
    p_pre.add_argument("--raw-pair", default=None)
    p_pre.add_argument("--model", default=None)
    add_common_tuning(p_pre, default_bth=0.0110)
    p_pre.set_defaults(func=cmd_preview)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
