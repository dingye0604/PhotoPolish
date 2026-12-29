#!/usr/bin/env python3
"""Physically-based spectral analog film rendering CLI powered by extracted SpektraFilm core.

Always loads the self-contained `spektrafilm` engine bundled under `../engine/`.
Supports single image & batch directory rendering, camera RAW & linear/SDR RGB inputs,
fast preview mode, multi-stock contact-sheet comparison, and GUI JSON preset import.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Ensure the skill's own extracted core and helper scripts take precedence.
SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ENGINE_DIR = SKILL_DIR / "engine"
for _p in (str(ENGINE_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from film_frame import add_film_frame, add_white_border
from spektrafilm.model.stocks import FilmStocks, PrintPapers
from spektrafilm.runtime.api import Simulator, digest_params, init_params
from spektrafilm.utils.gamut_compression import InputGamutCompressSpec, OutputGamutCompressSpec
from spektrafilm.utils.io import (
    load_image_oiio,
    read_image_metadata,
    save_image_oiio,
    write_image_metadata,
)
from spektrafilm.utils.morph_curves import PrintCurvesMorphParams
from spektrafilm.utils.preview import resize_for_preview
from spektrafilm.utils.raw_file_processor import load_and_process_raw_file

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2",
    ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr", ".iiq",
    ".kdc", ".dcr", ".mrw", ".erf", ".mef", ".mos", ".x3f",
}
RGB_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".webp", ".bmp"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | RGB_EXTENSIONS

DIFFUSION_FAMILIES = ("black_pro_mist", "pro_mist", "glimmerglass", "cinebloom")
AUTO_EXPOSURE_METHODS = (
    "center_weighted",
    "matrix",
    "multi_zone",
    "partial",
    "highlight_weighted",
    "median",
    "average",
)
COLOR_SPACES = (
    "sRGB",
    "Display P3",
    "DCI-P3",
    "Adobe RGB (1998)",
    "ITU-R BT.2020",
    "ProPhoto RGB",
    "ACES2065-1",
)
RAW_WB_MODES = ("as_shot", "daylight", "tungsten", "custom")


def _parse_float_tuple(text: str, length: int, name: str) -> tuple[float, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != length:
        raise argparse.ArgumentTypeError(f"{name} expects {length} comma-separated floats, got {text!r}")
    return tuple(float(p) for p in parts)


def _is_raw_file(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTENSIONS


def _infer_input_encoding(path: Path, explicit_space: str | None, linear_flag: bool | None) -> tuple[str, bool]:
    ext = path.suffix.lower()
    if _is_raw_file(path):
        # Decode RAW directly into linear ProPhoto RGB for wide-gamut spectral upsampling.
        space = explicit_space or "ProPhoto RGB"
        cctf_decode = False if linear_flag is None else (not linear_flag)
        return space, cctf_decode
    if ext == ".exr":
        space = explicit_space or "ProPhoto RGB"
        cctf_decode = False if linear_flag is None else (not linear_flag)
        return space, cctf_decode
    if ext in {".tif", ".tiff"}:
        space = explicit_space or "sRGB"
        cctf_decode = (not linear_flag) if linear_flag is not None else True
        return space, cctf_decode
    # Standard SDR RGB (PNG, JPEG, etc.)
    space = explicit_space or "sRGB"
    cctf_decode = (not linear_flag) if linear_flag is not None else True
    return space, cctf_decode


def _apply_gui_preset_json(params: Any, preset_path: Path) -> tuple[str | None, str | None]:
    """Apply a SpektraFilm GUI-exported JSON state onto RuntimePhotoParams."""
    data = json.loads(preset_path.read_text(encoding="utf-8"))
    sim = data.get("simulation", {})
    film_name = sim.get("film_stock")
    paper_name = sim.get("print_paper")

    # Re-initialize profiles if preset specifies them
    if film_name or paper_name:
        return film_name, paper_name
    return None, None


def _populate_params_from_gui_json(params: Any, preset_path: Path) -> None:
    data = json.loads(preset_path.read_text(encoding="utf-8"))
    sim = data.get("simulation", {})
    inp = data.get("input_image", {})
    grain = data.get("grain", {})
    hal = data.get("halation", {})
    coup = data.get("couplers", {})
    chem = data.get("chemistry", {})
    glare = data.get("glare", {})
    pre = data.get("preflashing", {})
    spec = data.get("special", {})

    if "exposure_compensation_ev" in sim:
        params.camera.exposure_compensation_ev = float(sim["exposure_compensation_ev"])
    if "auto_exposure" in sim:
        params.camera.auto_exposure = bool(sim["auto_exposure"])
    if "auto_exposure_method" in sim:
        params.camera.auto_exposure_method = str(sim["auto_exposure_method"])
    if "film_format_mm" in sim:
        params.camera.film_format_mm = float(sim["film_format_mm"])
    if "camera_lens_blur_um" in sim:
        params.camera.lens_blur_um = float(sim["camera_lens_blur_um"])
    if "camera_diffusion_filter_active" in sim:
        params.camera.diffusion_filter.active = bool(sim["camera_diffusion_filter_active"])
    if "camera_diffusion_filter_family" in sim:
        params.camera.diffusion_filter.filter_family = str(sim["camera_diffusion_filter_family"])
    if "camera_diffusion_filter_strength" in sim:
        params.camera.diffusion_filter.strength = float(sim["camera_diffusion_filter_strength"])

    if "print_exposure" in sim:
        params.enlarger.print_exposure = float(sim["print_exposure"])
    if "print_exposure_compensation" in sim:
        params.enlarger.print_exposure_compensation = bool(sim["print_exposure_compensation"])
    if "print_y_filter_shift" in sim:
        params.enlarger.y_filter_shift = float(sim["print_y_filter_shift"])
    if "print_m_filter_shift" in sim:
        params.enlarger.m_filter_shift = float(sim["print_m_filter_shift"])
    if "diffusion_filter_active" in sim:
        params.enlarger.diffusion_filter.active = bool(sim["diffusion_filter_active"])
    if "diffusion_filter_family" in sim:
        params.enlarger.diffusion_filter.filter_family = str(sim["diffusion_filter_family"])
    if "diffusion_filter_strength" in sim:
        params.enlarger.diffusion_filter.strength = float(sim["diffusion_filter_strength"])

    if "scan_lens_blur" in sim:
        params.scanner.lens_blur = float(sim["scan_lens_blur"])
    if "scan_white_correction" in sim:
        params.scanner.white_correction = bool(sim["scan_white_correction"])
    if "scan_white_level" in sim:
        params.scanner.white_level = float(sim["scan_white_level"])
    if "scan_black_correction" in sim:
        params.scanner.black_correction = bool(sim["scan_black_correction"])
    if "scan_black_level" in sim:
        params.scanner.black_level = float(sim["scan_black_level"])
    if "scan_unsharp_mask" in sim:
        params.scanner.unsharp_mask = tuple(float(x) for x in sim["scan_unsharp_mask"])
    if "scan_film" in sim:
        params.io.scan_film = bool(sim["scan_film"])
    if "output_color_space" in sim:
        params.io.output_color_space = str(sim["output_color_space"])
    if "output_gamut_compress_algorithm" in sim:
        params.io.output_gamut_compress = OutputGamutCompressSpec(
            algorithm=str(sim["output_gamut_compress_algorithm"]),
            knee=tuple(float(x) for x in sim.get("output_gamut_compress_knee", (0.95, 1.0, 2.0))),
        )

    if "upscale_factor" in inp:
        params.io.upscale_factor = float(inp["upscale_factor"])
    if "crop" in inp:
        params.io.crop = bool(inp["crop"])
    if "crop_center" in inp:
        params.io.crop_center = tuple(float(x) for x in inp["crop_center"])
    if "crop_size" in inp:
        params.io.crop_size = tuple(float(x) for x in inp["crop_size"])
    if "input_gamut_compress_algorithm" in inp:
        alg = str(inp["input_gamut_compress_algorithm"])
        params.io.input_gamut_compress = InputGamutCompressSpec(
            active=(alg != "off"),
            algorithm="xy" if alg == "off" else alg,
            knee=tuple(float(x) for x in inp.get("input_gamut_compress_knee", (0.815, 1.0, 1.2))),
        )

    if "active" in grain:
        params.film_render.grain.active = bool(grain["active"])
    if "particle_area_um2" in grain:
        params.film_render.grain.agx_particle_area_um2 = float(grain["particle_area_um2"])
    if "blur" in grain:
        params.film_render.grain.blur = float(grain["blur"])

    if "active" in hal:
        params.film_render.halation.active = bool(hal["active"])
    if "scatter_amount" in hal:
        params.film_render.halation.scatter_amount = float(hal["scatter_amount"])
    if "halation_amount" in hal:
        params.film_render.halation.halation_amount = float(hal["halation_amount"])
    if "boost_ev" in hal:
        params.film_render.halation.boost_ev = float(hal["boost_ev"])

    if "active" in coup:
        params.film_render.dir_couplers.active = bool(coup["active"])
    if "amount" in coup:
        params.film_render.dir_couplers.amount = float(coup["amount"])

    if "active" in chem:
        params.print_render.density_curves_morph = PrintCurvesMorphParams(
            active=bool(chem["active"]),
            gamma_factor=float(chem.get("gamma_factor", 1.0)),
            gamma_factor_fast=float(chem.get("gamma_factor_fast", 1.0)),
            gamma_factor_slow=float(chem.get("gamma_factor_slow", 1.0)),
            gamma_factor_red=float(chem.get("gamma_factor_red", 1.0)),
            gamma_factor_green=float(chem.get("gamma_factor_green", 1.0)),
            gamma_factor_blue=float(chem.get("gamma_factor_blue", 1.0)),
            developer_exhaustion=float(chem.get("developer_exhaustion", 0.0)),
        )

    if "active" in glare:
        params.print_render.glare.active = bool(glare["active"])
    if "percent" in glare:
        params.print_render.glare.percent = float(glare["percent"])

    if "exposure" in pre:
        params.enlarger.preflash_exposure = float(pre["exposure"])
    if "y_filter_shift" in pre:
        params.enlarger.preflash_y_filter_shift = float(pre["y_filter_shift"])
    if "m_filter_shift" in pre:
        params.enlarger.preflash_m_filter_shift = float(pre["m_filter_shift"])

    if "film_gamma_factor" in spec:
        params.film_render.density_curve_gamma = float(spec["film_gamma_factor"])


def _apply_balanced_aesthetic(params: Any) -> None:
    """Apply user's preferred high-latitude, restrained-saturation, low-chroma-noise profile.

    Physics-based adjustments (no destructive post-clipping):
    1. Latitude & highlight/shadow preservation:
       - Gentle print preflash (0.010 EV) + softer paper gamma (0.90) + Gumbel shoulder
         developer exhaustion (0.18) retain bright sky/snow highlights and deep shadow detail.
       - Keep scanner black/white clipping off and use smooth perceptual Oklch gamut roll-off.
    2. Restrained natural saturation:
       - Scale interlayer DIR coupler inhibition to 0.72x for authentic, unforced film color.
    3. Low chroma noise:
       - Finer silver-halide particle area (0.60x, capped at 0.14 um^2), balanced RGB channel
         scales (1.15, 1.15, 1.45) to curb blue/yellow color speckles, higher uniformity,
         slightly smoother grain blur, and milder scanner USM sharpening.
    """
    params.io.output_gamut_compress = OutputGamutCompressSpec(
        algorithm="oklch",
        knee=(0.90, 1.0, 2.0),
    )
    params.scanner.black_correction = False
    params.scanner.white_correction = False
    params.scanner.unsharp_mask = (0.55, 0.45)

    # Restrained natural saturation via physical interlayer DIR coupler inhibition
    params.film_render.dir_couplers.inhibition_interlayer *= 0.72

    # Clean, fine grain with reduced color/chroma noise
    grain = params.film_render.grain
    grain.agx_particle_area_um2 = min(grain.agx_particle_area_um2 * 0.60, 0.14)
    grain.agx_particle_scale = (1.15, 1.15, 1.45)
    grain.uniformity = (0.985, 0.992, 0.985)
    grain.blur = max(grain.blur, 0.80)

    if params.io.scan_film:
        # Slide/positive stocks are naturally high-contrast; widen latitude slightly.
        params.film_render.density_curve_gamma = 0.90
    else:
        params.film_render.density_curve_gamma = 0.96
        params.enlarger.preflash_exposure = max(params.enlarger.preflash_exposure, 0.010)
        params.print_render.density_curves_morph = PrintCurvesMorphParams(
            active=True,
            gamma_factor=0.90,
            gamma_factor_fast=1.0,
            gamma_factor_slow=1.0,
            gamma_factor_red=1.0,
            gamma_factor_green=1.0,
            gamma_factor_blue=1.0,
            developer_exhaustion=0.18,
        )


def _build_params(args: argparse.Namespace, *, input_space: str, cctf_decode: bool, film_override: str | None = None):
    preset_path = Path(args.gui_preset) if getattr(args, "gui_preset", None) else None
    preset_film: str | None = None
    preset_paper: str | None = None
    if preset_path is not None:
        preset_film, preset_paper = _apply_gui_preset_json(None, preset_path)

    film_profile = film_override or args.film or preset_film or "kodak_portra_400"
    print_profile = args.paper or preset_paper or "kodak_portra_endura"

    params = init_params(film_profile=film_profile, print_profile=print_profile)
    # Digest once first so stock-specific grain/halation/coupler/neutral defaults are populated.
    params = digest_params(params, apply_stocks_specifics=True)

    # Slide/reversal stocks default to direct film scanning unless user explicitly overrides.
    if bool(params.film.is_positive):
        params.io.scan_film = True

    if preset_path is not None:
        _populate_params_from_gui_json(params, preset_path)
    elif getattr(args, "style", "balanced") == "balanced":
        _apply_balanced_aesthetic(params)

    # Performance & accuracy defaults matching the desktop app
    params.settings.use_enlarger_lut = True
    params.settings.use_scanner_lut = True
    params.settings.lut_resolution = 17
    params.settings.use_fast_stats = True
    params.settings.preview_mode = bool(args.preview)
    params.settings.preview_max_size = int(args.preview_max_size)

    # I/O color space
    params.io.input_color_space = input_space
    params.io.input_cctf_decoding = cctf_decode
    params.io.output_color_space = args.output_space
    params.io.output_cctf_encoding = not bool(args.linear_output)

    if args.scan_film is not None:
        params.io.scan_film = bool(args.scan_film)

    # Camera & exposure overrides
    if args.ev is not None:
        params.camera.exposure_compensation_ev = float(args.ev)
    if args.no_auto_exposure:
        params.camera.auto_exposure = False
    if args.ae_method is not None:
        params.camera.auto_exposure_method = args.ae_method
    if args.film_format is not None:
        params.camera.film_format_mm = float(args.film_format)
    if args.lens_blur is not None:
        params.camera.lens_blur_um = float(args.lens_blur)

    # Enlarger / print overrides
    if args.print_exposure is not None:
        params.enlarger.print_exposure = float(args.print_exposure)
    if args.y_shift is not None:
        params.enlarger.y_filter_shift = float(args.y_shift)
    if args.m_shift is not None:
        params.enlarger.m_filter_shift = float(args.m_shift)
    if args.preflash is not None:
        params.enlarger.preflash_exposure = float(args.preflash)

    # Film physics overrides
    if args.grain is not None:
        params.film_render.grain.active = bool(args.grain)
    if args.grain_area is not None:
        params.film_render.grain.agx_particle_area_um2 = float(args.grain_area)
    if args.halation is not None:
        params.film_render.halation.active = bool(args.halation)
    if args.halation_amount is not None:
        params.film_render.halation.halation_amount = float(args.halation_amount)
    if args.scatter_amount is not None:
        params.film_render.halation.scatter_amount = float(args.scatter_amount)
    if args.couplers is not None:
        params.film_render.dir_couplers.active = bool(args.couplers)
    if args.couplers_amount is not None:
        params.film_render.dir_couplers.amount = float(args.couplers_amount)
    if args.film_gamma is not None:
        params.film_render.density_curve_gamma = float(args.film_gamma)

    # Diffusion filter overrides
    if args.diffusion is not None:
        target = params.camera.diffusion_filter if args.diffusion_stage == "camera" else params.enlarger.diffusion_filter
        target.active = True
        target.filter_family = args.diffusion
        if args.diffusion_strength is not None:
            target.strength = float(args.diffusion_strength)

    # Scanner & glare overrides
    if args.glare is not None:
        params.print_render.glare.active = bool(args.glare)
    if args.scan_for_print:
        params.scanner.white_correction = True
        params.scanner.black_correction = True
        params.print_render.glare.active = False
    if args.unsharp is not None:
        sigma, amount = _parse_float_tuple(args.unsharp, 2, "--unsharp")
        params.scanner.unsharp_mask = (sigma, amount)

    # Crop / upscale
    if args.crop is not None:
        cx, cy, sx, sy = _parse_float_tuple(args.crop, 4, "--crop")
        params.io.crop = True
        params.io.crop_center = (cx, cy)
        params.io.crop_size = (sx, sy)
    if args.upscale is not None:
        params.io.upscale_factor = float(args.upscale)

    # Final digest without overwriting user stock overrides
    return digest_params(params, apply_stocks_specifics=False)


def _load_source_image(path: Path, args: argparse.Namespace, *, input_space: str, cctf_decode: bool) -> np.ndarray:
    if _is_raw_file(path):
        lens_info: dict[str, str] = {}
        img = load_and_process_raw_file(
            str(path),
            white_balance=args.wb,
            temperature=args.temp,
            tint=args.tint,
            lens_correction=bool(args.lens_correction),
            output_colorspace=input_space,
            output_cctf_encoding=cctf_decode,
            lens_info_out=lens_info,
        )
        if lens_info.get("summary"):
            print(f"  [RAW] Lens correction: {lens_info['summary']}")
        return np.asarray(img, dtype=np.float64)[..., :3]

    img = load_image_oiio(str(path))
    return np.asarray(img, dtype=np.float64)[..., :3]


def _render_single(
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
    *,
    film_override: str | None = None,
    frame_number: int = 1,
) -> np.ndarray:
    t0 = time.perf_counter()
    input_space, cctf_decode = _infer_input_encoding(input_path, args.input_space, args.linear_input)
    image = _load_source_image(input_path, args, input_space=input_space, cctf_decode=cctf_decode)

    if args.preview:
        image = resize_for_preview(image, int(args.preview_max_size))

    params = _build_params(
        args,
        input_space=input_space,
        cctf_decode=cctf_decode,
        film_override=film_override,
    )
    simulator = Simulator(params)
    result = np.asarray(simulator.process(image), dtype=np.float32)

    film_label = film_override or args.film or params.film.info.stock
    border_mode = "none" if getattr(args, "frame", True) is False else getattr(args, "border", "film")
    if border_mode == "film":
        result = add_film_frame(result, film_stock=film_label, frame_number=frame_number)
    elif border_mode == "white":
        result = add_white_border(result, padding_fraction=float(getattr(args, "white_padding", 0.05)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image_oiio(
        str(output_path),
        result,
        bit_depth=int(args.bit_depth),
        color_space=params.io.output_color_space,
        cctf_encoding=params.io.output_cctf_encoding,
    )
    if not args.no_metadata:
        try:
            src_meta = read_image_metadata(str(input_path))
            write_image_metadata(
                str(output_path),
                src_meta,
                saving_color_space=params.io.output_color_space,
                saving_cctf_encoding=params.io.output_cctf_encoding,
            )
        except Exception as exc:
            print(f"  [WARN] Metadata copy skipped: {exc}", file=sys.stderr)

    elapsed = time.perf_counter() - t0
    mode_tag = "preview" if args.preview else "full"
    if border_mode == "film":
        frame_tag = f", film-border #{frame_number:02d}"
    elif border_mode == "white":
        frame_tag = f", white-border ({float(getattr(args, 'white_padding', 0.05))*100:.0f}%)"
    else:
        frame_tag = ""
    print(f"[OK] {input_path.name} -> {output_path} ({film_label}, {args.style}, {mode_tag}{frame_tag}, {result.shape[1]}x{result.shape[0]}, {elapsed:.2f}s)")
    if args.timings:
        simulator.print_timings()
    return result


def _cmd_list(_args: argparse.Namespace) -> int:
    print("=== Film Stocks (20) ===")
    for stock in FilmStocks:
        print(f"  - {stock.value}")
    print("\n=== Print Papers (8) ===")
    for paper in PrintPapers:
        print(f"  - {paper.value}")
    print("\n=== Color Spaces ===")
    print("  " + ", ".join(COLOR_SPACES))
    print("\n=== Diffusion Filter Families ===")
    print("  " + ", ".join(DIFFUSION_FAMILIES))
    print("\n=== Auto Exposure Methods ===")
    print("  " + ", ".join(AUTO_EXPOSURE_METHODS))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    src = Path(args.input)
    dst = Path(args.output)
    if not src.exists():
        print(f"[ERROR] Input path not found: {src}", file=sys.stderr)
        return 1

    if src.is_file():
        if dst.is_dir() or str(args.output).endswith(("/", "\\")):
            ext = args.format or ".jpg"
            if not ext.startswith("."):
                ext = "." + ext
            stock_tag = args.film or "film"
            out_file = dst / f"{src.stem}_{stock_tag}{ext}"
        else:
            out_file = dst
        _render_single(src, out_file, args, frame_number=int(args.frame_number))
        return 0

    # Batch directory mode
    pattern = "**/*" if args.recursive else "*"
    files = sorted(p for p in src.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        print(f"[ERROR] No supported image files found in {src}", file=sys.stderr)
        return 1

    ext = args.format or ".jpg"
    if not ext.startswith("."):
        ext = "." + ext
    stock_tag = args.film or "film"

    print(f"Batch rendering {len(files)} file(s) from {src} -> {dst}")
    start_num = int(args.frame_number)
    for idx, file_path in enumerate(files):
        rel = file_path.relative_to(src)
        out_file = dst / rel.parent / f"{file_path.stem}_{stock_tag}{ext}"
        _render_single(file_path, out_file, args, frame_number=start_num + idx)
    return 0


def _build_contact_sheet(tiles: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 2) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not tiles:
        return
    pil_tiles: list[tuple[str, Image.Image]] = []
    max_w, max_h = 0, 0
    for label, arr in tiles:
        u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="RGB")
        # Normalize tile width to at most 960px for crisp contact sheets
        if im.width > 960:
            scale = 960.0 / im.width
            im = im.resize((960, max(1, int(round(im.height * scale)))), Image.Resampling.LANCZOS)
        max_w = max(max_w, im.width)
        max_h = max(max_h, im.height)
        pil_tiles.append((label, im))

    cols = max(1, min(cols, len(pil_tiles)))
    rows = math.ceil(len(pil_tiles) / cols)
    pad = 24
    label_h = 40
    sheet_w = pad + cols * (max_w + pad)
    sheet_h = pad + rows * (max_h + label_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    for idx, (label, im) in enumerate(pil_tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (max_w + pad) + (max_w - im.width) // 2
        y = pad + r * (max_h + label_h + pad)
        sheet.paste(im, (x, y))
        draw.text((x + 4, y + im.height + 8), label, fill=(238, 148, 112), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=94)
    print(f"[OK] Contact sheet saved -> {out_path} ({sheet_w}x{sheet_h})")


def _cmd_compare(args: argparse.Namespace) -> int:
    src = Path(args.input)
    out_dir = Path(args.output_dir)
    if not src.is_file():
        print(f"[ERROR] Input image not found: {src}", file=sys.stderr)
        return 1

    films = [f.strip() for f in args.films.split(",") if f.strip()]
    valid = {s.value for s in FilmStocks}
    for f in films:
        if f not in valid:
            print(f"[ERROR] Unknown film stock: {f!r}. Run 'list' to see valid names.", file=sys.stderr)
            return 1

    ext = args.format or ".jpg"
    if not ext.startswith("."):
        ext = "." + ext

    tiles: list[tuple[str, np.ndarray]] = []
    start_num = int(args.frame_number)
    for idx, film in enumerate(films):
        out_file = out_dir / f"{src.stem}_{film}{ext}"
        rendered = _render_single(src, out_file, args, film_override=film, frame_number=start_num + idx)
        tiles.append((film, rendered))

    if args.contact_sheet:
        sheet_path = out_dir / f"{src.stem}_compare_sheet.jpg"
        _build_contact_sheet(tiles, sheet_path, cols=int(args.cols))
    return 0


def _add_common_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--style",
        default="balanced",
        choices=("balanced", "raw-stock"),
        help="Aesthetic profile: 'balanced' (default: high latitude, highlight/shadow retention, restrained saturation, low chroma noise) or 'raw-stock' (unmodified SpektraFilm defaults)",
    )
    parser.add_argument(
        "--border",
        default="film",
        choices=("film", "white", "none"),
        help="Border style: 'film' (35mm film strip with edge markings), 'white' (clean pure-white margin), or 'none' (default: film)",
    )
    parser.add_argument(
        "--white-padding",
        type=float,
        default=0.05,
        help="Pure-white border thickness as a fraction of the image long edge when --border white (default: 0.05)",
    )
    parser.add_argument(
        "--frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shortcut toggle for borders (--no-frame disables border and overrides --border)",
    )
    parser.add_argument(
        "--frame-number",
        type=int,
        default=1,
        help="Starting 35mm edge frame number (1-36, auto-increments in batch/compare mode; default: 1)",
    )
    parser.add_argument("--paper", default=None, help="Print paper profile (default: kodak_portra_endura)")
    parser.add_argument("--scan-film", action=argparse.BooleanOptionalAction, default=None, help="Direct film scan (skip print paper; auto-on for positive/slide film)")
    parser.add_argument("--gui-preset", default=None, help="Path to a SpektraFilm GUI exported .json state file")
    parser.add_argument("--preview", action="store_true", help="Fast preview mode (resized, disables grain/halation/blur)")
    parser.add_argument("--preview-max-size", type=int, default=640, help="Preview long edge in px (default: 640)")
    parser.add_argument("--input-space", default=None, choices=COLOR_SPACES, help="Override input RGB color space")
    parser.add_argument("--linear-input", action=argparse.BooleanOptionalAction, default=None, help="Treat input as linear light (disable CCTF decoding)")
    parser.add_argument("--output-space", default="sRGB", choices=COLOR_SPACES, help="Output RGB color space (default: sRGB)")
    parser.add_argument("--linear-output", action="store_true", help="Output linear light without CCTF encoding")
    parser.add_argument("--bit-depth", type=int, default=16, choices=(8, 16, 32), help="Bit depth for TIFF/EXR output (default: 16)")
    parser.add_argument("--format", default=None, help="Output extension for batch/dir mode (e.g. .jpg, .png, .tif, .exr)")
    parser.add_argument("--no-metadata", action="store_true", help="Skip copying EXIF/IPTC/XMP metadata")
    parser.add_argument("--timings", action="store_true", help="Print per-stage execution timings")

    # Camera & exposure
    parser.add_argument("--ev", type=float, default=None, help="Camera exposure compensation in EV")
    parser.add_argument("--no-auto-exposure", action="store_true", help="Disable virtual camera auto exposure")
    parser.add_argument("--ae-method", default=None, choices=AUTO_EXPOSURE_METHODS, help="Auto exposure metering mode")
    parser.add_argument("--film-format", type=float, default=None, help="Film format long edge in mm (e.g. 35, 60, 120)")
    parser.add_argument("--lens-blur", type=float, default=None, help="Camera lens Gaussian blur sigma in um")

    # Enlarger / print
    parser.add_argument("--print-exposure", type=float, default=None, help="Virtual enlarger exposure multiplier")
    parser.add_argument("--y-shift", type=float, default=None, help="Enlarger Yellow filter shift in Kodak CC units")
    parser.add_argument("--m-shift", type=float, default=None, help="Enlarger Magenta filter shift in Kodak CC units")
    parser.add_argument("--preflash", type=float, default=None, help="Print preflash exposure in EV")

    # Film physics
    parser.add_argument("--grain", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable stochastic silver-halide grain")
    parser.add_argument("--grain-area", type=float, default=None, help="Silver halide particle area in um^2")
    parser.add_argument("--halation", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable emulsion scatter and halation")
    parser.add_argument("--halation-amount", type=float, default=None, help="Halation strength multiplier (1.0 = physical default)")
    parser.add_argument("--scatter-amount", type=float, default=None, help="Emulsion scatter strength multiplier")
    parser.add_argument("--couplers", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable DIR couplers")
    parser.add_argument("--couplers-amount", type=float, default=None, help="DIR couplers strength multiplier")
    parser.add_argument("--film-gamma", type=float, default=None, help="Film density curve gamma factor")

    # Diffusion filter
    parser.add_argument("--diffusion", default=None, choices=DIFFUSION_FAMILIES, help="Enable optical diffusion filter family")
    parser.add_argument("--diffusion-strength", type=float, default=None, help="Diffusion filter stop (0.125, 0.25, 0.5, 1, 2)")
    parser.add_argument("--diffusion-stage", default="camera", choices=("camera", "print"), help="Stage to apply diffusion filter (default: camera)")

    # Scanner & glare
    parser.add_argument("--glare", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable print surface glare")
    parser.add_argument("--scan-for-print", action="store_true", help="Enable scanner white/black correction and disable glare")
    parser.add_argument("--unsharp", default=None, help="Scanner unsharp mask as 'sigma,amount' (e.g. '0.7,0.7')")

    # RAW decoding
    parser.add_argument("--wb", default="as_shot", choices=RAW_WB_MODES, help="RAW white balance mode (default: as_shot)")
    parser.add_argument("--temp", type=float, default=5500.0, help="RAW custom white balance temperature in K")
    parser.add_argument("--tint", type=float, default=1.0, help="RAW custom white balance tint")
    parser.add_argument("--lens-correction", action="store_true", help="Apply lensfunpy lens correction on RAW input")

    # Crop / upscale
    parser.add_argument("--crop", default=None, help="Normalized crop as 'cx,cy,sx,sy' in [0,1]")
    parser.add_argument("--upscale", type=float, default=None, help="Upscale factor before simulation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_film.py",
        description="Physically-based spectral analog film renderer (SpektraFilm core)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available film stocks, print papers, and options")
    p_list.set_defaults(func=_cmd_list)

    p_render = sub.add_parser("render", help="Render a single image or directory of images")
    p_render.add_argument("-i", "--input", required=True, help="Input image file or directory")
    p_render.add_argument("-o", "--output", required=True, help="Output image file or directory")
    p_render.add_argument("--film", default=None, help="Film stock profile (default: kodak_portra_400)")
    p_render.add_argument("--recursive", action="store_true", help="Recursively search subdirectories in batch mode")
    _add_common_render_args(p_render)
    p_render.set_defaults(func=_cmd_render)

    p_compare = sub.add_parser("compare", help="Render one image across multiple film stocks for comparison")
    p_compare.add_argument("-i", "--input", required=True, help="Input image file")
    p_compare.add_argument("-o", "--output-dir", required=True, help="Directory to store rendered variants")
    p_compare.add_argument(
        "--films",
        default="kodak_gold_200,kodak_portra_400,kodak_vision3_500t,fujifilm_velvia_100",
        help="Comma-separated film stock names",
    )
    p_compare.add_argument("--contact-sheet", action="store_true", help="Also generate a labeled comparison grid image")
    p_compare.add_argument("--cols", type=int, default=2, help="Number of columns in contact sheet (default: 2)")
    _add_common_render_args(p_compare)
    p_compare.set_defaults(func=_cmd_compare)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
