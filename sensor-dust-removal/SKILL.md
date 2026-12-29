---
name: sensor-dust-removal
description: >-
  Purely algorithmic (100% non-AI / zero generative models) camera sensor and lens dust removal for
  RAW (NEF, ARW, CR2, CR3, DNG, RAF, ORF, RW2) and JPG/TIFF/PNG photographs. Combines multi-frame
  statistical flat-field calibration (with zoom exit-pupil parallax and aperture PSF adaptation),
  matched RAW-to-JPG distortion and camera tone-curve inversion, smooth-sky morphological Black
  Top-Hat faint-dust detection with strict subject/bird edge shielding, darktable-style wavelet
  frequency separation (preserving 100% authentic original sensor grain), and 4th-order biharmonic
  (∇⁴u = 0) / Neumann-at-ridge PDE reconstruction. Use whenever the user asks to remove sensor dust,
  lens dust spots, lint fibers, or dark smudges from RAW or JPG photos using classical image
  processing without generative AI.
---

# Sensor Dust Removal (Non-AI Physical & PDE Engine)

A deterministic, zero-AI computational photography workflow for removing fixed sensor dust spots, lint fibers, and faint sky specks from **14/16-bit Bayer RAW** files (outputting standard lossless Bayer `.dng`) and **JPG/TIFF/PNG** files while preserving authentic camera grain, sharp mountain/building edges, and flying birds.

## Core Principles (Zero Generative AI)

1. **Multi-Frame Flat-Field Calibration (`calibrate`)**: Extracts fixed sensor dust transmission $T(x, y)$ across a batch of RAW files in unrotated Bayer sensor space, automatically compensating for zoom **exit-pupil radial parallax** $s(\text{fl})$ and **aperture PSF** (Richardson-Lucy deconvolution for narrower stops like `f/22`, Gaussian convolution for wider stops like `f/10`, `f/5`).
2. **Matched RAW→JPG Optics Alignment**: Automatically fits the camera's in-camera lens distortion polynomial $(k_1(\text{fl}), k_2(\text{fl}))$ and per-channel Picture Control tone curve $f_c$ when paired RAW + JPG files exist, applying exact inverse-curve flat-field correction $y_{\text{clean}} = f_c(f_c^{-1}(y_{\text{obs}})/T)$.
3. **Smooth-Sky Faint-Dust Detection + Subject/Bird Shield**: Isolates remaining `1%–3%` faint sky specks and fiber tails via morphological **Black Top-Hat** strictly inside low-gradient smooth sky/cloud regions while shielding sharp edges, snow ridges, roofs, and dark bird silhouettes.
4. **Wavelet Frequency Separation + Biharmonic / Neumann PDE**: Decomposes linear radiance into $I = I_{\text{low}} + I_{\text{high}}$, repairs only $I_{\text{low}}$ via exact 4th-order **Biharmonic** ($\nabla^4 u = 0$, matching value & slope) in open sky or **Neumann-at-ridge Laplace** ($\nabla^2 u = 0$, $\partial u / \partial n = 0$ on sharp subject borders to prevent Gibbs ringing), and recombines with the **100% original authentic $I_{\text{high}}$ sensor grain**. Dust sitting directly on textured subjects uses physical flat-field division instead of PDE fill to preserve underlying detail.

For full mathematical derivations and parameter notes, read [references/algorithms.md](./references/algorithms.md).

## Runtime Python Environment

Requires Python 3.10+ with `rawpy`, `numpy`, `scipy`, `pillow`, and `tifffile`. If `uv` is available:

```powershell
uv run --python 3.13 --with rawpy --with numpy --with scipy --with pillow --with tifffile python `
  "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" --help
```

(Or reuse a pre-created venv containing those 5 packages to avoid startup overhead.)

## Standard Workflow

### Step 1: Inspect Input & Confirm Output Format
- Never overwrite original `.NEF`/`.RAW`/`.JPG` files in place; write cleaned outputs to a sibling directory (e.g., `RAW_clean\`, `JPG_clean\`).
- Because proprietary RAW formats (`.NEF`, `.ARW`, `.CR3`) cannot be written natively, ask or confirm outputting cleaned RAWs as **standard Bayer DNG (`.dng`)** (or cleaned JPG/TIFF if requested).

### Step 2: Calibrate Multi-Frame Dust Model (Batch of >= 6 RAWs)

When processing a folder or numbered range of RAW files from the same camera/lens session:

```powershell
python "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" calibrate `
  --raw-dir "path\to\RAW" `
  --jpg-dir "path\to\JPG" `
  --out-model "path\to\dust_model.npz" `
  --start 2549 --end 2779
```

- `--jpg-dir` is optional; pass it when you also plan to clean camera-generated JPGs so the tool calibrates the camera's in-camera lens distortion curve $(k_1(\text{fl}), k_2(\text{fl}))$.
- `--start` / `--end` filter numeric file indices (e.g. `DSC_2549`..`DSC_2779`); omit to process all files in the directory.

### Step 3: Preview on the Hardest Photo First (Mandatory Verification)

Before batch-running an entire folder, run `preview` on the trickiest photo (e.g., portrait blue sky with dust near a mountain ridge or birds):

```powershell
python "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" preview `
  --input "path\to\JPG\DSC_2758.JPG" `
  --raw-pair "path\to\RAW\DSC_2758.NEF" `
  --model "path\to\dust_model.npz" `
  --out-dir "path\to\preview_out"
```

Inspect the generated `*_before_after.jpg` and `*_mask.jpg` directly (view the image) to verify:
- All dust specks and curved fibers in sky/clouds are cleanly removed with original grain intact.
- Birds, flag/roof silhouettes, and mountain ridges are shielded (shown in green in `*_mask.jpg`) with zero ringing or edge bleed.

### Step 4: Batch-Clean RAWs (-> Bayer DNG) and/or JPGs

```powershell
# Clean RAWs -> standard 14/16-bit Bayer DNG
python "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" clean-raw `
  --raw-dir "path\to\RAW" `
  --out-dir "path\to\RAW_clean" `
  --model "path\to\dust_model.npz" `
  --start 2549 --end 2779

# Clean JPGs (preserving EXIF, orientation, ICC profile, quality=96, subsampling=0)
python "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" clean-jpg `
  --jpg-dir "path\to\JPG" `
  --raw-dir "path\to\RAW" `
  --out-dir "path\to\JPG_clean" `
  --model "path\to\dust_model.npz" `
  --start 2549 --end 2779
```

### Single-Photo Mode (No Multi-Frame Stack Available)

When only 1–3 photos exist, skip `calibrate` and run `single` (uses smooth-sky Black Top-Hat + bird/edge shield + wavelet-separated 4th-order Biharmonic / Neumann-at-ridge PDE):

```powershell
python "$HOME/.codex/skills/sensor-dust-removal/scripts/dust_remove.py" single `
  --input "path\to\photo.JPG" `
  --output "path\to\photo_clean.JPG" `
  --bth-thresh 0.011
```

## Key Tuning Flags

- `--bth-thresh` (default `0.0110` JPG / `0.0115` RAW): Black Top-Hat seed threshold for faint sky specks. Raise to `0.014`–`0.018` if subtle cloud wisps or water ripples are being flagged; lower to `0.008` for ultra-faint `1%` sky specks.
- `--wavelet-sigma` (default `4.0` full-res px): Split scale separating fine sensor grain ($I_{\text{high}}$) from smooth dust shadows ($I_{\text{low}}$).
- `--no-sky-detect`: Disable single-frame smooth-sky Black Top-Hat and use ONLY the multi-frame physical flat-field prior (strictest zero-false-positive mode for scenes without uniform sky).
- `--skip-f-below` (default `6.0`): Skip aggressive sky top-hat on wide-aperture shots (`f/5.0` and wider) where sensor dust is naturally diffused.

## Verification Checklist

1. Confirm exit code `0` and check modified pixel percentage (`mod=0.5%–6%` typical; if `>15%`, inspect `*_mask.jpg` and increase `--bth-thresh`).
2. Verify every output `.dng` opens cleanly in `rawpy` with identical shape, `flip`/orientation, `AsShotNeutral`, and `ColorMatrix1`.
3. Verify every output `.JPG` preserves original resolution, EXIF `Orientation`, and ICC profile.
4. Visually inspect at least 2–3 representative outputs (e.g., portrait blue sky, high-contrast birds/temples, narrow-aperture `f/22`) directly (view the image).
