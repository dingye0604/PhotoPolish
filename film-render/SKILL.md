---
name: film-render
description: >-
  Physically-based spectral analog film simulation and rendering skill extracted from SpektraFilm,
  with authentic 35mm film-strip framing and high-latitude, restrained-saturation, low-chroma-noise
  default aesthetics. Use whenever the user asks to render, color-grade, or convert photos/RAW/TIFF/EXR/PNG/JPG
  images into analog film looks (e.g. Kodak Portra 400, Gold 200, Vision3 250D/500T, Ektar, Velvia,
  Fuji Pro 400H, Ektachrome, Kodachrome), add 35mm film strip borders, compare multiple film stocks,
  simulate halation/grain/DIR couplers/Pro-Mist diffusion/2383 print, batch-process photos, or reuse
  SpektraFilm's headless physical rendering engine in Python.
---

# Film Render (Spectral Analog Film Engine)

This skill bundles the complete headless physical core of **SpektraFilm** (`./engine/spektrafilm/`, 20 film stocks, 8 print papers, optical filters, ICC profiles, and spectral LUTs — zero GUI dependencies), a ready-to-run CLI renderer ([render_film.py](./scripts/render_film.py)), and an authentic 35mm film-strip frame composer ([film_frame.py](./scripts/film_frame.py)).

## Mandatory Pre-Render Check: Ask Border Preference First

**Before running any render** (unless the user has already explicitly stated their border choice in the current request), **always ask the user** which border style they want for this render:

- **胶卷边框 (`--border film`)**：35mm 8 孔深炭黑胶卷片边，带对应胶片型号的边码、DX 条码与专属印字色（竖图自动旋转为左右齿孔）。
- **纯白留边 (`--border white`)**：干净的纯白画廊/暗房留边（默认长边 `5%`，可用 `--white-padding` 调整，如 `0.03`–`0.08`）。
- *（可选）无边框 (`--border none`)*：仅在用户明确要求无边框时使用。

## Default Aesthetic & Framing Rules (Always Applied Unless Overridden)

Unless the user explicitly asks otherwise, **every rendered photo** uses:

1. **User Aesthetic Profile (`--style balanced`, ON by default)**:
   - **High latitude & highlight/shadow detail retention**: soft print pre-flash (`0.010 EV`), gentle paper contrast (`gamma_factor=0.90`) with physical developer-exhaustion shoulder roll-off (`0.18`), softer negative/slide gamma (`0.96` / `0.90`), scanner black/white clipping disabled, and smooth perceptual `oklch` gamut compression (`knee=(0.90, 1.0, 2.0)`). Bright clouds/snow and deep shadows keep rich texture instead of clipping or crushing.
   - **Restrained, natural saturation**: interlayer DIR coupler inhibition scaled to `0.72x` for refined, unforced film color rather than oversaturated punch.
   - **Low chroma noise**: finer silver-halide grain (`0.60x`, capped at `0.14 um²`), tightened RGB channel particle scales `(1.15, 1.15, 1.45)` to curb blue/yellow color speckles, higher grain uniformity `(0.985, 0.992, 0.985)`, smoother grain blur (`>= 0.80 px`), and gentler scanner sharpening `(0.55, 0.45)`.
   - Pass `--style raw-stock` only when strict unmodified SpektraFilm stock defaults are specifically requested.
2. **Border Options (`--border {film,white,none}`)**:
   - `--border film`: 35mm 8-perforation charcoal film rebate (`#100f0d`) with backlit off-white rounded sprocket holes (`#f1f0ec`), stock-accurate edge markings, DX optical barcode, sequential frame numbers (`▲ 01` / `01A`), and stock-authentic ink color; portrait photos (`H > W`) auto-orient with left/right sprocket rails.
   - `--border white`: clean pure-white gallery/darkroom margin around the rendered photo (`--white-padding 0.05` default, fraction of image long edge).
   - `--border none` (or `--no-frame`): borderless output.

## Runtime Python Environment

Use the pre-warmed Python 3.13 environment if present (fastest, with Numba JIT cache already persisted):

```powershell
$PY = "D:\spektrafilm-0.3.3\spektrafilm-0.3.3\.venv\Scripts\python.exe"
```

If that path does not exist on another machine, install the headless core dependencies from [engine/pyproject.toml](./engine/pyproject.toml) into a Python 3.13 environment (e.g. `uv venv --python 3.13 && uv pip install -e ./engine`).

`render_film.py` automatically prepends `./engine` to `sys.path`, so it always runs against this skill's self-contained `spektrafilm` package.

## Quick Workflows

### 1. List Available Film Stocks & Print Papers

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" list
```

For look descriptions and recommended film+paper pairings, read [stocks_and_papers.md](./references/stocks_and_papers.md).

### 2. Render a Single Photo (RAW / PNG / JPG / TIFF / EXR)

Fast preview first (recommended when iterating on exposure/color balance — includes balanced aesthetic & 35mm frame by default):

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" render `
  -i "path\to\photo.jpg" `
  -o "path\to\photo_portra400_preview.jpg" `
  --film kodak_portra_400 `
  --paper kodak_portra_endura `
  --preview
```

Full-resolution physical render (with fine low-chroma grain, halation, scatter, balanced latitude, and 35mm film frame):

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" render `
  -i "path\to\photo.NEF" `
  -o "path\to\photo_250d.jpg" `
  --film kodak_vision3_250d `
  --paper kodak_portra_endura `
  --wb as_shot `
  --lens-correction `
  --frame-number 1
```

### 3. Compare Multiple Film Stocks (with Contact Sheet)

Render labeled framed variants plus an overview contact sheet:

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" compare `
  -i "path\to\photo.jpg" `
  -o "path\to\compare_out" `
  --films "kodak_gold_200,kodak_portra_400,kodak_vision3_250d,fujifilm_pro_400h" `
  --preview --contact-sheet
```

Then visually inspect the generated `*_compare_sheet.jpg` directly (view the image) before presenting options to the user.

### 4. Batch Render a Folder (Auto-Incrementing Frame Numbers)

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" render `
  -i "path\to\input_folder" `
  -o "path\to\output_folder" `
  --film kodak_portra_400 `
  --paper kodak_portra_endura `
  --frame-number 1 `
  --format .jpg
```

### 5. Frame an Already-Rendered Image Standalone

```powershell
# 35mm film strip border
& $PY "$HOME/.codex/skills/film-render/scripts/film_frame.py" `
  -i "path\to\rendered.jpg" -o "path\to\framed.jpg" --border film --film kodak_gold_200 --frame-number 5

# Pure-white border
& $PY "$HOME/.codex/skills/film-render/scripts/film_frame.py" `
  -i "path\to\rendered.jpg" -o "path\to\white_framed.jpg" --border white --white-padding 0.05
```

### 6. Reuse a SpektraFilm GUI Preset (`.json`)

Any preset saved from the SpektraFilm desktop GUI can be passed directly via `--gui-preset`:

```powershell
& $PY "$HOME/.codex/skills/film-render/scripts/render_film.py" render `
  -i "path\to\photo.tif" -o "path\to\out.jpg" --gui-preset "path\to\my_look.json"
```

## Key Control Flags

- **Style & Border**: `--style` (`balanced` [default] | `raw-stock`), `--border` (`film` | `white` | `none`, default `film`), `--white-padding` (default `0.05`), `--frame-number` (1–36, auto-increments in batch/compare), `--no-frame` (alias for `--border none`).
- **Stocks & Mode**: `--film`, `--paper`, `--scan-film` / `--no-scan-film` (auto-enabled for slide stocks: Ektachrome, Kodachrome, Velvia, Provia).
- **Exposure & Enlarger**: `--ev` (camera exposure compensation), `--no-auto-exposure`, `--ae-method`, `--print-exposure`, `--y-shift` (yellow CC), `--m-shift` (magenta CC), `--preflash`.
- **Film Physics**: `--grain` / `--no-grain`, `--grain-area`, `--halation` / `--no-halation`, `--halation-amount`, `--scatter-amount`, `--couplers` / `--no-couplers`, `--couplers-amount`, `--film-gamma`, `--film-format` (mm).
- **Optical Diffusion**: `--diffusion` (`black_pro_mist`, `pro_mist`, `glimmerglass`, `cinebloom`), `--diffusion-strength` (`0.125`–`2.0`), `--diffusion-stage` (`camera` | `print`).
- **RAW & Color I/O**: `--wb` (`as_shot`, `daylight`, `tungsten`, `custom`), `--temp`, `--tint`, `--lens-correction`, `--input-space`, `--linear-input`, `--output-space`, `--linear-output`, `--bit-depth` (8/16/32 for TIFF/EXR).

## Verification & Quality Check

1. Confirm exit code `0` and check the `[OK]` output path, style tag, frame number, resolution, and elapsed time.
2. Inspect the output image (or contact sheet) directly (view the image) to verify:
   - Highlights (sky, clouds, snow, skin speculars) and deep shadows retain clear tonal separation and detail.
   - Colors are natural and restrained without garish oversaturation or blotchy color noise.
   - The 35mm film frame orientation (top/bottom for landscape, left/right for portrait), sprocket alignment, and stock edge markings look crisp and balanced.
3. For programmatic integration or modifying the underlying physical equations (spectral upsampling, DIR couplers, halation, grain, print curves), read [algorithms.md](./references/algorithms.md).
