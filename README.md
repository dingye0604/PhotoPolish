# PhotoPolish

Agent skills for photographic post-processing — 100% physically-based and algorithmic (zero generative AI).

## Included Skills

### 1. [`sensor-dust-removal`](./sensor-dust-removal/)
Purely algorithmic (100% non-AI) camera sensor & lens dust removal for RAW (`NEF`, `ARW`, `CR2`, `CR3`, `DNG`, `RAF`, `ORF`, `RW2`) and `JPG`/`TIFF`/`PNG` photos:
- Multi-frame flat-field calibration with zoom **exit-pupil radial parallax** alignment and **aperture PSF** adaptation (Richardson-Lucy deconvolution / Gaussian convolution)
- Matched RAW→JPG in-camera lens distortion polynomial fitting and per-channel camera tone-curve inversion
- Smooth-sky morphological **Black Top-Hat** faint-dust detection with strict subject/bird edge shielding
- darktable-style wavelet frequency separation (preserving 100% authentic original sensor grain) + 4th-order **Biharmonic** ($\nabla^4 u = 0$) and **Neumann-at-ridge** PDE reconstruction
- Outputs standard 14/16-bit Bayer `.dng` and EXIF/ICC-preserved `.jpg`

### 2. [`film-render`](./film-render/)
Physically-based spectral analog film simulation extracted from SpektraFilm (20 film stocks, 8 print papers, optical filters, ICC profiles, spectral LUTs) with balanced default aesthetics and 35mm film-strip or pure-white gallery framing.

## Installation

Copy `sensor-dust-removal` and `film-render` into your agent's global `skills/` directory:

- **Codex**:
  - Windows: `C:\Users\<username>\.codex\skills\`
  - macOS / Linux: `~/.codex/skills/`
- **Antigravity**:
  - Windows: `C:\Users\<username>\.gemini\config\skills\`
  - macOS / Linux: `~/.gemini/config/skills/`

## Python Dependencies

Requires Python 3.10+ (3.13 recommended; [`uv`](https://docs.astral.sh/uv/) recommended):

- **`sensor-dust-removal`**:
  ```bash
  pip install rawpy numpy scipy pillow tifffile
  ```
- **`film-render`**:
  ```bash
  cd film-render
  uv venv --python 3.13
  uv pip install -e ./engine
  ```
