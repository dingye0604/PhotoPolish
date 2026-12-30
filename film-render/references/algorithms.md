# SpektraFilm Core Physical Algorithms & Architecture

The extracted engine under `../engine/spektrafilm/` is a self-contained, physically-based **spectral analog film simulation pipeline** (no GUI or LUT-creator dependencies).

## 1. End-to-End Physical Pipeline

The runtime operates on **linear scene-referred RGB** (`float64`) in a named RGB primaries color space, and follows a tap-based DAG (`runtime/pipeline.py` & `runtime/topology.py`):

```text
rgb_in
  └─► preprocess (auto-exposure EV metering + optional crop/upscale)
        └─► filming.expose (spectral upsampling → exposure → highlight boost → camera diffusion → lens blur → scatter & halation → log10 exposure)
              └─► filming.develop (density curves + multi-sublayer stochastic silver-halide grain + DIR couplers)
                    ├─[scan_film=True]──► scanning.scan_film (spectral transmission → CIE XYZ → output RGB + gamut compress + USM + CCTF)
                    └─[scan_film=False]─► printing.expose (enlarger TH-KG3 illuminant + Y/M dichroic filters + preflash + print diffusion)
                                            └─► printing.develop (paper density curves + optional chemistry morph / developer exhaustion)
                                                  └─► scanning.scan_print (spectral reflection → CIE XYZ + print glare → output RGB + gamut compress + USM + CCTF)
```

## 2. Core Algorithmic Modules

| Stage | Module(s) | Physical Model |
| :--- | :--- | :--- |
| **Spectral Upsampling** | `utils/spectral_upsampling.py`, `runtime/services/spectral_lut_compute.py` | Reconstructs continuous visible spectra (380–780 nm, 5 nm steps) from trichromatic RGB using `hanatos2025` (full visible spectral locus with optional input gamut compression) or `mallett2019` (sRGB reflectance basis), then integrates against the film's log spectral sensitivities. |
| **Auto Exposure** | `utils/autoexposure.py` | Virtual camera metering (`center_weighted`, `matrix`, `multi_zone`, `partial`, `highlight_weighted`, `median`, `average`) targeting 18% mid-gray. |
| **Optical Diffusion & Halation** | `model/diffusion.py`, `utils/fast_gaussian_filter.py`, `utils/numba_boost_hightlights.py` | Multi-scale PSF diffusion filters (`black_pro_mist`, `pro_mist`, `glimmerglass`, `cinebloom`); in-emulsion scattering (Gaussian core + exponential tail); multi-bounce back-reflection halation with `sqrt(k)` spread widths and optional highlight irradiance reconstruction (`boost_ev`). Accelerated via Numba `@njit(cache=True)` + FFTW. |
| **Emulsion Development & DIR Couplers** | `model/develop.py`, `model/couplers.py`, `model/density_curves.py` | Maps `log10(E)` through measured H&D characteristic curves (3 sub-layers: fast/mid/slow). Models masking couplers (orange mask) and spatially-diffused **DIR (Developer Inhibitor Releasing)** couplers (same-layer contrast & cross-layer saturation matrix). |
| **Stochastic Silver-Halide Grain** | `model/grain.py`, `utils/fast_stats.py` | Physically grounded stochastic photon/grain activation per color layer and emulsion sub-layer parameterized by halide particle area (`um²`), dye-cloud Gaussian diffusion (`um`), and optional molecular micro-structure. |
| **Color Enlarger & Print Paper** | `runtime/stages/printing.py`, `model/color_filters.py`, `model/illuminants.py`, `utils/morph_curves.py` | Projects filtered tungsten-halogen light (`TH-KG3` + Schott heat filter + Y/M dichroic filters in Kodak CC units) through the developed negative's spectral dye absorption onto color print paper, with optional pre-flashing and print chemistry morphing (`developer_exhaustion`). |
| **Virtual Scanner & Gamut Compression** | `runtime/stages/scanning.py`, `model/glare.py`, `utils/gamut_compression.py` | Integrates transmitted/reflected spectra against CIE 1931 2° observer CMFs (`STANDARD_OBSERVER_CMFS`), applies optional print surface glare, converts XYZ to target RGB primaries, applies smooth perceptual output gamut compression (`oklch` / `aces_rgc` / `oklrab` / `jzazbz` / `cam16ucs`), optional USM sharpening, and CCTF encoding. |
| **RAW & Color-Managed I/O** | `utils/raw_file_processor.py`, `utils/io.py` | Camera RAW demosaicing via `rawpy` (linear 16-bit ACES with chromatic adaptation & `lensfunpy` optical corrections), 8/16/32-bit PNG/JPEG/TIFF/EXR I/O via `OpenImageIO`, embedded ICC profiles (`data/icc/`), and EXIF/IPTC/XMP preservation via `exiv2`. |

## 3. Direct Python API (For Code Reuse / Custom Pipelines)

```python
import sys
from pathlib import Path

# Point to the skill's extracted core (replace with your installed skill path)
sys.path.insert(0, str(Path("<path-to-film-render-skill>") / "engine"))

from spektrafilm.runtime.api import Simulator, digest_params, init_params
from spektrafilm.utils.io import load_image_oiio, save_image_oiio

# 1. Initialize & digest stock-specific physical defaults
params = init_params(
    film_profile="kodak_portra_400",
    print_profile="kodak_portra_endura",
)
params = digest_params(params, apply_stocks_specifics=True)

# 2. Configure I/O and creative knobs
params.io.input_color_space = "sRGB"
params.io.input_cctf_decoding = True       # True for SDR PNG/JPG; False for linear TIFF/EXR
params.io.output_color_space = "sRGB"
params.io.output_cctf_encoding = True
params.camera.exposure_compensation_ev = 0.25
params.enlarger.y_filter_shift = -3.0
params.enlarger.m_filter_shift = 2.0
params.settings.use_enlarger_lut = True    # Fast 3D LUT acceleration for enlarger/scanner
params.settings.use_scanner_lut = True
params.settings.use_fast_stats = True

# 3. Digest again (preserving overrides) and run
params = digest_params(params, apply_stocks_specifics=False)
sim = Simulator(params)
img = load_image_oiio("input.jpg")[..., :3]
out = sim.process(img)
save_image_oiio("output.jpg", out, color_space="sRGB", cctf_encoding=True)
```

### Intermediate Tap Access

You can enter or exit at any physical stage via `sim.process(data, inject=..., collect=...)`:
- `rgb_in` → `rgb_pre` → `log_e_film` → `cmy_film` → `log_e_print` → `cmy_print` → `rgb_out`
