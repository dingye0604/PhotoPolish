#!/usr/bin/env python3
"""Authentic 35mm analog film strip border / rebate frame renderer.

Matches the classic 35mm 8-perforation film scan aesthetic:
- Deep charcoal film rebate (#100f0d) with subtle rounded film-gate corners
- 8 crisp rounded-rectangle backlit sprocket holes on top & bottom rails
- Stock-accurate edge markings, emulsion codes, DX optical barcode, and ink colors
- Automatic portrait handling (rotates 90° CW so sprocket rails sit left & right)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True, slots=True)
class FilmEdgeSpec:
    top_left: str
    top_center: str
    top_right: str
    bottom_right: str
    ink_rgb: tuple[int, int, int]
    dx_bits: tuple[str, str]
    mono_font: bool = False


_KODAK_NEG_INK = (204, 134, 50)
_KODAK_CINE_INK = (202, 133, 53)
_FUJI_NEG_INK = (176, 187, 89)
_SLIDE_SILVER_INK = (192, 198, 204)
_KODACHROME_INK = (203, 181, 124)

_REBATE_RGB = (16, 15, 13)
_SPROCKET_RGB = (241, 240, 236)
_SPROCKET_RIM_RGB = (46, 44, 40)


FILM_EDGE_SPECS: dict[str, FilmEdgeSpec] = {
    # Kodak Professional Color Negative
    "kodak_ektar_100": FilmEdgeSpec(
        top_left="KODAK EKTAR 100",
        top_center="EK 100-1",
        top_right="KODAK EKTAR 100",
        bottom_right="EKTAR 100",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110101101101", "101100101110"),
    ),
    "kodak_portra_160": FilmEdgeSpec(
        top_left="KODAK PORTRA 160",
        top_center="160-3",
        top_right="KODAK PORTRA 160",
        bottom_right="PORTRA 160",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110110101011", "101011011101"),
    ),
    "kodak_portra_400": FilmEdgeSpec(
        top_left="KODAK PORTRA 400",
        top_center="400-3",
        top_right="KODAK PORTRA 400",
        bottom_right="PORTRA 400",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110101101011", "111010011011"),
    ),
    "kodak_portra_800": FilmEdgeSpec(
        top_left="KODAK PORTRA 800",
        top_center="800-3",
        top_right="KODAK PORTRA 800",
        bottom_right="PORTRA 800",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("111010110101", "101110011011"),
    ),
    "kodak_portra_800_push1": FilmEdgeSpec(
        top_left="KODAK PORTRA 800",
        top_center="800 +1",
        top_right="KODAK PORTRA 800",
        bottom_right="PORTRA 800 +1",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("111010110110", "101110011101"),
    ),
    "kodak_portra_800_push2": FilmEdgeSpec(
        top_left="KODAK PORTRA 800",
        top_center="800 +2",
        top_right="KODAK PORTRA 800",
        bottom_right="PORTRA 800 +2",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("111011010110", "101101101101"),
    ),
    # Kodak Consumer Color Negative
    "kodak_gold_200": FilmEdgeSpec(
        top_left="KODAK 200",
        top_center="GB 200-7",
        top_right="KODAK GOLD 200",
        bottom_right="SAFETY FILM 5095",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110101011011", "111001010111"),
    ),
    "kodak_ultramax_400": FilmEdgeSpec(
        top_left="KODAK 400",
        top_center="GC 400-8",
        top_right="KODAK ULTRAMAX 400",
        bottom_right="SAFETY FILM 5096",
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110110011011", "101101011101"),
    ),
    # Kodak Vision3 Cinema Negative
    "kodak_vision3_50d": FilmEdgeSpec(
        top_left="KODAK 5203",
        top_center="VISION3 50D",
        top_right="KJ 05 0318",
        bottom_right="EASTMAN 5203",
        ink_rgb=_KODAK_CINE_INK,
        dx_bits=("110101101001", "101011010110"),
        mono_font=True,
    ),
    "kodak_vision3_250d": FilmEdgeSpec(
        top_left="KODAK 5207",
        top_center="VISION3 250D",
        top_right="KJ 25 0742",
        bottom_right="EASTMAN 5207",
        ink_rgb=_KODAK_CINE_INK,
        dx_bits=("110100101101", "110011010011"),
        mono_font=True,
    ),
    "kodak_verita_200d": FilmEdgeSpec(
        top_left="KODAK 5222",
        top_center="VERITA 200D",
        top_right="KJ 20 0419",
        bottom_right="EASTMAN 200D",
        ink_rgb=_KODAK_CINE_INK,
        dx_bits=("110110100110", "101011011010"),
        mono_font=True,
    ),
    "kodak_vision3_200t": FilmEdgeSpec(
        top_left="KODAK 5213",
        top_center="VISION3 200T",
        top_right="KJ 20 1326",
        bottom_right="EASTMAN 5213",
        ink_rgb=_KODAK_CINE_INK,
        dx_bits=("110101011101", "101100110101"),
        mono_font=True,
    ),
    "kodak_vision3_500t": FilmEdgeSpec(
        top_left="KODAK 5219",
        top_center="VISION3 500T",
        top_right="KJ 50 1984",
        bottom_right="EASTMAN 5219",
        ink_rgb=_KODAK_CINE_INK,
        dx_bits=("111010101101", "101101010111"),
        mono_font=True,
    ),
    # Fujifilm Color Negative
    "fujifilm_pro_400h": FilmEdgeSpec(
        top_left="FUJI PRO 400H",
        top_center="400H",
        top_right="FUJIFILM PRO 400H",
        bottom_right="PRO 400H",
        ink_rgb=_FUJI_NEG_INK,
        dx_bits=("110101101011", "101110011101"),
    ),
    "fujifilm_c200": FilmEdgeSpec(
        top_left="FUJI C200",
        top_center="CA-24",
        top_right="FUJICOLOR C200",
        bottom_right="FUJI 200",
        ink_rgb=_FUJI_NEG_INK,
        dx_bits=("110110100101", "101011101011"),
    ),
    "fujifilm_xtra_400": FilmEdgeSpec(
        top_left="FUJI SUPERIA 400",
        top_center="CH-12",
        top_right="FUJICOLOR X-TRA 400",
        bottom_right="SUPERIA X-TRA 400",
        ink_rgb=_FUJI_NEG_INK,
        dx_bits=("111001101011", "101101011011"),
    ),
    # Slide / Positive Films
    "kodak_ektachrome_100": FilmEdgeSpec(
        top_left="KODAK EKTACHROME 100",
        top_center="E100",
        top_right="KODAK E100",
        bottom_right="EKTACHROME 100",
        ink_rgb=_SLIDE_SILVER_INK,
        dx_bits=("110100101011", "101101010110"),
        mono_font=True,
    ),
    "kodak_kodachrome_64": FilmEdgeSpec(
        top_left="KODAK SAFETY FILM 5032",
        top_center="KR 64",
        top_right="KODACHROME 64",
        bottom_right="KR 5032",
        ink_rgb=_KODACHROME_INK,
        dx_bits=("110101010101", "111010100101"),
    ),
    "fujifilm_velvia_100": FilmEdgeSpec(
        top_left="FUJICHROME RVP 100",
        top_center="VELVIA 100",
        top_right="FUJIFILM RVP 100",
        bottom_right="RVP 100",
        ink_rgb=_SLIDE_SILVER_INK,
        dx_bits=("110110101011", "101011011011"),
    ),
    "fujifilm_provia_100f": FilmEdgeSpec(
        top_left="FUJICHROME RDP III",
        top_center="PROVIA 100F",
        top_right="FUJIFILM RDP III",
        bottom_right="RDP III 100F",
        ink_rgb=_SLIDE_SILVER_INK,
        dx_bits=("110101101101", "101100101011"),
    ),
}


def _get_edge_spec(film_stock: str) -> FilmEdgeSpec:
    key = (film_stock or "").strip().lower()
    if key in FILM_EDGE_SPECS:
        return FILM_EDGE_SPECS[key]
    label = key.replace("_", " ").upper() or "SPEKTRAFILM 35MM"
    return FilmEdgeSpec(
        top_left=label,
        top_center="35MM",
        top_right=label,
        bottom_right=label,
        ink_rgb=_KODAK_NEG_INK,
        dx_bits=("110101101011", "101101011010"),
    )


def _load_font(size_px: int, *, mono: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["consolab.ttf", "consola.ttf", "lucon.ttf", "courbd.ttf", "arialbd.ttf"]
        if mono
        else ["arialbd.ttf", "segoeuib.ttf", "bahnschrift.ttf", "consolab.ttf", "arial.ttf"]
    )
    font_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts"), Path("/System/Library/Fonts")]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size_px)
        except OSError:
            for fdir in font_dirs:
                fpath = fdir / name
                if fpath.is_file():
                    try:
                        return ImageFont.truetype(str(fpath), size=size_px)
                    except OSError:
                        pass
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    *,
    tracking: float = 0.0,
) -> float:
    """Draw text with optional letter spacing; returns total width drawn."""
    if tracking <= 0.0:
        draw.text((x, y), text, font=font, fill=fill)
        w, _ = _text_size(draw, text, font)
        return float(w)
    cx = float(x)
    for idx, ch in enumerate(text):
        draw.text((cx, y), ch, font=font, fill=fill)
        cw = draw.textlength(ch, font=font)
        cx += cw + (tracking if idx < len(text) - 1 else 0.0)
    return cx - x


def _measure_spaced_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, tracking: float) -> float:
    if tracking <= 0.0:
        return float(draw.textlength(text, font=font))
    return sum(draw.textlength(ch, font=font) for ch in text) + tracking * max(0, len(text) - 1)


def _draw_dx_barcode(
    draw: ImageDraw.ImageDraw,
    x: float,
    y_center: float,
    height: float,
    dx_bits: tuple[str, str],
    fill: tuple[int, int, int],
) -> float:
    """Draw authentic 2-row 35mm optical DX edge barcode."""
    row_h = max(2.0, height * 0.42)
    row_gap = max(2.0, height * 0.16)
    cell_w = max(2.0, row_h * 0.72)
    cell_gap = max(1.0, cell_w * 0.42)
    top_y = y_center - height / 2.0

    n_cols = max(len(dx_bits[0]), len(dx_bits[1]))
    for row_idx, bits in enumerate(dx_bits):
        ry0 = top_y + row_idx * (row_h + row_gap)
        ry1 = ry0 + row_h
        for col_idx, bit in enumerate(bits):
            if bit == "1":
                rx0 = x + col_idx * (cell_w + cell_gap)
                rx1 = rx0 + cell_w
                draw.rectangle([rx0, ry0, rx1, ry1], fill=fill)
    return n_cols * (cell_w + cell_gap) - cell_gap


def _draw_up_triangle(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, fill: tuple[int, int, int]) -> None:
    h = size * 0.86
    half_w = size * 0.56
    pts = [
        (cx, cy - h * 0.52),
        (cx - half_w, cy + h * 0.48),
        (cx + half_w, cy + h * 0.48),
    ]
    draw.polygon(pts, fill=fill)


def _draw_right_triangle(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, fill: tuple[int, int, int]) -> None:
    w = size * 0.86
    half_h = size * 0.48
    pts = [
        (cx - w * 0.48, cy - half_h),
        (cx + w * 0.52, cy),
        (cx - w * 0.48, cy + half_h),
    ]
    draw.polygon(pts, fill=fill)


def _frame_landscape(photo: Image.Image, film_stock: str, frame_number: int) -> Image.Image:
    pw, ph = photo.size
    spec = _get_edge_spec(film_stock)

    # Measured physical 35mm 8-perf proportions matching reference scans
    # (floor rail_h at 14.5% of pw so ultra-wide/panoramic crops keep balanced sprockets;
    # standard 3:2 photos have ph * 0.2291 = pw * 0.1527 so 3:2 geometry is unchanged)
    side_margin = max(12, int(round(pw * 0.0430)))
    rail_h = max(48, int(round(ph * 0.2291)), int(round(pw * 0.145)))

    canvas_w = pw + 2 * side_margin
    canvas_h = ph + 2 * rail_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), _REBATE_RGB)

    # Paste photo with subtle film-gate corner rounding
    gate_radius = max(2, int(round(min(pw, ph) * 0.007)))
    gate_mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(gate_mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=gate_radius, fill=255)
    canvas.paste(photo, (side_margin, rail_h), gate_mask)

    draw = ImageDraw.Draw(canvas)

    # 8 sprocket holes on top rail and 8 on bottom rail
    n_sprockets = 8
    sprocket_h = max(16, int(round(rail_h * 0.480)))
    sprocket_w = max(12, int(round(sprocket_h * 0.704)))
    sprocket_r = max(3, int(round(sprocket_w * 0.165)))
    top_sy = int(round(rail_h * 0.371))
    bot_sy = canvas_h - top_sy - sprocket_h

    first_sx = int(round(canvas_w * 0.0485))
    pitch = (canvas_w - 2 * first_sx - sprocket_w) / float(n_sprockets - 1)
    rim_w = max(1, int(round(sprocket_w * 0.015)))

    for i in range(n_sprockets):
        sx = int(round(first_sx + i * pitch))
        for sy in (top_sy, bot_sy):
            draw.rounded_rectangle(
                [sx, sy, sx + sprocket_w, sy + sprocket_h],
                radius=sprocket_r,
                fill=_SPROCKET_RGB,
                outline=_SPROCKET_RIM_RGB,
                width=rim_w,
            )

    # Edge markings typography
    main_font_px = max(11, int(round(rail_h * 0.175)))
    sub_font_px = max(10, int(round(rail_h * 0.155)))
    font_main = _load_font(main_font_px, mono=spec.mono_font)
    font_sub = _load_font(sub_font_px, mono=spec.mono_font)
    tracking = max(0.5, main_font_px * 0.06)

    top_band_cy = top_sy * 0.52
    bot_band_cy = canvas_h - (top_sy * 0.48)
    ink = spec.ink_rgb

    # --- Top rail markings ---
    # Top-left: aligned near left sprocket/edge (roughly x = 8.0% W)
    _, th_main = _text_size(draw, spec.top_left, font_main)
    top_text_y = top_band_cy - th_main * 0.58
    tl_x = canvas_w * 0.078
    _draw_spaced_text(draw, tl_x, top_text_y, spec.top_left, font_main, ink, tracking=tracking)

    # Top-right: aligned symmetrically from right edge
    tr_w = _measure_spaced_text(draw, spec.top_right, font_main, tracking)
    tr_x = canvas_w * (1.0 - 0.078) - tr_w
    _draw_spaced_text(draw, tr_x, top_text_y, spec.top_right, font_main, ink, tracking=tracking)

    # Top-center: stock short code + DX optical barcode centered horizontally
    _, th_sub = _text_size(draw, spec.top_center, font_sub)
    tc_text_w = _measure_spaced_text(draw, spec.top_center, font_sub, tracking * 0.7)
    dx_gap = max(8.0, main_font_px * 0.85)
    dx_h = th_sub * 0.88
    dx_cols = max(len(spec.dx_bits[0]), len(spec.dx_bits[1]))
    dx_cell_w = max(2.0, (dx_h * 0.42) * 0.72)
    dx_cell_gap = max(1.0, dx_cell_w * 0.42)
    dx_total_w = dx_cols * (dx_cell_w + dx_cell_gap) - dx_cell_gap
    combo_w = tc_text_w + dx_gap + dx_total_w
    combo_x = (canvas_w - combo_w) / 2.0
    _draw_spaced_text(draw, combo_x, top_band_cy - th_sub * 0.58, spec.top_center, font_sub, ink, tracking=tracking * 0.7)
    _draw_dx_barcode(draw, combo_x + tc_text_w + dx_gap, top_band_cy, dx_h, spec.dx_bits, ink)

    # --- Bottom rail markings ---
    num_clamped = ((max(1, int(frame_number)) - 1) % 36) + 1
    num_str = f"{num_clamped:02d}"
    half_str = f"{num_clamped:02d}A"
    _, bh_sub = _text_size(draw, num_str, font_sub)
    bot_text_y = bot_band_cy - bh_sub * 0.58
    tri_size = bh_sub * 0.78

    # Bottom-left: ▲ NN (centered around 16% W, matching reference)
    bl_x = canvas_w * 0.145
    _draw_up_triangle(draw, bl_x, bot_band_cy, tri_size, ink)
    _draw_spaced_text(draw, bl_x + tri_size * 1.15, bot_text_y, num_str, font_sub, ink, tracking=tracking * 0.7)

    # Bottom-center: NNA
    bc_w = _measure_spaced_text(draw, half_str, font_sub, tracking * 0.7)
    _draw_spaced_text(draw, (canvas_w - bc_w) / 2.0, bot_text_y, half_str, font_sub, ink, tracking=tracking * 0.7)

    # Bottom-right: ▶ <stock code>
    br_text_w = _measure_spaced_text(draw, spec.bottom_right, font_sub, tracking * 0.7)
    br_total_w = tri_size * 1.35 + br_text_w
    br_x = canvas_w * (1.0 - 0.080) - br_total_w
    _draw_right_triangle(draw, br_x + tri_size * 0.4, bot_band_cy, tri_size, ink)
    _draw_spaced_text(draw, br_x + tri_size * 1.35, bot_text_y, spec.bottom_right, font_sub, ink, tracking=tracking * 0.7)

    return canvas


def add_film_frame(
    image: np.ndarray | Image.Image,
    *,
    film_stock: str = "kodak_portra_400",
    frame_number: int = 1,
) -> np.ndarray:
    """Wrap an RGB image in an authentic 35mm film strip frame.

    Accepts float [0, 1] or uint8 HxWx3 numpy arrays (or PIL Image) and returns
    a float32 [0, 1] RGB numpy array ready for OpenImageIO / ICC-managed export.
    """
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if np.issubdtype(arr.dtype, np.floating):
            u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        elif arr.dtype == np.uint16:
            u8 = np.rint(arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        else:
            u8 = arr.astype(np.uint8)
        pil_img = Image.fromarray(u8[..., :3], mode="RGB")

    is_portrait = pil_img.height > pil_img.width
    if is_portrait:
        # Rotate 90° CCW to frame horizontally, then rotate 90° CW so rails sit left/right.
        work = pil_img.transpose(Image.Transpose.ROTATE_90)
        framed = _frame_landscape(work, film_stock=film_stock, frame_number=frame_number)
        framed = framed.transpose(Image.Transpose.ROTATE_270)
    else:
        framed = _frame_landscape(pil_img, film_stock=film_stock, frame_number=frame_number)

    return np.asarray(framed, dtype=np.float32) / 255.0


def add_white_border(
    image: np.ndarray | Image.Image,
    *,
    padding_fraction: float = 0.05,
    color_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Wrap an RGB image in a clean pure-white gallery/darkroom border.

    ``padding_fraction`` is expressed as a fraction of the image's long edge
    (matching SpektraFilm's ``white_padding`` convention). Returns float32 [0, 1].
    """
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if np.issubdtype(arr.dtype, np.floating):
            u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        elif arr.dtype == np.uint16:
            u8 = np.rint(arr.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        else:
            u8 = arr.astype(np.uint8)
        pil_img = Image.fromarray(u8[..., :3], mode="RGB")

    pw, ph = pil_img.size
    pad = max(1, int(round(max(pw, ph) * max(0.0, float(padding_fraction)))))
    canvas = Image.new("RGB", (pw + 2 * pad, ph + 2 * pad), color_rgb)
    canvas.paste(pil_img, (pad, pad))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Add a 35mm film strip or pure-white border to an image")
    parser.add_argument("-i", "--input", required=True, help="Input image path")
    parser.add_argument("-o", "--output", required=True, help="Output image path")
    parser.add_argument("--border", default="film", choices=("film", "white"), help="Border style: 'film' or 'white' (default: film)")
    parser.add_argument("--film", default="kodak_portra_400", help="Film stock name for 35mm edge markings")
    parser.add_argument("--frame-number", type=int, default=1, help="Film frame number (1-36)")
    parser.add_argument("--white-padding", type=float, default=0.05, help="White border thickness as fraction of long edge (default: 0.05)")
    args = parser.parse_args()

    src = Image.open(args.input).convert("RGB")
    if args.border == "white":
        framed_f32 = add_white_border(src, padding_fraction=args.white_padding)
    else:
        framed_f32 = add_film_frame(src, film_stock=args.film, frame_number=args.frame_number)
    out_u8 = np.rint(np.clip(framed_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(out_path, quality=96)
    print(f"[OK] Border ({args.border}) applied: {args.input} -> {out_path} ({out_u8.shape[1]}x{out_u8.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
