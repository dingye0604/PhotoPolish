# Film Stocks & Print Papers Reference

All profiles are stored as spectral datasheet JSON files inside `../engine/spektrafilm/data/profiles/`.

## Film Stocks (20)

### Kodak Professional Color Negative (Still)
- `kodak_ektar_100` — Ultra-fine grain, punchy saturation, vivid reds/blues; ideal for landscapes and architecture.
- `kodak_portra_160` — Smooth natural skin tones, gentle contrast, fine grain; portraits and studio/daylight.
- `kodak_portra_400` — Versatile warm-neutral skin tones, wide latitude; all-round portrait & editorial benchmark.
- `kodak_portra_800` — Richer grain, vibrant warm shadows, great low-light & golden hour atmosphere.
- `kodak_portra_800_push1` — Portra 800 pushed +1 stop (higher contrast, punchier texture).
- `kodak_portra_800_push2` — Portra 800 pushed +2 stops (strong contrast and prominent grain).

### Kodak Consumer Color Negative (Still)
- `kodak_gold_200` — Warm golden-amber cast, nostalgic sunny palette, pleasant mid-grain.
- `kodak_ultramax_400` — Classic punchy consumer color, lively blues and warm highlights.

### Kodak Vision3 Cinema Negative (Motion Picture)
- `kodak_vision3_50d` — Daylight-balanced (5500 K), ultra-fine grain, clean cinematic latitude.
- `kodak_vision3_250d` — Daylight-balanced all-rounder cine stock, balanced skin & foliage.
- `kodak_verita_200d` — Daylight cine negative variant.
- `kodak_vision3_200t` — Tungsten-balanced (3200 K), cool cyan-blue shift in daylight, warm highlights under tungsten.
- `kodak_vision3_500t` — Iconic night/tungsten cine stock, strong halation potential & textured grain.

### Fujifilm Color Negative (Still)
- `fujifilm_pro_400h` — Airy pastel greens and cool cyan shadows, soft highlight roll-off.
- `fujifilm_c200` — Crisp everyday consumer Fuji greens and natural contrast.
- `fujifilm_xtra_400` — Cool-magenta tint in shadows, punchy greens, classic 400-speed street look.

### Slide / Reversal Positive Film (Auto-sets `scan_film=True`)
- `kodak_ektachrome_100` — Clean neutral-cool slide colors, crisp contrast, luminous whites.
- `kodak_kodachrome_64` — Classic archival warm reds/deep blacks and iconic midtone density.
- `fujifilm_velvia_100` — High contrast, hyper-vivid saturated greens/magentas/oranges for landscapes.
- `fujifilm_provia_100f` — Faithful, fine-grained, balanced daylight slide film.

## Print Papers & Cinema Print Stocks (8)

- `kodak_portra_endura` — Soft portrait contrast, natural skin transitions (great default for Portra).
- `kodak_supra_endura` — Balanced commercial contrast & rich color (great default for Gold/Ultramax/Ektar).
- `kodak_endura_premier` — Deep blacks, modern wide gamut RA-4 paper.
- `kodak_ektacolor_edge` — Classic consumer lab minilab look.
- `kodak_ultra_endura` — High-contrast saturated RA-4 paper (experimental/extreme).
- `fujifilm_crystal_archive_typeii` — Classic Fuji RA-4 paper, crisp greens and clean whites.
- `kodak_2383` — Iconic 35mm cinema print stock (classic teal-shadow / warm-highlight theatrical curve; pairs well with Vision3).
- `kodak_2393` — High-contrast premier cinema print stock with deep blacks (pairs well with Vision3).

## Quick Pairing Recipes

> Note: The skill's default `--style balanced` profile automatically softens print contrast, applies subtle preflash + developer-exhaustion shoulder roll-off, restrains interlayer DIR saturation (`0.72x`), minimizes chroma noise in silver-halide grain, and adds the matching 35mm film strip frame.

| Look / Mood | `--film` | `--paper` | Suggested Extra Flags |
| :--- | :--- | :--- | :--- |
| Natural Portrait / High Latitude | `kodak_portra_400` | `kodak_portra_endura` | `--ev 0.15` |
| Warm Autumn / Mountain Landscape | `kodak_gold_200` | `kodak_portra_endura` | `--y-shift -1` |
| Clean Daylight Cinema | `kodak_vision3_250d` | `kodak_portra_endura` | `--diffusion black_pro_mist --diffusion-strength 0.25` |
| Theatrical Night / Neon | `kodak_vision3_500t` | `kodak_2383` | `--halation-amount 1.5 --diffusion black_pro_mist --diffusion-strength 0.5` |
| Airy Cool Greens & Lake | `fujifilm_pro_400h` | `fujifilm_crystal_archive_typeii` | `--ev 0.25` |
| Clean Neutral Snow / Peak Slide | `kodak_ektachrome_100` | *(direct slide scan)* | `--scan-film` |
| Classic Archival Warm Slide | `kodak_kodachrome_64` | *(direct slide scan)* | `--scan-film` |
| Vivid Landscape Slide | `fujifilm_velvia_100` | *(direct slide scan)* | `--scan-film` |
