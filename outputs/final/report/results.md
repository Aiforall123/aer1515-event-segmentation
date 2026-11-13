# Results of our method (V-JEPA 2 surprise)

Videos: rgb-01-1, rgb-03-2. History W = 64 embeddings (~16 s). AP = average precision for ACTION boundaries (peaks ranked by height, matched within ±1 s or ±2 s). 'Shifted' = AP after moving all peaks earlier by the best delay.

## 1. Action boundaries

| video | M | AP ±1 s | AP ±2 s | best delay | AP ±1 s shifted | boundaries caught |
|---|---|---|---|---|---|---|
| rgb-01-1 | 4 | 0.145 | 0.229 | +1.75 s | 0.264 | - of 12 |
| rgb-01-1 | 8 | 0.133 | 0.226 | +1.50 s | 0.306 | - of 12 |
| rgb-01-1 | 16 | 0.051 | 0.301 | +2.00 s | 0.432 | - of 12 |
| rgb-01-1 | 32 | 0.045 | 0.203 | +2.00 s | 0.326 | - of 12 |
| rgb-01-1 | 64 | 0.072 | 0.222 | +2.00 s | 0.231 | - of 12 |
| rgb-01-1 | random peaks | 0.070 ± 0.043 | 0.146 ± 0.064 | - | 0.139 | about 1 by luck |
| rgb-03-2 | 4 | 0.157 | 0.458 | +1.50 s | 0.431 | 7 of 19 |
| rgb-03-2 | 8 | 0.130 | 0.432 | +2.00 s | 0.435 | 9 of 19 |
| rgb-03-2 | 16 | 0.204 | 0.473 | +2.00 s | 0.387 | 10 of 19 |
| rgb-03-2 | 32 | 0.189 | 0.437 | +2.25 s | 0.479 | 11 of 19 |
| rgb-03-2 | 64 | 0.170 | 0.341 | +2.00 s | 0.317 | 8 of 19 |
| rgb-03-2 | random peaks | 0.088 ± 0.036 | 0.184 ± 0.055 | - | 0.154 | about 1 by luck |

Best other score for comparison (cosine change or DINOv2):

- rgb-01-1: vjepa2 cosine change, M = 64: AP ±1 s = 0.192
- rgb-03-2: dinov2 cosine change, M = 8: AP ±1 s = 0.465

## 2. Coarse boundaries

Height = highest z-score of our surprise within ±2 s of the boundary (over the 5 window lengths). 'Random as high' = share of random moments with the same height (below 5% = stands out).

| video | time | change | height | typical action boundary | random as high |
|---|---|---|---|---|---|
| rgb-01-1 | 245.3 s | ingredient preparation → dressing preparation | +0.30 to +0.82 | +1.20 to +1.96 | 43 to 64% |
| rgb-03-2 | 79.6 s | dressing preparation → ingredient preparation | +1.94 to +2.53 | +1.43 to +2.35 | 11 to 23% |
| rgb-03-2 | 333.8 s | ingredient preparation → finishing and serving | +1.18 to +1.96 | +1.43 to +2.35 | 15 to 33% |

## 3. Surprise per image region (8 x 8 regions)

| video | M | variant | AP ±1 s | AP ±2 s | boundaries caught |
|---|---|---|---|---|---|
| rgb-03-2 | 4 | whole image | 0.157 | 0.458 | 7 of 19 |
| rgb-03-2 | 4 | top 10% regions | 0.280 | 0.588 | 12 of 19 |
| rgb-03-2 | 4 | most surprised region | 0.401 | 0.681 | 13 of 19 |
| rgb-03-2 | 16 | whole image | 0.204 | 0.473 | 10 of 19 |
| rgb-03-2 | 16 | top 10% regions | 0.265 | 0.570 | 10 of 19 |
| rgb-03-2 | 16 | most surprised region | 0.273 | 0.562 | 11 of 19 |
| rgb-03-2 | 64 | whole image | 0.170 | 0.341 | 8 of 19 |
| rgb-03-2 | 64 | top 10% regions | 0.093 | 0.279 | 9 of 19 |
| rgb-03-2 | 64 | most surprised region | 0.156 | 0.289 | 9 of 19 |

## Figures (in `figures/`)

- `rgb-01-1_surprise_curves.png`: Our surprise curves (V-JEPA 2, every window M) over the whole video, with action and coarse annotations
- `rgb-01-1_average_precision.png`: Average precision for action boundaries: our surprise vs cosine change, DINOv2 and random peaks
- `rgb-01-1_peak_timing.png`: Scores averaged around the action boundaries: when does the surprise peak come?
- `rgb-01-1_coarse_boundary_245s.png`: Our surprise curves (z-scores) in the 40 s around the coarse boundary at 245.3 s
- `rgb-03-2_surprise_curves.png`: Our surprise curves (V-JEPA 2, every window M) over the whole video, with action and coarse annotations
- `rgb-03-2_average_precision.png`: Average precision for action boundaries: our surprise vs cosine change, DINOv2 and random peaks
- `rgb-03-2_peak_timing.png`: Scores averaged around the action boundaries: when does the surprise peak come?
- `rgb-03-2_region_surprise.png`: Surprise per image region (most surprised region, top 10%) vs the whole image
- `rgb-03-2_coarse_boundary_80s.png`: Our surprise curves (z-scores) in the 40 s around the coarse boundary at 79.6 s
- `rgb-03-2_coarse_boundary_334s.png`: Our surprise curves (z-scores) in the 40 s around the coarse boundary at 333.8 s

Review videos (not in this folder): `outputs/videos/window_comparison/<video id>_vjepa2_window_comparison_W64.mp4`
