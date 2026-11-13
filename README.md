# Hierarchical event boundaries from surprise (AER1515 project)

Rafid Saif and Mahan Mohammadi, University of Toronto, AER1515 (Fall 2026).

**Question.** Can *surprise* computed from frozen, pretrained video features
find event boundaries at different levels (fine actions and coarse activities)
without any training? We follow Gorlo et al., *Worth Remembering:
Surprise-Gated Robot Episodic Memory* (2026), which uses V-JEPA 2.

## Start here

You do not need to run anything to see the results:

1. `outputs/final/summary.md`: all key numbers in tables.
2. `outputs/final/figures/`: the report figures. Start with `average_precision.png`.
3. `outputs/final/tables/`: the same numbers as CSV files.
4. `outputs/final/<video id>/`: the same three items for every other video (see "Another video").

Everything in `outputs/final/` is recreated by one command
(`python -I scripts/make_final_results.py`, see below).

## What we found so far (one video, `rgb-01-1`)

The video has 12 action boundaries and 1 coarse boundary (ingredient
preparation → dressing preparation at 245.27 s), so none of this is a
statistical result yet.

* **V-JEPA 2 beats DINOv2.** Average precision (AP, ±1 s): best V-JEPA 2 surprise
  0.145 (M = 4) vs DINOv2 surprise 0.06-0.08, with random peaks at 0.07 ± 0.04.
  DINOv2 surprise is at chance for every window.
* **Peaks come about 2 s after the labelled boundaries.** For 19 of 22 curves,
  AP improves when all peaks are shifted earlier, mostly by 1.5-2 s. Averaged
  around the 12 boundaries, every V-JEPA 2 surprise curve rises 2.5-4.75 s after
  the boundary (beyond chance); DINOv2 surprise shows no clear rise. Possible
  causes: labels mark the start of an action (reaching), and the 16 s history
  needs new frames before the score rises.
* **Surprise vs a simple baseline depends on that lag.** Without a shift, the
  cosine change between consecutive V-JEPA 2 embeddings does as well as surprise
  (AP 0.19 at ±1 s). With the best shift, V-JEPA 2 surprise reaches AP 0.23-0.43
  (±1 s) vs 0.18-0.22 for cosine change and 0.14 ± 0.06 for random peaks given the
  same shift search. The shift was chosen on this same video, so the next test is
  a FIXED delay (for example 2 s) on other videos.
* **Surprise does not pick up the coarse boundary.** No surprise curve has a
  strong peak there (z ≤ 0.82 for V-JEPA 2; ≤ 0 for DINOv2 except M = 64 at
  +1.55), and it is lower than at ordinary action boundaries. The only hint: the cosine change of DINOv2
  averaged over 2-4 s rises there (z ≈ 3, 9th highest peak of the video).
* **Longer histories (W) or windows (M) do not separate fine from coarse.**
* The strongest response in the V-JEPA 2 curves is the person walking away
  (~367 s): the scores react most to large visual changes.
* **Which of the 12 boundaries are caught, and does measuring surprise per image
  region help?** See `outputs/final/summary.md`, sections 4 and 5. The region test
  checks one explanation for the misses: averaging the whole image into one
  embedding dilutes changes that happen only around the hands (for example
  vinegar → oil).

## Folder layout

```
scripts/                 all code (listed below)
outputs/final/           final figures, tables and summary.md of rgb-01-1  <- in GitHub
outputs/final/<video id>/  the same for every other video                  <- in GitHub
outputs/(everything else) embeddings, intermediate results, videos <- NOT in GitHub
data/                    video and labels (downloaded by a script) <- NOT in GitHub
models/                  model weights (downloaded automatically) <- NOT in GitHub
configs/                 small settings files written by the scripts
requirements-lock.txt    exact package versions we used
```

## Key terms

| Term | Meaning |
|---|---|
| `M` | frames used for ONE embedding. V-JEPA 2 sees M frames together; for DINOv2 we average the per-frame embeddings of the last M frames. 16 frames = 1 s. |
| `W` | number of previous embeddings used for the surprise statistics. W = 64 = 16 s (one embedding every 0.25 s). |
| surprise | for each feature: \|current − mean of the last W\| / standard deviation of the last W, averaged over all features (the paper's score) |
| cosine change | 1 − cosine similarity between consecutive embeddings (baseline, no history) |
| z-score | how many standard deviations a value is above that curve's own average; makes different curves comparable |
| AP | average precision: peaks are ranked by height and matched to boundaries within ±1 s or ±2 s; no threshold to choose |

## Setup (Ubuntu 22.04 / WSL2, NVIDIA GPU)

```bash
git clone <this repository> aer1515-vjepa2-project
cd aer1515-vjepa2-project
python3 -m venv .venv
source .venv/bin/activate
python -I -m pip install --upgrade pip
python -I -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -I -m pip install transformers==5.20.1 opencv-python-headless numpy scipy matplotlib tqdm imageio-ffmpeg==0.6.0
python -I -m pip check
```

Always run scripts with `python -I` (isolated mode). It keeps packages from ROS
or other Python installations out of the environment.

## Recreate the final results

With the embeddings in `outputs/embeddings/` (about 3 minutes, no GPU). The
per-region results (section 5 of `summary.md`) are included when the region
embeddings from `extract_patch_embeddings.py` exist, and skipped otherwise:

```bash
python -I scripts/make_final_results.py
python -I scripts/make_final_results.py --with-videos   # also the two review videos (~12 min)
```

## From scratch (new computer): everything, in order

After the setup above, inside the project folder with `.venv` active.
Times are for an RTX 4070 laptop GPU (about 75 minutes in total).

```bash
python -I scripts/download_and_inspect_50salads.py      # video + action labels (1 min)
python -I scripts/prepare_coarse_labels.py              # coarse labels (seconds)
python -I scripts/compute_first_video_embedding.py      # one V-JEPA 2 clip, downloads 1.3 GB (2 min)
python -I scripts/extract_video_embeddings.py           # V-JEPA 2, M = 64 (17 min)
python -I scripts/extract_short_window_embeddings.py    # V-JEPA 2, M = 4 ... 32 (12 min)
python -I scripts/extract_dino_frame_embeddings.py      # DINOv2, M = 1 ... 64, downloads 350 MB (1 min)
python -I scripts/extract_patch_embeddings.py           # V-JEPA 2 per image region, M = 4, 16, 64 (~25 min)
python -I scripts/make_final_results.py --with-videos   # all figures, tables and both videos (15 min)
```

**Check that you got the same results.** `outputs/final/` is in the repository,
so Git shows what changed after a rerun (the date line in `summary.md` always
changes; the CSV tables should not):

```bash
git diff --stat outputs/final/tables
```

The two review videos are written to `outputs/videos/window_comparison/` (and,
under WSL, copied to `Documents`/`Videos` folders in Windows).

Optional: `python -I scripts/create_alignment_review.py` makes a short video
around four label changes to check the label timing by eye.

## Another video (for example rgb-03-2)

Every analysis script takes `--video-id`; without it, it uses `rgb-01-1`.
The video is downloaded from the same mirror as `rgb-01-1` (SHA-256 checked). The mirror
has 10 of the 50 videos: rgb-01-1, rgb-01-2, rgb-03-2, rgb-05-2, rgb-10-2, rgb-11-2,
rgb-15-2, rgb-18-2, rgb-24-2, rgb-27-2.

Inside the project folder with `.venv` active (times for an RTX 4070 laptop):

```bash
python -I scripts/prepare_video_and_labels.py --video-id rgb-03-2                 # video + labels (1 min)
python -I scripts/extract_vjepa_embeddings.py --video-id rgb-03-2                 # V-JEPA 2, all M + regions (~30 min)
python -I scripts/extract_dino_frame_embeddings.py --video-id rgb-03-2            # DINOv2 (1 min)
python -I scripts/make_final_results.py --video-id rgb-03-2 --with-videos         # results + 2 videos (~15 min)
```

Results: `outputs/final/rgb-03-2/` (summary, figures, tables) and the review
videos `outputs/videos/window_comparison/rgb-03-2_*.mp4`.

The steps and settings are exactly those of `rgb-01-1` (same model, frames,
window lengths M, history W, labels and evaluation). Boundaries in the first
~20 s are not evaluated (the 16 s history is not full yet), as for `rgb-01-1`.

## Scripts

| Group | Script | Purpose |
|---|---|---|
| Data | `download_and_inspect_50salads.py` | download `rgb-01-1.avi` (SHA-256 checked) and its action labels |
| | `prepare_video_and_labels.py --video-id ...` | any other video: video from the same mirror (SHA-256 checked), action and coarse labels |
| | `prepare_coarse_labels.py` | map actions to coarse activities (published `mappinghigh.txt`) |
| | `create_alignment_review.py` | review video of four label changes |
| Embeddings (GPU) | `compute_first_video_embedding.py` | one clip through V-JEPA 2; reference for the next step |
| | `extract_video_embeddings.py` | V-JEPA 2, M = 64, whole video |
| | `extract_short_window_embeddings.py` | V-JEPA 2, M = 4, 8, 16, 32, same timestamps |
| | `extract_dino_frame_embeddings.py` | DINOv2 per frame, averaged over M = 1 ... 64, same timestamps |
| | `extract_patch_embeddings.py` | V-JEPA 2, one vector per image region (8 x 8 grid) instead of one per clip |
| | `extract_vjepa_embeddings.py --video-id ...` | any other video: all V-JEPA 2 embeddings above in one pass (M = 4 ... 64, regions) |
| Analysis (CPU) | `compute_and_plot_surprise.py` | first surprise curve (M = 64, W = 64) |
| | `compare_surprise_histories.py` | history length W = 16 ... 256 |
| | `compare_encoder_windows.py --features vjepa2\|dinov2` | surprise for every M, peaks, fixed-threshold F1 |
| | `plot_encoder_window_figures.py --features vjepa2\|dinov2` | overview and coarse-boundary figures |
| | `evaluate_precision_recall.py` | average precision: surprise vs cosine change vs random |
| | `analyze_peak_timing.py` | are peaks early or late relative to the labels? |
| | `verify_coarse_boundary.py` | is there a peak at the coarse boundary? |
| | `analyze_each_boundary.py` | response after each of the 12 action boundaries: which are caught or missed? |
| | `evaluate_patch_surprise.py` | surprise per image region (average, top 10%, most surprised) vs whole image |
| | `make_final_results.py` | runs all analysis scripts and fills `outputs/final/` (or `outputs/final/<video id>/`) |
| Video | `render_encoder_window_video.py --features vjepa2\|dinov2` | synchronized review video (`outputs/videos/window_comparison/`) |
| Shared code | `experiment_helpers.py`, `plotting_helpers.py` | settings, surprise formula (whole image and per region), labels, matching, drawing |
| Utility (WSL) | `copy_from_downloads.sh` | copy the newest downloaded versions of files into the project |

## Known limitations

* Video-to-label alignment is **provisional**: label row `i` is assumed to be
  decoded frame `i` (7 more decoded frames than label rows, about 0.23 s).
* Results so far are for one video. The videos come from a community mirror
  (checked by SHA-256) because the official dataset site was not reachable; the
  mirror has 10 of the 50 videos. More videos: see "Another video".

## Next steps

* More videos, then fixed settings evaluated across all of them.
* Baselines the TA asked for: pixel and colour-histogram differences, optical
  flow, published training-free methods (ABD, TW-FINCH), other backbones.
* A two-window score (short recent window vs long history) as a true time scale.

## Code style

Descriptive file and variable names, comments that explain each step, and the
shape of every array written next to it (for example `# (1543, 1024)`).
