"""
Does surprise work better when it is measured per image REGION first?

The usual score averages the whole image into one embedding before computing
surprise, so a change confined to the hands is diluted by the unchanged
counter. Here we compute surprise for each of the 64 regions separately
(each region compared with its own history), then combine the regions:

    whole image        the usual score (embedding = average of the 64 regions)
    region average     surprise per region, averaged over all 64 regions
    top 10% regions    average of the 6 most surprised regions
    most surprised     the single most surprised region

If the "averaging hides small changes" explanation is right, "top 10%" and
"most surprised" should catch more action boundaries than "whole image".

Evaluation (the same rules as the other scripts, history W = 64):
    AP at +-1 s and +-2 s, AP at +-1 s after the best delay (-3 ... +3 s),
    height at the coarse boundaries (averaged if there are several), and the
    average response in the 4 s after the action boundaries. Random peaks
    give the reference.

Needs the region embeddings (no GPU here), made by extract_patch_embeddings.py
for rgb-01-1 and by extract_vjepa_embeddings.py for any other video.

Run:
    python -I scripts/evaluate_patch_surprise.py
    python -I scripts/evaluate_patch_surprise.py --video-id rgb-03-2

Outputs:
    outputs/metrics/<video id>_patch_surprise_W64.json and .csv
    outputs/metrics/<video id>_patch_surprise_W64_curves.npz   (used by analyze_each_boundary.py)
    outputs/figures/<video id>_patch_surprise_W64_average_precision.png
    outputs/figures/<video id>_patch_surprise_W64_region_maps.png
"""

from pathlib import Path
import csv
import json
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # draw figures into files, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import our helper files.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment
import plotting_helpers as plotting


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

HISTORY_LENGTH = 64
CANDIDATE_WINDOW_LENGTHS = [4, 8, 16, 32, 64]     # whichever region files exist are used
TOP_FRACTION = 0.10                               # "top 10% regions"
RESPONSE_WINDOW_SECONDS = 4.0                     # look 0 ... 4 s after each boundary
COARSE_SEARCH_HALF_WIDTH_SECONDS = 2.0
DELAYS_IN_SECONDS = np.arange(-3.0, 3.0 + 1e-9, 0.25)
MINIMUM_PEAK_DISTANCE_IN_EMBEDDINGS = 4           # 1 s
NUMBER_OF_RANDOM_TRIALS = 300
RANDOM_SEED = 0
FIGURE_DOTS_PER_INCH = 150

VARIANT_NAMES = ["whole image", "region average", "top 10% regions", "most surprised region"]
VARIANT_COLORS = ["#7f7f7f", "#1f77b4", "#d62728", "#9467bd"]

experiment.accept_video_id_option_only("Surprise per image region compared with the whole image.")
OUTPUT_NAME = f"{experiment.VIDEO_ID}_patch_surprise_W{HISTORY_LENGTH}"
VIDEO_PATH = experiment.video_path()

# The V-JEPA 2 processor resizes the shortest side to 292 pixels and keeps the
# centre 256 x 256. We repeat that to show the regions on what the model saw.
PROCESSOR_SHORTEST_SIDE = 292
PROCESSOR_CROP = 256


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def highest_value_between(z_scores, timestamps, start_time, end_time):
    """Highest z-score with start_time <= time <= end_time (NaN ignored)."""
    inside = (timestamps >= start_time) & (timestamps <= end_time)            # (1543,)
    return float(np.nanmax(z_scores[inside]))


def average_precision_with_delay(ranked_peak_times, boundary_times, tolerance, delay):
    """AP after moving every peak earlier by `delay` seconds."""
    precisions, recalls = experiment.precision_recall_curve(ranked_peak_times - delay, boundary_times, tolerance)
    return experiment.average_precision(precisions, recalls)


def best_delay_average_precision(ranked_peak_times, boundary_times):
    """Best AP (+-1 s) over all delays; ties go to the delay closest to zero."""
    values = np.array([average_precision_with_delay(ranked_peak_times, boundary_times, 1.0, delay)
                       for delay in DELAYS_IN_SECONDS])                       # (25,)
    tied_best = np.flatnonzero(values >= values.max() - 1e-9)
    best_index = int(tied_best[np.argmin(np.abs(DELAYS_IN_SECONDS[tied_best]))])
    return float(DELAYS_IN_SECONDS[best_index]), float(values[best_index])


def model_view_of_frame(frame_bgr):
    """
    Resize and crop a video frame the way the V-JEPA 2 processor does.
    Input (480, 640, 3) BGR -> output (256, 256, 3) RGB.
    """
    height, width = frame_bgr.shape[:2]
    scale = PROCESSOR_SHORTEST_SIDE / min(height, width)
    resized = cv2.resize(frame_bgr, (int(width * scale), int(height * scale)),
                         interpolation=cv2.INTER_LINEAR)                       # (292, 389, 3)
    top = (resized.shape[0] - PROCESSOR_CROP) // 2
    left = (resized.shape[1] - PROCESSOR_CROP) // 2
    cropped = resized[top:top + PROCESSOR_CROP, left:left + PROCESSOR_CROP]      # (256, 256, 3)
    return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# 1. Labels and available region files
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()

window_lengths = [length for length in CANDIDATE_WINDOW_LENGTHS
                  if experiment.region_embedding_path(length).exists()]
if not window_lengths:
    raise SystemExit("STOP: no region embeddings found. Run first:\n"
                     "  python -I scripts/extract_patch_embeddings.py     (rgb-01-1)\n"
                     "  python -I scripts/extract_vjepa_embeddings.py --video-id <video id>     (any other video)")
print(f"Region embeddings found for M = {window_lengths}")


# ---------------------------------------------------------------------------
# 2. Curves and evaluation for every window length and variant
# ---------------------------------------------------------------------------

rows = []                      # summary numbers, one per (M, variant)
saved_curve_names = []         # z-scored curves for analyze_each_boundary.py
saved_curves = []
region_z_by_window = {}        # (1543, 64) z-scored surprise per region, for the maps
candidate_counts = []
timestamps = None

for window_length in window_lengths:
    with np.load(experiment.region_embedding_path(window_length), allow_pickle=False) as saved_file:
        region_embeddings = saved_file["region_embeddings"].astype(np.float32)   # (1543, 64, 1024)
        timestamps = saved_file["timestamps"].astype(np.float64)                 # (1543,)
    number_of_regions = region_embeddings.shape[1]
    top_count = max(1, int(round(TOP_FRACTION * number_of_regions)))             # 6

    evaluation_start, evaluation_end = experiment.evaluation_interval(
        annotations, first_scored_time=timestamps[HISTORY_LENGTH]
    )
    inside_interval = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)   # (1543,)
    action_boundary_times = [time for time in annotations["action_boundary_times"]
                             if evaluation_start < time < evaluation_end]
    coarse_boundary_times = [time for time in annotations["coarse_boundary_times"]
                             if evaluation_start < time < evaluation_end]

    print(f"M={window_length:2d}: computing surprise for {number_of_regions} regions...", flush=True)
    region_surprise = experiment.compute_region_surprise_scores(region_embeddings, HISTORY_LENGTH)  # (1543, 64)

    # Each region's curve as a z-score of itself, for the maps. Shape (1543, 64).
    region_z = np.zeros_like(region_surprise)
    for region_index in range(number_of_regions):
        region_z[:, region_index] = experiment.z_score_curve(region_surprise[:, region_index], inside_interval)
    region_z_by_window[window_length] = region_z

    # Combine the regions in different ways. np.sort puts the largest values last.
    sorted_region_surprise = np.sort(region_surprise, axis=1)                    # (1543, 64)
    whole_image_embeddings = region_embeddings.mean(axis=1).astype(np.float64)   # (1543, 1024)
    scores_by_variant = {
        "whole image": experiment.compute_surprise_scores(whole_image_embeddings, HISTORY_LENGTH)[0],
        "region average": region_surprise.mean(axis=1),
        "top 10% regions": sorted_region_surprise[:, -top_count:].mean(axis=1),
        "most surprised region": sorted_region_surprise[:, -1],
    }

    for variant_name in VARIANT_NAMES:
        z_scores = experiment.z_score_curve(scores_by_variant[variant_name], inside_interval)   # (1543,)
        ranked_times, _ = experiment.ranked_candidate_peaks(
            z_scores, timestamps, inside_interval, MINIMUM_PEAK_DISTANCE_IN_EMBEDDINGS
        )
        candidate_counts.append(len(ranked_times))

        responses = [highest_value_between(z_scores, timestamps, time, time + RESPONSE_WINDOW_SECONDS)
                     for time in action_boundary_times]
        coarse_heights = [highest_value_between(z_scores, timestamps,
                                                time - COARSE_SEARCH_HALF_WIDTH_SECONDS,
                                                time + COARSE_SEARCH_HALF_WIDTH_SECONDS)
                          for time in coarse_boundary_times]
        best_delay, best_delay_value = best_delay_average_precision(ranked_times, action_boundary_times)

        rows.append({
            "window_length": window_length,
            "variant": variant_name,
            "average_precision_1s": average_precision_with_delay(ranked_times, action_boundary_times, 1.0, 0.0),
            "average_precision_2s": average_precision_with_delay(ranked_times, action_boundary_times, 2.0, 0.0),
            "best_delay_seconds": best_delay,
            "average_precision_1s_best_delay": best_delay_value,
            "mean_response_after_action_boundaries": float(np.mean(responses)),
            # Average over the coarse boundaries (NaN if this video has none).
            "coarse_boundary_height": float(np.mean(coarse_heights)) if coarse_heights else float("nan"),
        })
        if variant_name != "whole image":     # "whole image" duplicates the standard V-JEPA 2 curve
            saved_curve_names.append(f"V-JEPA 2 M={window_length} {variant_name}")
            saved_curves.append(z_scores)


# ---------------------------------------------------------------------------
# 3. Random peaks (reference)
# ---------------------------------------------------------------------------

random_generator = np.random.default_rng(RANDOM_SEED)
number_of_random_peaks = int(np.median(candidate_counts))
random_values = {"average_precision_1s": [], "average_precision_2s": [], "average_precision_1s_best_delay": []}
for trial_index in range(NUMBER_OF_RANDOM_TRIALS):
    random_times = random_generator.uniform(evaluation_start, evaluation_end, size=number_of_random_peaks)
    random_values["average_precision_1s"].append(
        average_precision_with_delay(random_times, action_boundary_times, 1.0, 0.0))
    random_values["average_precision_2s"].append(
        average_precision_with_delay(random_times, action_boundary_times, 2.0, 0.0))
    random_values["average_precision_1s_best_delay"].append(
        best_delay_average_precision(random_times, action_boundary_times)[1])
random_summary = {name: {"mean": float(np.mean(values)), "std": float(np.std(values))}
                  for name, values in random_values.items()}


# ---------------------------------------------------------------------------
# 4. Print and save the numbers
# ---------------------------------------------------------------------------

print(f"\n{len(action_boundary_times)} action boundaries | history W={HISTORY_LENGTH} | "
      f"response = highest z within {RESPONSE_WINDOW_SECONDS:.0f} s after a boundary\n")
print(f"{'M':>3s}  {'variant':22s} | {'AP@1s':>6s} {'AP@2s':>6s} {'best delay':>10s} {'AP@1s shifted':>13s} | "
      f"{'mean response':>13s} {'coarse height':>13s}")
for row in rows:
    print(f"{row['window_length']:3d}  {row['variant']:22s} | {row['average_precision_1s']:6.3f} "
          f"{row['average_precision_2s']:6.3f} {row['best_delay_seconds']:+9.2f}s "
          f"{row['average_precision_1s_best_delay']:13.3f} | "
          f"{row['mean_response_after_action_boundaries']:+13.2f} {row['coarse_boundary_height']:+13.2f}")
print(f"\nRandom peaks: AP@1s {random_summary['average_precision_1s']['mean']:.3f} "
      f"+- {random_summary['average_precision_1s']['std']:.3f} | "
      f"AP@2s {random_summary['average_precision_2s']['mean']:.3f} "
      f"+- {random_summary['average_precision_2s']['std']:.3f} | "
      f"AP@1s shifted {random_summary['average_precision_1s_best_delay']['mean']:.3f} "
      f"+- {random_summary['average_precision_1s_best_delay']['std']:.3f}")

experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
(experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.json").write_text(json.dumps({
    "video_id": experiment.VIDEO_ID,
    "history_length": HISTORY_LENGTH,
    "regions": f"{experiment.REGION_GRID_SIZE} x {experiment.REGION_GRID_SIZE}",
    "top_fraction": TOP_FRACTION,
    "results": rows,
    "random_peaks": random_summary,
}, indent=2) + "\n", encoding="utf-8")

with (experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

np.savez_compressed(
    experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}_curves.npz",
    timestamps=timestamps,                           # (1543,)
    curve_names=np.array(saved_curve_names),         # (number of curves,)
    z_curves=np.stack(saved_curves),                 # (number of curves, 1543)
)
print(f"\nSaved numbers and curves in {experiment.METRICS_DIRECTORY}")


# ---------------------------------------------------------------------------
# 5. Figure 1: AP for every window length and variant
# ---------------------------------------------------------------------------

experiment.FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
panel_keys = ["average_precision_1s", "average_precision_2s", "average_precision_1s_best_delay"]
panel_titles = ["AP, ±1 s", "AP, ±2 s", "AP, ±1 s after the best delay"]

ap_figure, ap_axes = plt.subplots(1, len(panel_keys), figsize=(15, 4.5), sharey=True)
group_positions = np.arange(len(window_lengths))            # (number of window lengths,)
bar_width = 0.8 / len(VARIANT_NAMES)

for panel_index, panel_key in enumerate(panel_keys):
    axis = ap_axes[panel_index]
    for variant_index, variant_name in enumerate(VARIANT_NAMES):
        values = [row[panel_key] for length in window_lengths for row in rows
                  if row["window_length"] == length and row["variant"] == variant_name]
        axis.bar(group_positions + (variant_index - 1.5) * bar_width, values, width=bar_width,
                 color=VARIANT_COLORS[variant_index])
    random_mean = random_summary[panel_key]["mean"]
    random_spread = random_summary[panel_key]["std"]
    axis.axhspan(random_mean - random_spread, random_mean + random_spread, color="gray", alpha=0.2)
    axis.axhline(random_mean, color="gray", linestyle="--", linewidth=1)
    axis.set_xticks(group_positions)
    axis.set_xticklabels([f"M={length}" for length in window_lengths])
    axis.set_title(panel_titles[panel_index], fontsize=11)
    axis.grid(axis="y", alpha=0.25)
ap_axes[0].set_ylabel("average precision (action boundaries)")
legend_handles = [Patch(color=VARIANT_COLORS[index], label=name) for index, name in enumerate(VARIANT_NAMES)]
legend_handles.append(Line2D([], [], color="gray", linestyle="--", label="random peaks (mean ± std)"))
ap_axes[-1].legend(handles=legend_handles, fontsize=8, loc="upper right")
ap_figure.suptitle(f"{experiment.VIDEO_ID}: V-JEPA 2 surprise per image region vs whole image "
                   f"(history W={HISTORY_LENGTH}, {len(action_boundary_times)} action boundaries, one video)",
                   fontsize=11)
ap_figure.tight_layout()
ap_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}_average_precision.png"
ap_figure.savefig(ap_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(ap_figure)
print(f"Saved figure: {ap_path}")


# ---------------------------------------------------------------------------
# 6. Figure 2: WHERE in the image the surprise is, after each action boundary
# ---------------------------------------------------------------------------

# Use the middle window length (M=16 when 4, 16, 64 are available).
map_window_length = window_lengths[len(window_lengths) // 2]
region_z = region_z_by_window[map_window_length]                    # (1543, 64)
grid_size = experiment.REGION_GRID_SIZE

# One video frame per boundary, 2 s after it (where the timing check found the response).
video_reader = cv2.VideoCapture(str(VIDEO_PATH))
video_frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)        # 30.0
wanted_frames = {}                                                  # frame number -> boundary time
for time in action_boundary_times:
    wanted_frames[int(round((time + 2.0) * video_frames_per_second))] = time
frames_by_boundary = {}
frame_index = 0
last_wanted = max(wanted_frames)
while frame_index <= last_wanted:
    success, frame_bgr = video_reader.read()
    if not success:
        break
    if frame_index in wanted_frames:
        frames_by_boundary[wanted_frames[frame_index]] = model_view_of_frame(frame_bgr)   # (256, 256, 3)
    frame_index += 1
video_reader.release()

coarse_times = [time for time in annotations["coarse_boundary_times"]]
action_segments = annotations["action_segments"]
number_of_columns = 4
number_of_rows = int(np.ceil(len(action_boundary_times) / number_of_columns))
map_figure, map_axes = plt.subplots(number_of_rows, number_of_columns,
                                    figsize=(4 * number_of_columns, 4.3 * number_of_rows), squeeze=False)

for boundary_index, boundary_time in enumerate(action_boundary_times):
    axis = map_axes[boundary_index // number_of_columns][boundary_index % number_of_columns]

    # Highest z of each region in the 4 s after the boundary -> (64,) -> (8, 8).
    after_boundary = (timestamps >= boundary_time) & (timestamps <= boundary_time + RESPONSE_WINDOW_SECONDS)
    region_response = np.nanmax(region_z[after_boundary], axis=0).reshape(grid_size, grid_size)

    if boundary_time in frames_by_boundary:
        axis.imshow(frames_by_boundary[boundary_time], extent=(0, 256, 256, 0))
    heatmap = axis.imshow(region_response, extent=(0, 256, 256, 0), cmap="magma",
                          vmin=0, vmax=6, alpha=0.55, interpolation="nearest")

    # Label: "from -> to" action names.
    previous_label = next(segment["label"] for segment in action_segments
                          if segment["end_seconds"] == boundary_time)
    next_label = next(segment["label"] for segment in action_segments
                      if segment["start_seconds"] == boundary_time)
    coarse_mark = "  (COARSE)" if any(abs(boundary_time - time) < 1e-6 for time in coarse_times) else ""
    axis.set_title(f"{boundary_time:.1f} s{coarse_mark}\n{plotting.readable_label(previous_label)} → "
                   f"{plotting.readable_label(next_label)}\nmax region z = {region_response.max():.1f}",
                   fontsize=8)
    axis.set_xticks([])
    axis.set_yticks([])

for empty_index in range(len(action_boundary_times), number_of_rows * number_of_columns):
    map_axes[empty_index // number_of_columns][empty_index % number_of_columns].axis("off")

map_figure.colorbar(heatmap, ax=map_axes, shrink=0.6, label="highest region z-score, 0-4 s after the boundary")
map_figure.suptitle(f"Where the V-JEPA 2 surprise is (M={map_window_length}, {grid_size} x {grid_size} regions "
                    "on the model's 256 x 256 view; frame shown 2 s after each boundary)", fontsize=11)
map_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}_region_maps.png"
map_figure.savefig(map_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(map_figure)
print(f"Saved figure: {map_path}")
print("PASS: patch-level surprise evaluated.")
