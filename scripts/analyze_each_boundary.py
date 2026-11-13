"""
Which action boundaries are caught, and which are missed?

The average precision numbers summarize all action boundaries at once (12 in rgb-01-1).
This script looks at each boundary separately: for every curve it reports
the highest z-score in the 4 seconds AFTER the boundary (the timing check
showed that responses come about 2 s late).

A boundary counts as "caught" by a curve when that response is higher than
95% of the responses the same curve gives after RANDOM moments that are away
from every annotated boundary (more than 2 s before it and more than 6 s after
it). This is fairer than a fixed z > 2, because noisy curves reach high values
by chance.

Curves included:
    V-JEPA 2 and DINOv2, every window length M: surprise and cosine change
    V-JEPA 2 region-based surprise, if evaluate_patch_surprise.py has been run

Run (no GPU):
    python -I scripts/analyze_each_boundary.py
    python -I scripts/analyze_each_boundary.py --video-id rgb-03-2

Outputs:
    outputs/metrics/<video id>_each_boundary_W64.csv
    outputs/figures/<video id>_each_boundary_W64.png
"""

from pathlib import Path
import csv
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")          # draw figures into files, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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
RESPONSE_WINDOW_SECONDS = 4.0          # look 0 ... 4 s after each boundary
CHANCE_PERCENTILE = 95
NUMBER_OF_RANDOM_MOMENTS = 2000
# Random moments must stay away from annotated boundaries, otherwise the
# "chance level" would itself contain boundary responses.
EXCLUDE_BEFORE_BOUNDARY_SECONDS = 2.0
EXCLUDE_AFTER_BOUNDARY_SECONDS = RESPONSE_WINDOW_SECONDS + 2.0
RANDOM_SEED = 0
FIGURE_DOTS_PER_INCH = 150

experiment.accept_video_id_option_only("Which action boundaries are caught, and which are missed?")
OUTPUT_NAME = f"{experiment.VIDEO_ID}_each_boundary_W{HISTORY_LENGTH}"
PATCH_CURVES_PATH = (experiment.METRICS_DIRECTORY
                     / f"{experiment.VIDEO_ID}_patch_surprise_W{HISTORY_LENGTH}_curves.npz")
SHORT_MODEL_NAMES = {"vjepa2": "V-JEPA 2", "dinov2": "DINOv2"}


def highest_value_between(z_scores, timestamps, start_time, end_time):
    """Highest z-score with start_time <= time <= end_time (NaN ignored)."""
    inside = (timestamps >= start_time) & (timestamps <= end_time)            # (1543,)
    return float(np.nanmax(z_scores[inside]))


# ---------------------------------------------------------------------------
# 1. Labels, boundaries and every curve as a z-score
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()
action_segments = annotations["action_segments"]

curve_names = []        # list of strings
z_curves = []           # list of arrays, each (1543,)
timestamps = None

for feature_set_name, feature_set in experiment.FEATURE_SETS.items():
    window_lengths = feature_set["window_lengths"]
    if not all(experiment.embedding_path(feature_set_name, length).exists() for length in window_lengths):
        print(f"Skipping {feature_set_name}: some embedding files are missing.")
        continue
    for score_name in ["surprise", "cosine change"]:
        for window_length in window_lengths:
            embeddings, timestamps = experiment.load_embeddings(
                experiment.embedding_path(feature_set_name, window_length)
            )                                                            # (1543, D), (1543,)
            evaluation_start, evaluation_end = experiment.evaluation_interval(
                annotations, first_scored_time=timestamps[HISTORY_LENGTH]
            )
            inside_interval = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)
            if score_name == "surprise":
                scores = experiment.compute_surprise_scores(embeddings, HISTORY_LENGTH)[0]
            else:
                scores = experiment.compute_consecutive_cosine_distance(embeddings)
            curve_names.append(f"{SHORT_MODEL_NAMES[feature_set_name]} M={window_length} {score_name}")
            z_curves.append(experiment.z_score_curve(scores, inside_interval))
    print(f"{feature_set_name}: curves computed")

if PATCH_CURVES_PATH.exists():
    with np.load(PATCH_CURVES_PATH, allow_pickle=False) as patch_file:
        patch_timestamps = patch_file["timestamps"]
        if timestamps is not None and not np.allclose(patch_timestamps, timestamps):
            raise SystemExit("STOP: region curves use different timestamps.")
        timestamps = patch_timestamps
        for name, curve in zip(patch_file["curve_names"], patch_file["z_curves"]):
            curve_names.append(str(name))
            z_curves.append(curve)
    print("region-based curves added")
else:
    print("No region-based curves yet (run evaluate_patch_surprise.py to add them).")

if not z_curves:
    raise SystemExit("STOP: no curves found.")

evaluation_start, evaluation_end = experiment.evaluation_interval(
    annotations, first_scored_time=timestamps[HISTORY_LENGTH]
)
action_boundary_times = [time for time in annotations["action_boundary_times"]
                         if evaluation_start < time < evaluation_end]
coarse_boundary_times = annotations["coarse_boundary_times"]


def boundary_description(boundary_time):
    """'cut tomato -> place tomato into bowl' for the boundary at this time."""
    previous_label = next(segment["label"] for segment in action_segments if segment["end_seconds"] == boundary_time)
    next_label = next(segment["label"] for segment in action_segments if segment["start_seconds"] == boundary_time)
    return f"{plotting.readable_label(previous_label)} → {plotting.readable_label(next_label)}"


# ---------------------------------------------------------------------------
# 2. Response after every boundary, and the chance level of every curve
# ---------------------------------------------------------------------------

number_of_curves = len(z_curves)
number_of_boundaries = len(action_boundary_times)

# responses[b, c] = highest z of curve c in the 4 s after boundary b. Shape (boundaries, curves).
responses = np.zeros((number_of_boundaries, number_of_curves))
for boundary_index, boundary_time in enumerate(action_boundary_times):
    for curve_index in range(number_of_curves):
        responses[boundary_index, curve_index] = highest_value_between(
            z_curves[curve_index], timestamps, boundary_time, boundary_time + RESPONSE_WINDOW_SECONDS
        )

# Chance level: the same measurement after random moments AWAY from boundaries.
random_generator = np.random.default_rng(RANDOM_SEED)
all_boundary_times = annotations["action_boundary_times"] + annotations["coarse_boundary_times"]
random_moments = []
number_of_attempts = 0
maximum_attempts = 500 * NUMBER_OF_RANDOM_MOMENTS      # stops the search if boundaries leave (almost) no free time
while len(random_moments) < NUMBER_OF_RANDOM_MOMENTS and number_of_attempts < maximum_attempts:
    number_of_attempts += 1
    moment = random_generator.uniform(evaluation_start, evaluation_end - RESPONSE_WINDOW_SECONDS)
    window_end = moment + RESPONSE_WINDOW_SECONDS
    near_a_boundary = False
    for boundary_time in all_boundary_times:
        excluded_start = boundary_time - EXCLUDE_BEFORE_BOUNDARY_SECONDS
        excluded_end = boundary_time + EXCLUDE_AFTER_BOUNDARY_SECONDS
        if window_end > excluded_start and moment < excluded_end:     # the two intervals overlap
            near_a_boundary = True
            break
    if not near_a_boundary:
        random_moments.append(moment)

if len(random_moments) < 100:
    raise SystemExit(f"STOP: only {len(random_moments)} random moments fit between the boundaries of this video; "
                     "the chance level cannot be estimated. Shorten EXCLUDE_AFTER_BOUNDARY_SECONDS.")

# Share of the video where a random moment was allowed. When boundaries are close
# together, little time is left and the chance level describes only those few calm parts.
allowed_share = len(random_moments) / number_of_attempts
print(f"\nChance level from {len(random_moments)} random moments; they fit in "
      f"{100 * allowed_share:.0f}% of the evaluation interval.")
if allowed_share < 0.25:
    print("WARNING: boundaries are close together in this video, so the chance level comes from a small, "
          "calm part of it. 'Caught' counts are optimistic; compare responses between curves instead.")

chance_level = np.zeros(number_of_curves)                  # (curves,)
for curve_index in range(number_of_curves):
    random_responses = [highest_value_between(z_curves[curve_index], timestamps, moment,
                                              moment + RESPONSE_WINDOW_SECONDS)
                        for moment in random_moments]
    chance_level[curve_index] = np.percentile(random_responses, CHANCE_PERCENTILE)

caught = responses > chance_level[np.newaxis, :]          # (boundaries, curves) True/False


# ---------------------------------------------------------------------------
# 3. Print: per boundary, and per curve
# ---------------------------------------------------------------------------

print(f"\nResponse = highest z within {RESPONSE_WINDOW_SECONDS:.0f} s after the boundary; "
      f"'caught' = above that curve's {CHANCE_PERCENTILE}% chance level.\n")
print(f"{'time':>7s}  {'boundary':52s} {'caught by':>10s}  best curve")
for boundary_index, boundary_time in enumerate(action_boundary_times):
    best_curve = int(np.argmax(responses[boundary_index]))
    coarse_mark = " (COARSE)" if any(abs(boundary_time - time) < 1e-6 for time in coarse_boundary_times) else ""
    print(f"{boundary_time:6.1f}s  {(boundary_description(boundary_time) + coarse_mark)[:52]:52s} "
          f"{int(caught[boundary_index].sum()):3d} of {number_of_curves:<3d}  "
          f"{curve_names[best_curve]} (z = {responses[boundary_index, best_curve]:+.1f})")

print(f"\nBoundaries caught by each curve (out of {number_of_boundaries}), best first:")
caught_counts = caught.sum(axis=0)                         # (curves,)
for curve_index in np.argsort(-caught_counts, kind="stable"):
    print(f"  {caught_counts[curve_index]:2d}  {curve_names[curve_index]}  "
          f"(chance level z = {chance_level[curve_index]:+.2f})")
print(f"\nWith {number_of_boundaries} boundaries and a 95% chance level, about "
      f"{0.05 * number_of_boundaries:.1f} boundaries per curve are expected to be 'caught' by luck.")


# ---------------------------------------------------------------------------
# 4. Save the table (one row per boundary) and the heatmap figure
# ---------------------------------------------------------------------------

experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
csv_path = experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.csv"
with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["boundary_seconds", "boundary", "is_coarse"] + curve_names)
    for boundary_index, boundary_time in enumerate(action_boundary_times):
        is_coarse = any(abs(boundary_time - time) < 1e-6 for time in coarse_boundary_times)
        writer.writerow([f"{boundary_time:.3f}", boundary_description(boundary_time), is_coarse]
                        + [f"{value:.3f}" for value in responses[boundary_index]])
    writer.writerow(["", f"chance level ({CHANCE_PERCENTILE}%)", ""]
                    + [f"{value:.3f}" for value in chance_level])
    writer.writerow(["", "boundaries caught", ""] + [str(int(count)) for count in caught_counts])
print(f"\nSaved table: {csv_path}")

figure_width = max(10, 0.42 * number_of_curves + 5)
figure, axis = plt.subplots(figsize=(figure_width, 0.45 * number_of_boundaries + 4))
image = axis.imshow(responses, cmap="viridis", vmin=-1, vmax=5, aspect="auto")

for boundary_index in range(number_of_boundaries):
    for curve_index in range(number_of_curves):
        value = responses[boundary_index, curve_index]
        is_caught = caught[boundary_index, curve_index]
        axis.text(curve_index, boundary_index, f"{value:.1f}", ha="center", va="center", fontsize=6,
                  color="white" if value < 2.5 else "black", fontweight="bold" if is_caught else "normal")
        if is_caught:
            axis.add_patch(Rectangle((curve_index - 0.5, boundary_index - 0.5), 1, 1,
                                     fill=False, edgecolor="red", linewidth=1.2))

row_labels = []
for boundary_time in action_boundary_times:
    coarse_mark = "  (COARSE)" if any(abs(boundary_time - time) < 1e-6 for time in coarse_boundary_times) else ""
    row_labels.append(f"{boundary_time:5.1f} s  {boundary_description(boundary_time)}{coarse_mark}")
axis.set_yticks(range(number_of_boundaries))
axis.set_yticklabels(row_labels, fontsize=7)
axis.set_xticks(range(number_of_curves))
axis.set_xticklabels([f"{name}  [{int(count)}]" for name, count in zip(curve_names, caught_counts)],
                     rotation=90, fontsize=7)
figure.colorbar(image, ax=axis, shrink=0.8, label=f"highest z-score within {RESPONSE_WINDOW_SECONDS:.0f} s after the boundary")
axis.set_title(f"{experiment.VIDEO_ID}: response after each action boundary | red box = above the curve's "
               f"{CHANCE_PERCENTILE}% chance level | [n] = boundaries caught", fontsize=10)
figure.tight_layout()
figure_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}.png"
experiment.FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
figure.savefig(figure_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(figure)
print(f"Saved figure: {figure_path}")
print("PASS: per-boundary analysis finished.")
