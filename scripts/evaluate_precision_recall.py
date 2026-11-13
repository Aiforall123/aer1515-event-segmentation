"""
Threshold-free evaluation of event-boundary detection: precision-recall curves.

Why this script?
----------------
The F1 numbers from compare_encoder_windows.py depend on ONE chosen threshold
(curve mean + 0.5 x standard deviation). A different threshold could change
which window looks best. Here we avoid choosing a threshold:

    1. Find every local maximum ("candidate peak") of a score curve.
    2. Sort the candidates from highest to lowest.
    3. Evaluate the top 1, top 2, top 3, ... peaks. Each step gives one
       (recall, precision) point. Together they form a precision-recall curve.

Each new peak claims the nearest annotated boundary that is within the
tolerance and not claimed yet (the same rule used for object-detection AP).

Summary numbers per curve
-------------------------
    AP        average precision = area under the precision-recall curve.
              Higher is better. Random peaks give a low AP (printed for comparison).
    best F1   the highest F1 over all thresholds. OPTIMISTIC: it picks the best
              threshold using the labels, so report it only next to AP.
    F1@B      F1 when we keep exactly as many peaks as there are boundaries
              (B = 12 in rgb-01-1).

Scores compared (for every window length M of every available feature set)
----------------------------------------------------------------------------
    surprise        the paper's score with history W = 64 embeddings
    cosine change   1 - cosine similarity between consecutive embeddings
                    (simple baseline with no history window)
    random          random peak times (lower bound)

Only the ACTION boundaries are evaluated (12 in rgb-01-1): a video has only
one to three coarse boundaries, too few for a precision-recall curve.

No GPU is needed. Run after the embeddings exist:
    python -I scripts/evaluate_precision_recall.py
or only one feature set, or another video:
    python -I scripts/evaluate_precision_recall.py --features vjepa2
    python -I scripts/evaluate_precision_recall.py --video-id rgb-03-2
"""

from pathlib import Path
import argparse
import csv
import json
import sys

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
TOLERANCES_IN_SECONDS = [1.0, 2.0]
MINIMUM_SECONDS_BETWEEN_PEAKS = 1.0
NUMBER_OF_RANDOM_TRIALS = 500
RANDOM_SEED = 0
FIGURE_DOTS_PER_INCH = 150

SCORE_NAMES = ["surprise", "cosine change"]

argument_parser = argparse.ArgumentParser(description="Precision-recall evaluation of boundary scores.")
argument_parser.add_argument("--features", nargs="+", default=list(experiment.FEATURE_SETS),
                             help="feature sets to evaluate (default: all that exist)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()

OUTPUT_NAME = f"{experiment.VIDEO_ID}_precision_recall_W{HISTORY_LENGTH}"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

# ranked_candidate_peaks, precision_recall_curve and average_precision are in
# experiment_helpers.py, because analyze_peak_timing.py uses them too.

def summarize_curve(precisions, recalls, number_of_boundaries):
    """
    AP, best F1 and F1 when keeping as many peaks as there are boundaries.

    AP = sum over steps of  precision x (increase in recall at that step).
    """
    curve_average_precision = experiment.average_precision(precisions, recalls)

    f1_scores = np.zeros(len(precisions))
    for step_index in range(len(precisions)):
        precision = precisions[step_index]
        recall = recalls[step_index]
        if precision + recall > 0:
            f1_scores[step_index] = 2 * precision * recall / (precision + recall)

    if len(f1_scores) >= number_of_boundaries:
        f1_at_number_of_boundaries = float(f1_scores[number_of_boundaries - 1])
    else:
        f1_at_number_of_boundaries = float("nan")

    best_step = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
    return {
        "average_precision": curve_average_precision,
        "best_f1": float(f1_scores[best_step]) if len(f1_scores) > 0 else 0.0,
        "peaks_at_best_f1": best_step + 1,
        "f1_at_number_of_boundaries": f1_at_number_of_boundaries,
    }


# ---------------------------------------------------------------------------
# 1. Labels and which feature sets are available
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()

available_feature_sets = []
for feature_set_name in arguments.features:
    if feature_set_name not in experiment.FEATURE_SETS:
        raise SystemExit(f"STOP: unknown feature set '{feature_set_name}'. "
                         f"Choose from {list(experiment.FEATURE_SETS)}.")
    window_lengths = experiment.FEATURE_SETS[feature_set_name]["window_lengths"]
    missing_files = [experiment.embedding_path(feature_set_name, length) for length in window_lengths
                     if not experiment.embedding_path(feature_set_name, length).exists()]
    if missing_files:
        print(f"Skipping {feature_set_name}: {len(missing_files)} embedding file(s) missing, "
              f"for example {missing_files[0].name}")
        continue
    available_feature_sets.append(feature_set_name)

if not available_feature_sets:
    raise SystemExit("STOP: no complete set of embedding files found.")

minimum_distance_in_embeddings = int(round(
    MINIMUM_SECONDS_BETWEEN_PEAKS * experiment.SAMPLED_FRAMES_PER_SECOND / experiment.STEP_IN_SAMPLED_FRAMES
))                                                                   # 1 s / 0.25 s = 4


# ---------------------------------------------------------------------------
# 2. Precision-recall curves for every feature set, window and score
# ---------------------------------------------------------------------------

summary_rows = []          # one dictionary per (feature set, window, score, tolerance)
curves_for_plotting = []   # the same, plus the precision and recall arrays
largest_number_of_candidates = 0
evaluation_start = None
evaluation_end = None
action_boundary_times = None

for feature_set_name in available_feature_sets:
    feature_set = experiment.FEATURE_SETS[feature_set_name]
    print(f"\n{feature_set['display_name']}")

    for window_length in feature_set["window_lengths"]:
        embeddings, timestamps = experiment.load_embeddings(
            experiment.embedding_path(feature_set_name, window_length)
        )                                                            # (1543, D), (1543,)

        # Same evaluation interval and boundaries as compare_encoder_windows.py.
        evaluation_start, evaluation_end = experiment.evaluation_interval(
            annotations, first_scored_time=timestamps[HISTORY_LENGTH]
        )
        action_boundary_times = [time for time in annotations["action_boundary_times"]
                                 if evaluation_start < time < evaluation_end]
        number_of_boundaries = len(action_boundary_times)
        inside_interval = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)   # (1543,)

        scores_by_name = {
            "surprise": experiment.compute_surprise_scores(embeddings, HISTORY_LENGTH)[0],    # (1543,)
            "cosine change": experiment.compute_consecutive_cosine_distance(embeddings),     # (1543,)
        }

        for score_name in SCORE_NAMES:
            ranked_times, ranked_heights = experiment.ranked_candidate_peaks(
                scores_by_name[score_name], timestamps, inside_interval, minimum_distance_in_embeddings
            )
            largest_number_of_candidates = max(largest_number_of_candidates, len(ranked_times))

            for tolerance in TOLERANCES_IN_SECONDS:
                precisions, recalls = experiment.precision_recall_curve(ranked_times, action_boundary_times, tolerance)
                curve_summary = summarize_curve(precisions, recalls, number_of_boundaries)

                row = {
                    "feature_set": feature_set_name,
                    "window_length": window_length,
                    "score": score_name,
                    "tolerance_seconds": tolerance,
                    "number_of_candidates": len(ranked_times),
                    **curve_summary,
                }
                summary_rows.append(row)
                curves_for_plotting.append({**row, "precisions": precisions, "recalls": recalls})

        print(f"  M={window_length:2d} done")


# ---------------------------------------------------------------------------
# 3. Random baseline: random peak times in random order
# ---------------------------------------------------------------------------

random_generator = np.random.default_rng(RANDOM_SEED)
random_summary = {}
random_mean_curves = {}

for tolerance in TOLERANCES_IN_SECONDS:
    trial_average_precisions = []
    trial_f1_at_boundaries = []
    precision_sums = np.zeros(largest_number_of_candidates)
    recall_sums = np.zeros(largest_number_of_candidates)

    for trial_index in range(NUMBER_OF_RANDOM_TRIALS):
        random_times = random_generator.uniform(evaluation_start, evaluation_end,
                                                size=largest_number_of_candidates)   # already in random order
        precisions, recalls = experiment.precision_recall_curve(random_times, action_boundary_times, tolerance)
        trial_summary = summarize_curve(precisions, recalls, len(action_boundary_times))
        trial_average_precisions.append(trial_summary["average_precision"])
        trial_f1_at_boundaries.append(trial_summary["f1_at_number_of_boundaries"])
        precision_sums += precisions
        recall_sums += recalls

    random_summary[f"{tolerance:.0f}s"] = {
        "average_precision_mean": float(np.mean(trial_average_precisions)),
        "average_precision_std": float(np.std(trial_average_precisions)),
        "f1_at_number_of_boundaries_mean": float(np.mean(trial_f1_at_boundaries)),
        "f1_at_number_of_boundaries_std": float(np.std(trial_f1_at_boundaries)),
    }
    random_mean_curves[tolerance] = (precision_sums / NUMBER_OF_RANDOM_TRIALS,
                                     recall_sums / NUMBER_OF_RANDOM_TRIALS)


# ---------------------------------------------------------------------------
# 4. Print a readable table
# ---------------------------------------------------------------------------

def find_row(feature_set_name, window_length, score_name, tolerance):
    for row in summary_rows:
        if (row["feature_set"] == feature_set_name and row["window_length"] == window_length
                and row["score"] == score_name and row["tolerance_seconds"] == tolerance):
            return row
    return None


print(f"\nAction boundaries: {len(action_boundary_times)} | evaluation interval "
      f"{evaluation_start:.2f}-{evaluation_end:.2f} s | history W={HISTORY_LENGTH} for surprise")
print("best F1 is optimistic (threshold chosen with the labels); compare methods with AP.\n")
print(f"{'features':8s} {'M':>3s}  {'score':14s} | {'AP@1s':>6s} {'bestF1':>6s} {'F1@B':>6s} | "
      f"{'AP@2s':>6s} {'bestF1':>6s} {'F1@B':>6s}")
for feature_set_name in available_feature_sets:
    for window_length in experiment.FEATURE_SETS[feature_set_name]["window_lengths"]:
        for score_name in SCORE_NAMES:
            one_second = find_row(feature_set_name, window_length, score_name, 1.0)
            two_seconds = find_row(feature_set_name, window_length, score_name, 2.0)
            print(f"{feature_set_name:8s} {window_length:3d}  {score_name:14s} | "
                  f"{one_second['average_precision']:6.3f} {one_second['best_f1']:6.3f} "
                  f"{one_second['f1_at_number_of_boundaries']:6.3f} | "
                  f"{two_seconds['average_precision']:6.3f} {two_seconds['best_f1']:6.3f} "
                  f"{two_seconds['f1_at_number_of_boundaries']:6.3f}")
    print()

for tolerance_key, values in random_summary.items():
    print(f"random   (+-{tolerance_key}): AP {values['average_precision_mean']:.3f} "
          f"+- {values['average_precision_std']:.3f} | F1@B {values['f1_at_number_of_boundaries_mean']:.3f} "
          f"+- {values['f1_at_number_of_boundaries_std']:.3f}")


# ---------------------------------------------------------------------------
# 5. Save the numbers (JSON and CSV)
# ---------------------------------------------------------------------------

experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
json_path = experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.json"
csv_path = experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.csv"

json_path.write_text(json.dumps({
    "video_id": experiment.VIDEO_ID,
    "history_length": HISTORY_LENGTH,
    "evaluation_interval_seconds": [evaluation_start, evaluation_end],
    "number_of_action_boundaries": len(action_boundary_times),
    "matching": "peaks added highest first; each claims the nearest unclaimed boundary within tolerance",
    "minimum_seconds_between_peaks": MINIMUM_SECONDS_BETWEEN_PEAKS,
    "results": summary_rows,
    "random_baseline": random_summary,
}, indent=2) + "\n", encoding="utf-8")

with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    for row in summary_rows:
        writer.writerow(row)

print(f"\nSaved metrics: {json_path}")
print(f"Saved table:   {csv_path}")


# ---------------------------------------------------------------------------
# 6. Figure 1: precision-recall curves at +-1 s
# ---------------------------------------------------------------------------

experiment.FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
plotted_tolerance = 1.0

curve_figure, curve_axes = plt.subplots(
    len(available_feature_sets), len(SCORE_NAMES),
    figsize=(11, 4.2 * len(available_feature_sets)),
    sharex=True, sharey=True, squeeze=False,
)
random_precisions, random_recalls = random_mean_curves[plotted_tolerance]

for row_index, feature_set_name in enumerate(available_feature_sets):
    for column_index, score_name in enumerate(SCORE_NAMES):
        axis = curve_axes[row_index][column_index]
        axis.plot(random_recalls, random_precisions, color="gray", linewidth=1.5,
                  linestyle="--", label="random (mean)")

        for curve in curves_for_plotting:
            if (curve["feature_set"] != feature_set_name or curve["score"] != score_name
                    or curve["tolerance_seconds"] != plotted_tolerance):
                continue
            color = plotting.color_for_window(curve["window_length"])
            axis.plot(curve["recalls"], curve["precisions"], color=color, linewidth=1.4,
                      label=f"M={curve['window_length']} (AP {curve['average_precision']:.2f})")
            # Mark the point where we keep as many peaks as there are boundaries.
            number_of_boundaries = len(action_boundary_times)
            if len(curve["recalls"]) >= number_of_boundaries:
                axis.plot(curve["recalls"][number_of_boundaries - 1],
                          curve["precisions"][number_of_boundaries - 1], "o", color=color, markersize=5)

        axis.set_title(f"{experiment.FEATURE_SETS[feature_set_name]['display_name']}\n{score_name}",
                       fontsize=10)
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, loc="upper right")
        if column_index == 0:
            axis.set_ylabel("precision")
        if row_index == len(available_feature_sets) - 1:
            axis.set_xlabel("recall")

curve_figure.suptitle(
    f"{experiment.VIDEO_ID}: precision-recall for action boundaries (+-{plotted_tolerance:.0f} s) | "
    f"dots: top-{len(action_boundary_times)} peaks",
    fontsize=11,
)
curve_figure.tight_layout()
curve_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}_curves_1s.png"
curve_figure.savefig(curve_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(curve_figure)
print(f"Saved precision-recall curves: {curve_path}")


# ---------------------------------------------------------------------------
# 7. Figure 2: average precision for every window, both scores, both tolerances
# ---------------------------------------------------------------------------

# One group of bars per (feature set, window length).
group_labels = []
group_keys = []
for feature_set_name in available_feature_sets:
    short_name = "V-JEPA 2" if feature_set_name == "vjepa2" else "DINOv2"
    for window_length in experiment.FEATURE_SETS[feature_set_name]["window_lengths"]:
        group_labels.append(f"{short_name}\nM={window_length}")
        group_keys.append((feature_set_name, window_length))

group_positions = np.arange(len(group_keys))       # (number_of_groups,)
bar_width = 0.38

ap_figure, ap_axes = plt.subplots(len(TOLERANCES_IN_SECONDS), 1,
                                  figsize=(max(9, 0.9 * len(group_keys) + 2), 7.5), sharex=True)

for tolerance_index, tolerance in enumerate(TOLERANCES_IN_SECONDS):
    axis = ap_axes[tolerance_index]

    surprise_values = []
    cosine_values = []
    bar_colors = []
    for feature_set_name, window_length in group_keys:
        surprise_values.append(find_row(feature_set_name, window_length, "surprise", tolerance)["average_precision"])
        cosine_values.append(find_row(feature_set_name, window_length, "cosine change", tolerance)["average_precision"])
        bar_colors.append(plotting.color_for_window(window_length))

    axis.bar(group_positions - bar_width / 2, surprise_values, width=bar_width, color=bar_colors)
    axis.bar(group_positions + bar_width / 2, cosine_values, width=bar_width, color=bar_colors,
             alpha=0.45, hatch="//", edgecolor="white")

    # Random baseline as a gray band (mean +- std).
    random_values = random_summary[f"{tolerance:.0f}s"]
    random_mean = random_values["average_precision_mean"]
    random_spread = random_values["average_precision_std"]
    axis.axhspan(random_mean - random_spread, random_mean + random_spread, color="gray", alpha=0.2)
    axis.axhline(random_mean, color="gray", linestyle="--", linewidth=1)

    # Thin separator between the feature sets.
    boundary_between_sets = len(experiment.FEATURE_SETS[available_feature_sets[0]]["window_lengths"]) - 0.5
    if len(available_feature_sets) > 1:
        axis.axvline(boundary_between_sets, color="black", linewidth=0.8)

    axis.set_ylabel(f"AP (+-{tolerance:.0f} s)")
    axis.grid(axis="y", alpha=0.25)
    axis.set_ylim(0, max(0.3, 1.25 * max(max(surprise_values), max(cosine_values), random_mean + random_spread)))

ap_axes[-1].set_xticks(group_positions)
ap_axes[-1].set_xticklabels(group_labels, fontsize=8)
ap_axes[0].legend(handles=[
    Patch(facecolor="tab:blue", label="surprise (W=64)"),
    Patch(facecolor="tab:blue", alpha=0.45, hatch="//", edgecolor="white", label="cosine change"),
    Line2D([], [], color="gray", linestyle="--", label="random (mean +- std)"),
], fontsize=8, loc="upper right")
ap_figure.suptitle(
    f"{experiment.VIDEO_ID}: average precision for {len(action_boundary_times)} action boundaries "
    "(one video; differences are not yet reliable)",
    fontsize=11,
)
ap_figure.tight_layout()
ap_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}_average_precision.png"
ap_figure.savefig(ap_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(ap_figure)
print(f"Saved average-precision bars: {ap_path}")
print("PASS: precision-recall evaluation finished.")
