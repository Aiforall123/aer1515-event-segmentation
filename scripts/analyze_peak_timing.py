"""
Do our peaks come systematically EARLY or LATE compared with the annotated
action boundaries?

Why this matters
----------------
The precision-recall evaluation counts a peak as correct only if it is within
+-1 s of a boundary. If the detector "sees" every change but always 1.5 s too
late, it would still score badly. Average precision was about twice as high at
+-2 s as at +-1 s, which hints at a timing offset. This script measures it in
two threshold-free ways.

1. Boundary-aligned average ("what does the curve do around a boundary?")
   For each of the 12 action boundaries, cut out the z-scored curve from
   10 s before to 10 s after the boundary, then average the 12 pieces.
   If the average rises at +1.5 s, the score typically reacts 1.5 s after
   the annotated boundary. For comparison, the same average is computed at
   12 RANDOM times, many times over: values inside that 95% range could be
   chance. (Each curve gets its own random range, because smooth and noisy
   curves differ in how much they vary by chance.)

2. Delay sweep ("would AP improve if peaks were moved?")
   Assume the peaks are late by a delay d. Subtract d from every peak time
   and recompute AP at +-1 s, for d from -3 s to +3 s.
       best delay > 0   peaks come AFTER the annotated boundary
       best delay < 0   peaks come BEFORE it
   Picking the best of 25 delays makes AP look better even for random
   peaks, so the same search is done on random peaks for a fair comparison.

Run (after the embeddings exist; no GPU needed):
    python -I scripts/analyze_peak_timing.py
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")          # draw figures into files, no window needed
import matplotlib.pyplot as plt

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
TOLERANCE_SECONDS = 1.0
MINIMUM_SECONDS_BETWEEN_PEAKS = 1.0

# Boundary-aligned average: from 10 s before to 10 s after, every 0.25 s.
ALIGNED_HALF_WIDTH_SECONDS = 10.0
ALIGNED_STEP_SECONDS = 0.25

# Delay sweep: -3 s to +3 s, every 0.25 s (25 delays).
DELAYS_IN_SECONDS = np.arange(-3.0, 3.0 + 1e-9, 0.25)

NUMBER_OF_RANDOM_DRAWS = 1000      # for the gray band of the aligned average
NUMBER_OF_RANDOM_PEAK_SETS = 200   # for the random delay sweep
RANDOM_SEED = 0
FIGURE_DOTS_PER_INCH = 150

SCORE_NAMES = ["surprise", "cosine change"]

argument_parser = argparse.ArgumentParser(description="Timing of peaks relative to annotated boundaries.")
argument_parser.add_argument("--features", nargs="+", default=list(experiment.FEATURE_SETS),
                             help="feature sets to analyze (default: all that exist)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()

OUTPUT_NAME = f"{experiment.VIDEO_ID}_peak_timing_W{HISTORY_LENGTH}"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def aligned_average(z_scores, timestamps, center_times, relative_times):
    """
    Average of the z-scored curve around several center times.

    Inputs:
        z_scores, timestamps: shape (number_of_timestamps,)
        center_times:   list of B times (seconds), e.g. the annotated boundaries
        relative_times: shape (L,), e.g. -10.0, -9.75, ..., +10.0
    Returns:
        shape (L,): the average over the B centers at each relative time
    """
    finite = np.isfinite(z_scores)
    finite_times = timestamps[finite]                     # (number of finite values,)
    finite_z_scores = z_scores[finite]

    pieces = np.zeros((len(center_times), len(relative_times)))     # (B, L)
    for center_index, center_time in enumerate(center_times):
        # np.interp reads the curve at times that fall between timestamps.
        pieces[center_index] = np.interp(center_time + relative_times, finite_times, finite_z_scores)
    return pieces.mean(axis=0)                                      # (L,)


def best_delay_and_average_precision(ranked_peak_times, boundary_times):
    """
    Try every delay d in DELAYS_IN_SECONDS: subtract d from the peak times,
    recompute AP. Returns (AP for every delay (25,), best delay, AP at best delay).
    """
    average_precisions = np.zeros(len(DELAYS_IN_SECONDS))           # (25,)
    for delay_index, delay in enumerate(DELAYS_IN_SECONDS):
        precisions, recalls = experiment.precision_recall_curve(
            ranked_peak_times - delay, boundary_times, TOLERANCE_SECONDS
        )
        average_precisions[delay_index] = experiment.average_precision(precisions, recalls)

    # If several delays give the same best AP, report the one closest to zero.
    best_value = average_precisions.max()
    tied_best = np.flatnonzero(average_precisions >= best_value - 1e-9)        # indices
    best_index = int(tied_best[np.argmin(np.abs(DELAYS_IN_SECONDS[tied_best]))])
    return average_precisions, float(DELAYS_IN_SECONDS[best_index]), float(average_precisions[best_index])


# ---------------------------------------------------------------------------
# 1. Labels and available feature sets
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()

available_feature_sets = []
for feature_set_name in arguments.features:
    window_lengths = experiment.FEATURE_SETS[feature_set_name]["window_lengths"]
    if all(experiment.embedding_path(feature_set_name, length).exists() for length in window_lengths):
        available_feature_sets.append(feature_set_name)
    else:
        print(f"Skipping {feature_set_name}: some embedding files are missing.")
if not available_feature_sets:
    raise SystemExit("STOP: no complete set of embedding files found.")

minimum_distance_in_embeddings = int(round(
    MINIMUM_SECONDS_BETWEEN_PEAKS * experiment.SAMPLED_FRAMES_PER_SECOND / experiment.STEP_IN_SAMPLED_FRAMES
))                                                                   # 4
relative_times = np.arange(-ALIGNED_HALF_WIDTH_SECONDS,
                           ALIGNED_HALF_WIDTH_SECONDS + 1e-9, ALIGNED_STEP_SECONDS)   # (81,)


# ---------------------------------------------------------------------------
# 2. Aligned averages and delay sweeps for every curve
# ---------------------------------------------------------------------------

results = []            # one dictionary per (feature set, window, score)
candidate_counts = []
action_boundary_times = None
evaluation_start = None
evaluation_end = None
timestamps = None
random_center_sets = None      # the same random times are reused for every curve
random_generator = np.random.default_rng(RANDOM_SEED)

for feature_set_name in available_feature_sets:
    for window_length in experiment.FEATURE_SETS[feature_set_name]["window_lengths"]:
        embeddings, timestamps = experiment.load_embeddings(
            experiment.embedding_path(feature_set_name, window_length)
        )                                                            # (1543, D), (1543,)

        evaluation_start, evaluation_end = experiment.evaluation_interval(
            annotations, first_scored_time=timestamps[HISTORY_LENGTH]
        )
        action_boundary_times = [time for time in annotations["action_boundary_times"]
                                 if evaluation_start < time < evaluation_end]
        inside_interval = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)  # (1543,)

        # Random "fake boundaries", drawn once: NUMBER_OF_RANDOM_DRAWS sets of B times
        # (B = number of action boundaries, 12 in rgb-01-1), kept 10 s away from the
        # interval edges. Shape (1000, B).
        if random_center_sets is None:
            random_center_sets = random_generator.uniform(
                evaluation_start + ALIGNED_HALF_WIDTH_SECONDS,
                evaluation_end - ALIGNED_HALF_WIDTH_SECONDS,
                size=(NUMBER_OF_RANDOM_DRAWS, len(action_boundary_times)),
            )

        scores_by_name = {
            "surprise": experiment.compute_surprise_scores(embeddings, HISTORY_LENGTH)[0],
            "cosine change": experiment.compute_consecutive_cosine_distance(embeddings),
        }

        for score_name in SCORE_NAMES:
            z_scores = experiment.z_score_curve(scores_by_name[score_name], inside_interval)   # (1543,)

            # --- 1. Boundary-aligned average. ---
            average_around_boundaries = aligned_average(
                z_scores, timestamps, action_boundary_times, relative_times
            )                                                        # (81,)
            # Where is the average highest within +-5 s of the boundary?
            near_boundary = np.abs(relative_times) <= 5.0
            highest_index = int(np.argmax(np.where(near_boundary, average_around_boundaries, -np.inf)))

            # The same average at random times, for THIS curve. Shape (1000, 81).
            random_averages = np.zeros((NUMBER_OF_RANDOM_DRAWS, len(relative_times)))
            for draw_index in range(NUMBER_OF_RANDOM_DRAWS):
                random_averages[draw_index] = aligned_average(
                    z_scores, timestamps, list(random_center_sets[draw_index]), relative_times
                )
            random_band_low = np.percentile(random_averages, 2.5, axis=0)      # (81,)
            random_band_high = np.percentile(random_averages, 97.5, axis=0)    # (81,)
            # Fair test: we picked the HIGHEST point within +-5 s, so compare it with the
            # highest point within +-5 s of each random average. Shape (1000,).
            random_highest_values = random_averages[:, near_boundary].max(axis=1)
            above_chance = bool(
                average_around_boundaries[highest_index] > np.percentile(random_highest_values, 95)
            )

            # --- 2. Delay sweep. ---
            ranked_times, _ = experiment.ranked_candidate_peaks(
                scores_by_name[score_name], timestamps, inside_interval, minimum_distance_in_embeddings
            )
            candidate_counts.append(len(ranked_times))
            average_precision_per_delay, best_delay, best_average_precision = \
                best_delay_and_average_precision(ranked_times, action_boundary_times)
            no_delay_index = int(np.argmin(np.abs(DELAYS_IN_SECONDS)))

            results.append({
                "feature_set": feature_set_name,
                "window_length": window_length,
                "score": score_name,
                "aligned_average": average_around_boundaries,
                "aligned_peak_time_seconds": float(relative_times[highest_index]),
                "aligned_peak_z_score": float(average_around_boundaries[highest_index]),
                "aligned_peak_above_chance": above_chance,
                "random_band_low": random_band_low,
                "random_band_high": random_band_high,
                "average_precision_per_delay": average_precision_per_delay,
                "average_precision_no_delay": float(average_precision_per_delay[no_delay_index]),
                "best_delay_seconds": best_delay,
                "average_precision_best_delay": best_average_precision,
            })
        print(f"{feature_set_name} M={window_length:2d} done")


# ---------------------------------------------------------------------------
# 3. Random controls
# ---------------------------------------------------------------------------

number_of_boundaries = len(action_boundary_times)

# Delay sweep on random peaks, with the same number of peaks as a typical curve.
typical_number_of_peaks = int(np.median(candidate_counts))
random_no_delay = []
random_best_delay = []
for set_index in range(NUMBER_OF_RANDOM_PEAK_SETS):
    random_peak_times = random_generator.uniform(evaluation_start, evaluation_end,
                                                 size=typical_number_of_peaks)
    average_precision_per_delay, _, best_average_precision = \
        best_delay_and_average_precision(random_peak_times, action_boundary_times)
    random_no_delay.append(average_precision_per_delay[int(np.argmin(np.abs(DELAYS_IN_SECONDS)))])
    random_best_delay.append(best_average_precision)
random_no_delay = np.array(random_no_delay)              # (200,)
random_best_delay = np.array(random_best_delay)          # (200,)


# ---------------------------------------------------------------------------
# 4. Print a readable table
# ---------------------------------------------------------------------------

print(f"\n{number_of_boundaries} action boundaries | tolerance +-{TOLERANCE_SECONDS:.0f} s | "
      f"delay > 0 means peaks come AFTER the annotated boundary\n")
print(f"{'features':8s} {'M':>3s}  {'score':14s} | {'AP no delay':>11s} {'best delay':>10s} "
      f"{'AP at best':>10s} | {'aligned peak at':>15s} {'height (z)':>10s} {'beyond chance':>13s}")
for result in results:
    print(f"{result['feature_set']:8s} {result['window_length']:3d}  {result['score']:14s} | "
          f"{result['average_precision_no_delay']:11.3f} {result['best_delay_seconds']:+9.2f}s "
          f"{result['average_precision_best_delay']:10.3f} | "
          f"{result['aligned_peak_time_seconds']:+14.2f}s {result['aligned_peak_z_score']:10.2f} "
          f"{'yes' if result['aligned_peak_above_chance'] else 'no':>13s}")

print(f"\nRandom peaks ({typical_number_of_peaks} per set): AP no delay "
      f"{random_no_delay.mean():.3f} +- {random_no_delay.std():.3f} | "
      f"AP at best delay {random_best_delay.mean():.3f} +- {random_best_delay.std():.3f}")
print("'beyond chance' = the aligned peak is higher than 95% of the highest points (within +-5 s)\n"
      f"of the same curve averaged around {random_center_sets.shape[1]} random times.")

positive_delays = sum(1 for result in results if result["best_delay_seconds"] > 0)
negative_delays = sum(1 for result in results if result["best_delay_seconds"] < 0)
print(f"\nBest delay > 0 (peaks late): {positive_delays} curves | "
      f"best delay < 0 (peaks early): {negative_delays} curves | "
      f"zero: {len(results) - positive_delays - negative_delays} curves")


# ---------------------------------------------------------------------------
# 5. Save numbers
# ---------------------------------------------------------------------------

experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
json_path = experiment.METRICS_DIRECTORY / f"{OUTPUT_NAME}.json"
saved_rows = []
for result in results:
    saved_rows.append({
        "feature_set": result["feature_set"],
        "window_length": result["window_length"],
        "score": result["score"],
        "average_precision_no_delay": result["average_precision_no_delay"],
        "best_delay_seconds": result["best_delay_seconds"],
        "average_precision_best_delay": result["average_precision_best_delay"],
        "aligned_peak_time_seconds": result["aligned_peak_time_seconds"],
        "aligned_peak_z_score": result["aligned_peak_z_score"],
        "aligned_peak_above_chance": result["aligned_peak_above_chance"],
    })
json_path.write_text(json.dumps({
    "video_id": experiment.VIDEO_ID,
    "tolerance_seconds": TOLERANCE_SECONDS,
    "delays_seconds": DELAYS_IN_SECONDS.tolist(),
    "delay_meaning": "AP computed after subtracting the delay from every peak time; > 0 = peaks late",
    "number_of_action_boundaries": number_of_boundaries,
    "results": saved_rows,
    "random_peaks": {
        "peaks_per_set": typical_number_of_peaks,
        "average_precision_no_delay_mean": float(random_no_delay.mean()),
        "average_precision_no_delay_std": float(random_no_delay.std()),
        "average_precision_best_delay_mean": float(random_best_delay.mean()),
        "average_precision_best_delay_std": float(random_best_delay.std()),
    },
}, indent=2) + "\n", encoding="utf-8")
print(f"\nSaved numbers: {json_path}")


# ---------------------------------------------------------------------------
# 6. Figures: (a) boundary-aligned averages, (b) AP for every delay
# ---------------------------------------------------------------------------

experiment.FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)

for figure_kind in ["aligned_average", "delay_sweep"]:
    figure, axes = plt.subplots(len(available_feature_sets), len(SCORE_NAMES),
                                figsize=(11, 3.8 * len(available_feature_sets)),
                                sharex=True, sharey=True, squeeze=False)

    for row_index, feature_set_name in enumerate(available_feature_sets):
        for column_index, score_name in enumerate(SCORE_NAMES):
            axis = axes[row_index][column_index]

            panel_results = [result for result in results
                             if result["feature_set"] == feature_set_name and result["score"] == score_name]

            if figure_kind == "aligned_average":
                # Gray band: the random-time 95% range, averaged over the curves in this panel.
                band_low = np.mean([result["random_band_low"] for result in panel_results], axis=0)
                band_high = np.mean([result["random_band_high"] for result in panel_results], axis=0)
                axis.fill_between(relative_times, band_low, band_high,
                                  color="gray", alpha=0.25, label="random times (95%)")
            else:
                axis.axhspan(random_best_delay.mean() - random_best_delay.std(),
                             random_best_delay.mean() + random_best_delay.std(),
                             color="gray", alpha=0.25, label="random, best delay (mean +- std)")

            for result in panel_results:
                color = plotting.color_for_window(result["window_length"])
                if figure_kind == "aligned_average":
                    axis.plot(relative_times, result["aligned_average"], color=color, linewidth=1.4,
                              label=f"M={result['window_length']}")
                else:
                    axis.plot(DELAYS_IN_SECONDS, result["average_precision_per_delay"], color=color,
                              linewidth=1.4, marker="o", markersize=3, label=f"M={result['window_length']}")

            axis.axvline(0.0, color="black", linewidth=0.8)
            axis.set_title(f"{experiment.FEATURE_SETS[feature_set_name]['display_name']}\n{score_name}",
                           fontsize=10)
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7, loc="upper left")
            if figure_kind == "aligned_average":
                if column_index == 0:
                    axis.set_ylabel("average z-score")
                if row_index == len(available_feature_sets) - 1:
                    axis.set_xlabel("seconds relative to the annotated action boundary")
            else:
                if column_index == 0:
                    axis.set_ylabel(f"AP (+-{TOLERANCE_SECONDS:.0f} s)")
                if row_index == len(available_feature_sets) - 1:
                    axis.set_xlabel("assumed delay of the peaks (s); > 0 = peaks late")

    if figure_kind == "aligned_average":
        title = (f"{experiment.VIDEO_ID}: score averaged around the {number_of_boundaries} action boundaries "
                 f"(z-scores; gray = {number_of_boundaries} random times)")
    else:
        title = (f"{experiment.VIDEO_ID}: AP (+-{TOLERANCE_SECONDS:.0f} s) after shifting all peaks "
                 "by an assumed delay")
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    figure_path = experiment.FIGURE_DIRECTORY / f"{OUTPUT_NAME}_{figure_kind}.png"
    figure.savefig(figure_path, dpi=FIGURE_DOTS_PER_INCH)
    plt.close(figure)
    print(f"Saved figure: {figure_path}")

print("PASS: peak timing analysis finished.")
