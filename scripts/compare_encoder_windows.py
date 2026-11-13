"""
Compare surprise curves computed with different window lengths M,
for one feature extractor (V-JEPA 2 or DINOv2).

What this script answers
------------------------
Our teammate observed that SHORTER windows seem to detect the fine-grained
(action-level) boundaries better. This script tests that in a controlled way:

    * the window M changes (for example 4, 8, 16, 32, 64 sampled frames)
    * everything else stays fixed:
        - same 1543 timestamps (one every 0.25 seconds)
        - same surprise history W = 64 embeddings (about 16 seconds)
        - same peak-detection rule
        - same evaluation interval and tolerance

What M means depends on the feature extractor:
    vjepa2: the video encoder SEES M frames and returns one embedding
    dinov2: each frame gets its own image embedding; we AVERAGE the last M

What it produces
----------------
1. One surprise curve per window length.
2. Peaks on each curve (candidate event boundaries).
3. Precision / recall / F1 against the ACTION boundaries (+-1 s and +-2 s),
   next to a RANDOM baseline with the same number of peaks, and the distance
   from the nearest peak to the single COARSE boundary.
4. Files used by plot_encoder_window_figures.py and render_encoder_window_video.py.

No GPU is needed: we only read saved embeddings.

Run:
    python -I scripts/compare_encoder_windows.py                    # V-JEPA 2
    python -I scripts/compare_encoder_windows.py --features dinov2  # DINOv2
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.signal import find_peaks

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Surprise history: number of PREVIOUS embeddings (64 x 0.25 s = 16 s).
HISTORY_LENGTH = 64

# Peak-detection rule (the same for every curve):
#   a peak must be higher than   mean + 0.5 x standard deviation   of that curve,
#   and two peaks must be at least 1 second apart.
# Using each curve's own mean and standard deviation keeps the rule fair even
# though different curves have different overall heights.
PEAK_THRESHOLD_IN_STANDARD_DEVIATIONS = 0.5
MINIMUM_SECONDS_BETWEEN_PEAKS = 1.0

# A predicted peak counts as correct if it is within this many seconds of an
# annotated boundary (each boundary can be matched by at most one peak).
MATCHING_TOLERANCES_IN_SECONDS = [1.0, 2.0]

# Random baseline: how many random trials to average.
NUMBER_OF_RANDOM_TRIALS = 1000
RANDOM_SEED = 0

argument_parser = argparse.ArgumentParser(description="Compare window lengths for one feature extractor.")
argument_parser.add_argument("--features", choices=sorted(experiment.FEATURE_SETS), default="vjepa2",
                             help="which saved embeddings to use (default: vjepa2)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()

FEATURE_SET_NAME = arguments.features
FEATURE_SET = experiment.FEATURE_SETS[FEATURE_SET_NAME]
WINDOW_LENGTHS = FEATURE_SET["window_lengths"]

RESULT_NAME = experiment.comparison_result_name(FEATURE_SET_NAME, HISTORY_LENGTH)
OUTPUT_SCORES_PATH = experiment.METRICS_DIRECTORY / f"{RESULT_NAME}.npz"
OUTPUT_SUMMARY_PATH = experiment.METRICS_DIRECTORY / f"{RESULT_NAME}.json"

# For V-JEPA 2 with M=64 we can check against the very first surprise curve we made.
PREVIOUS_M64_SCORES_PATH = (
    experiment.METRICS_DIRECTORY / f"{experiment.VIDEO_ID}_M64_step4_surprise_W64.npz"
)


def random_baseline_f1(number_of_peaks, boundary_times, interval_start, interval_end,
                       tolerance_seconds, number_of_trials, random_generator):
    """
    Place the same number of peaks uniformly at random inside the evaluation
    interval, many times, and report the average and spread of F1.
    A method is only interesting if it beats this.
    """
    f1_scores = []
    for trial_index in range(number_of_trials):
        random_peak_times = random_generator.uniform(interval_start, interval_end, size=number_of_peaks)
        result = experiment.match_peaks_to_boundaries(
            list(random_peak_times), boundary_times, tolerance_seconds
        )
        f1_scores.append(result["f1"])
    f1_scores = np.array(f1_scores)                          # shape (number_of_trials,)
    return float(f1_scores.mean()), float(f1_scores.std())


# ---------------------------------------------------------------------------
# 1. Load the embeddings for every window length; they must share timestamps
# ---------------------------------------------------------------------------

print(f"Feature extractor: {FEATURE_SET['display_name']}")
print(f"M = number of {FEATURE_SET['window_meaning']}\n")

embeddings_by_window = {}
shared_timestamps = None

for window_length in WINDOW_LENGTHS:
    embeddings, timestamps = experiment.load_embeddings(
        experiment.embedding_path(FEATURE_SET_NAME, window_length)
    )
    if shared_timestamps is None:
        shared_timestamps = timestamps
    elif not np.array_equal(timestamps, shared_timestamps):
        raise SystemExit(f"STOP: M={window_length} timestamps differ from the other windows.")

    embeddings_by_window[window_length] = embeddings
    print(f"Loaded M={window_length:2d}: embeddings {embeddings.shape} "
          f"({window_length / experiment.SAMPLED_FRAMES_PER_SECOND:.2f} s of video)")

number_of_timestamps = shared_timestamps.shape[0]
print(f"PASS: all files share the same {number_of_timestamps} timestamps "
      f"({shared_timestamps[0]:.3f}-{shared_timestamps[-1]:.3f} s).")


# ---------------------------------------------------------------------------
# 2. Labels, boundaries and the evaluation interval
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()
evaluation_start, evaluation_end = experiment.evaluation_interval(
    annotations, first_scored_time=shared_timestamps[HISTORY_LENGTH]
)

# Keep only boundaries that lie inside the evaluation interval.
action_boundary_times = [time for time in annotations["action_boundary_times"]
                         if evaluation_start < time < evaluation_end]
coarse_boundary_times = [time for time in annotations["coarse_boundary_times"]
                         if evaluation_start < time < evaluation_end]

print(f"\nEvaluation interval: {evaluation_start:.2f}-{evaluation_end:.2f} s")
print(f"Internal action boundaries: {len(action_boundary_times)}")
print(f"Internal coarse boundaries: {len(coarse_boundary_times)} "
      f"at {[round(time, 2) for time in coarse_boundary_times]} s")

# True where a timestamp is inside the evaluation interval. Shape (1543,).
inside_evaluation_interval = (shared_timestamps >= evaluation_start) & (shared_timestamps <= evaluation_end)


# ---------------------------------------------------------------------------
# 3. For each window length: surprise curve -> peaks -> evaluation
# ---------------------------------------------------------------------------

minimum_peak_distance_in_embeddings = int(round(
    MINIMUM_SECONDS_BETWEEN_PEAKS * experiment.SAMPLED_FRAMES_PER_SECOND
    / experiment.STEP_IN_SAMPLED_FRAMES
))                                                                 # 1 s / 0.25 s = 4

random_generator = np.random.default_rng(RANDOM_SEED)
number_of_windows = len(WINDOW_LENGTHS)

surprise_matrix = np.full((number_of_windows, number_of_timestamps), np.nan)            # (windows, 1543)
is_peak_matrix = np.zeros((number_of_windows, number_of_timestamps), dtype=bool)        # (windows, 1543)
threshold_per_window = np.zeros(number_of_windows)                                       # (windows,)
summary_per_window = []

print(f"\nComputing surprise with the SAME history for every window (W={HISTORY_LENGTH} embeddings, "
      f"about {HISTORY_LENGTH * experiment.STEP_IN_SAMPLED_FRAMES / experiment.SAMPLED_FRAMES_PER_SECOND:.0f} s)...")

for window_position, window_length in enumerate(WINDOW_LENGTHS):
    surprise_scores, safeguard_fraction = experiment.compute_surprise_scores(
        embeddings_by_window[window_length], HISTORY_LENGTH
    )                                                              # both (1543,)
    surprise_matrix[window_position] = surprise_scores

    # --- Consistency check: V-JEPA 2, M=64 must reproduce our earlier curve. ---
    if FEATURE_SET_NAME == "vjepa2" and window_length == 64 and PREVIOUS_M64_SCORES_PATH.exists():
        previous_scores = None
        with np.load(PREVIOUS_M64_SCORES_PATH, allow_pickle=False) as previous_file:
            for possible_name in ["surprise", "surprise_scores", "scores"]:
                if possible_name in previous_file:
                    previous_scores = previous_file[possible_name].astype(np.float64)
                    break
        if previous_scores is not None and previous_scores.shape == surprise_scores.shape:
            both_finite = np.isfinite(previous_scores) & np.isfinite(surprise_scores)
            largest_difference = np.max(np.abs(previous_scores[both_finite] - surprise_scores[both_finite]))
            if largest_difference > 1e-6:
                raise SystemExit(f"STOP: M=64 differs from the earlier curve by {largest_difference}.")
            print("PASS: M=64 reproduces the earlier W=64 surprise curve.")

    # --- Peak threshold from THIS curve's own statistics inside the interval. ---
    scores_inside_interval = surprise_scores[inside_evaluation_interval]
    curve_mean = float(np.mean(scores_inside_interval))
    curve_standard_deviation = float(np.std(scores_inside_interval))
    peak_threshold = curve_mean + PEAK_THRESHOLD_IN_STANDARD_DEVIATIONS * curve_standard_deviation
    threshold_per_window[window_position] = peak_threshold

    # find_peaks cannot handle NaN, so the warm-up NaNs become -infinity (never peaks).
    scores_for_peak_search = np.where(np.isfinite(surprise_scores), surprise_scores, -np.inf)
    peak_indices, _ = find_peaks(scores_for_peak_search, height=peak_threshold,
                                 distance=minimum_peak_distance_in_embeddings)
    is_peak_matrix[window_position, peak_indices] = True

    peak_times_inside = [float(shared_timestamps[index]) for index in peak_indices
                         if inside_evaluation_interval[index]]

    # --- Action boundaries: real peaks and the random baseline. ---
    action_results = {}
    for tolerance in MATCHING_TOLERANCES_IN_SECONDS:
        real_result = experiment.match_peaks_to_boundaries(peak_times_inside, action_boundary_times, tolerance)
        random_mean, random_spread = random_baseline_f1(
            len(peak_times_inside), action_boundary_times, evaluation_start, evaluation_end,
            tolerance, NUMBER_OF_RANDOM_TRIALS, random_generator,
        )
        real_result["random_f1_mean"] = random_mean
        real_result["random_f1_std"] = random_spread
        action_results[f"{tolerance:.0f}s"] = real_result

    # --- Coarse boundary: nearest peak, and how high the curve is nearby. ---
    coarse_results = []
    for coarse_time in coarse_boundary_times:
        if len(peak_times_inside) > 0:
            peak_offsets = [peak_time - coarse_time for peak_time in peak_times_inside]
            nearest_offset = min(peak_offsets, key=abs)     # positive = peak AFTER the boundary
        else:
            nearest_offset = None

        # Highest score within +-2 s, as a z-score of this curve (comparable across windows).
        near_boundary = np.abs(shared_timestamps - coarse_time) <= 2.0      # (1543,)
        highest_score = float(np.nanmax(surprise_scores[near_boundary]))
        coarse_results.append({
            "boundary_seconds": coarse_time,
            "nearest_peak_offset_seconds": nearest_offset,
            "highest_z_score_within_2s": (highest_score - curve_mean) / curve_standard_deviation,
        })

    summary_per_window.append({
        "encoder_window_frames": window_length,
        "encoder_window_seconds": window_length / experiment.SAMPLED_FRAMES_PER_SECOND,
        "curve_mean": curve_mean,
        "curve_standard_deviation": curve_standard_deviation,
        "peak_threshold": peak_threshold,
        "number_of_peaks_in_interval": len(peak_times_inside),
        "peak_times_in_interval": peak_times_inside,
        "maximum_safeguard_fraction": float(np.nanmax(safeguard_fraction[inside_evaluation_interval])),
        "action_boundaries": action_results,
        "coarse_boundaries": coarse_results,
    })


# ---------------------------------------------------------------------------
# 4. Print a readable table
# ---------------------------------------------------------------------------

print("\nAction boundaries (one-to-one matching). 'random' = same number of random peaks.")
print("  M  video   peaks |  F1@1s  (P / R)        random@1s   |  F1@2s  (P / R)        random@2s")
for window_summary in summary_per_window:
    one_second = window_summary["action_boundaries"]["1s"]
    two_seconds = window_summary["action_boundaries"]["2s"]
    print(
        f" {window_summary['encoder_window_frames']:2d}  {window_summary['encoder_window_seconds']:4.2f}s"
        f"  {window_summary['number_of_peaks_in_interval']:4d}  |"
        f"  {one_second['f1']:.2f}  ({one_second['precision']:.2f} / {one_second['recall']:.2f})"
        f"   {one_second['random_f1_mean']:.2f}+-{one_second['random_f1_std']:.2f}  |"
        f"  {two_seconds['f1']:.2f}  ({two_seconds['precision']:.2f} / {two_seconds['recall']:.2f})"
        f"   {two_seconds['random_f1_mean']:.2f}+-{two_seconds['random_f1_std']:.2f}"
    )

print(f"\nCoarse boundaries ({len(coarse_boundary_times)} in this video, so this is NOT a statistical result):")
if len(coarse_boundary_times) == 0:
    print("  none")
for window_summary in summary_per_window:
    for coarse_result in window_summary["coarse_boundaries"]:
        offset = coarse_result["nearest_peak_offset_seconds"]
        offset_text = "no peak" if offset is None else f"{offset:+.2f} s"
        print(f"  M={window_summary['encoder_window_frames']:2d}: boundary at "
              f"{coarse_result['boundary_seconds']:.2f} s | nearest peak {offset_text} | "
              f"highest z-score within +-2 s = {coarse_result['highest_z_score_within_2s']:+.2f}")

largest_safeguard = max(item["maximum_safeguard_fraction"] for item in summary_per_window)
print(f"\nMaximum safeguard usage across all windows: {100 * largest_safeguard:.2f}%")


# ---------------------------------------------------------------------------
# 5. Save everything the figure and video scripts need
# ---------------------------------------------------------------------------

experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_SCORES_PATH,
    timestamps=shared_timestamps,                       # (1543,)
    encoder_window_lengths=np.array(WINDOW_LENGTHS),    # (windows,)
    surprise_scores=surprise_matrix,                    # (windows, 1543)
    is_peak=is_peak_matrix,                             # (windows, 1543)
    peak_thresholds=threshold_per_window,               # (windows,)
)

summary = {
    "video_id": experiment.VIDEO_ID,
    "feature_set": FEATURE_SET_NAME,
    "feature_set_display_name": FEATURE_SET["display_name"],
    "window_meaning": FEATURE_SET["window_meaning"],
    "settings": {
        "window_lengths_sampled_frames": WINDOW_LENGTHS,
        "sampled_frames_per_second": experiment.SAMPLED_FRAMES_PER_SECOND,
        "step_sampled_frames": experiment.STEP_IN_SAMPLED_FRAMES,
        "history_length_embeddings": HISTORY_LENGTH,
        "minimum_standard_deviation": experiment.MINIMUM_STANDARD_DEVIATION,
        "peak_rule": (f"scipy find_peaks, height = curve mean + {PEAK_THRESHOLD_IN_STANDARD_DEVIATIONS} x std "
                      f"(inside evaluation interval), distance >= {MINIMUM_SECONDS_BETWEEN_PEAKS} s"),
        "matching": "one-to-one, closest pairs first",
        "tolerances_seconds": MATCHING_TOLERANCES_IN_SECONDS,
        "random_trials": NUMBER_OF_RANDOM_TRIALS,
        "annotation_rows_per_second": experiment.ANNOTATION_ROWS_PER_SECOND,
        "video_to_label_alignment": "provisional (row i assumed to be decoded frame i)",
    },
    "evaluation_interval_seconds": [evaluation_start, evaluation_end],
    "action_boundary_times_seconds": action_boundary_times,
    "coarse_boundary_times_seconds": coarse_boundary_times,
    "action_segments": annotations["action_segments"],
    "coarse_segments": annotations["coarse_segments"],
    "results_per_encoder_window": summary_per_window,
}
OUTPUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

print(f"\nSaved scores and peaks: {OUTPUT_SCORES_PATH}")
print(f"Saved settings, segments and metrics: {OUTPUT_SUMMARY_PATH}")
print("PASS: window lengths compared with the same history, peaks and evaluation.")
print(f"Next: python -I scripts/plot_encoder_window_figures.py --features {FEATURE_SET_NAME}"
      f"{experiment.VIDEO_ID_OPTION}")
