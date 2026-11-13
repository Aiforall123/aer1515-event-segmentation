"""
Check our teammate's observation: "the surprise peaks aren't picking up the
coarse boundaries".

For every curve (V-JEPA 2 and DINOv2, every window length M, surprise and
cosine change) we ask about each coarse boundary:

1. Is there a strong peak there? ("picked up")
   The highest value within +-2 s of the boundary, as a z-score (standard
   deviations above the curve's own average). "Picked up" means z > 2.0,
   the same strong-peak rule used in the review videos.

2. How does that compare with the curve's other peaks?
   Rank among all peaks of the curve (1 = the highest peak of the whole video).

3. Does it stand out from the rest of the video?
   We take thousands of random moments, measure the highest value within
   +-2 s of each, and report the share of random moments that are at least as
   high. Around 50% = completely ordinary; below 5% = stands out.

4. Is it stronger than a typical ACTION boundary?
   If coarse boundaries are "bigger" events, they should be higher than the
   average height at the action boundaries (12 of them in rgb-01-1).

No GPU is needed. Run:
    python -I scripts/verify_coarse_boundary.py
    python -I scripts/verify_coarse_boundary.py --video-id rgb-03-2
"""

from pathlib import Path
import json
import sys

import numpy as np

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

HISTORY_LENGTH = 64
SEARCH_HALF_WIDTH_SECONDS = 2.0      # look +-2 s around each boundary
STRONG_PEAK_Z = 2.0                  # "picked up" = higher than this (same rule as the videos)
MINIMUM_SECONDS_BETWEEN_PEAKS = 1.0
NUMBER_OF_RANDOM_MOMENTS = 5000
RANDOM_SEED = 0
SCORE_NAMES = ["surprise", "cosine change"]

experiment.accept_video_id_option_only("Is there a peak at the coarse boundaries?")
OUTPUT_PATH = experiment.METRICS_DIRECTORY / f"{experiment.VIDEO_ID}_coarse_boundary_check_W{HISTORY_LENGTH}.json"


def highest_z_near(z_scores, timestamps, center_time, half_width_seconds):
    """Highest z-score within +-half_width_seconds of center_time (NaN values ignored)."""
    near_center = np.abs(timestamps - center_time) <= half_width_seconds     # (1543,) True/False
    return float(np.nanmax(z_scores[near_center]))


# ---------------------------------------------------------------------------
# 1. Labels
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations()
random_generator = np.random.default_rng(RANDOM_SEED)
minimum_distance_in_embeddings = int(round(
    MINIMUM_SECONDS_BETWEEN_PEAKS * experiment.SAMPLED_FRAMES_PER_SECOND / experiment.STEP_IN_SAMPLED_FRAMES
))                                                                           # 4

rows = []                      # one row per (curve, coarse boundary)
number_of_curves = 0
coarse_boundary_times = []
random_moments = None

# ---------------------------------------------------------------------------
# 2. Every feature set, window length and score
# ---------------------------------------------------------------------------

for feature_set_name, feature_set in experiment.FEATURE_SETS.items():
    window_lengths = feature_set["window_lengths"]
    if not all(experiment.embedding_path(feature_set_name, length).exists() for length in window_lengths):
        print(f"Skipping {feature_set_name}: some embedding files are missing.")
        continue

    for window_length in window_lengths:
        embeddings, timestamps = experiment.load_embeddings(
            experiment.embedding_path(feature_set_name, window_length)
        )                                                                    # (1543, D), (1543,)

        evaluation_start, evaluation_end = experiment.evaluation_interval(
            annotations, first_scored_time=timestamps[HISTORY_LENGTH]
        )
        inside_interval = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)   # (1543,)
        coarse_boundary_times = [time for time in annotations["coarse_boundary_times"]
                                 if evaluation_start < time < evaluation_end]
        action_boundary_times = [time for time in annotations["action_boundary_times"]
                                 if evaluation_start < time < evaluation_end]

        # The same random moments for every curve, drawn once. Shape (5000,).
        if random_moments is None:
            random_moments = random_generator.uniform(
                evaluation_start + SEARCH_HALF_WIDTH_SECONDS,
                evaluation_end - SEARCH_HALF_WIDTH_SECONDS,
                size=NUMBER_OF_RANDOM_MOMENTS,
            )

        scores_by_name = {
            "surprise": experiment.compute_surprise_scores(embeddings, HISTORY_LENGTH)[0],
            "cosine change": experiment.compute_consecutive_cosine_distance(embeddings),
        }

        for score_name in SCORE_NAMES:
            z_scores = experiment.z_score_curve(scores_by_name[score_name], inside_interval)   # (1543,)
            number_of_curves += 1

            # All peaks of this curve inside the interval, highest first.
            peak_times, peak_heights = experiment.ranked_candidate_peaks(
                z_scores, timestamps, inside_interval, minimum_distance_in_embeddings
            )

            # Highest value near random moments: what "ordinary" looks like. Shape (5000,).
            random_heights = np.array([
                highest_z_near(z_scores, timestamps, moment, SEARCH_HALF_WIDTH_SECONDS)
                for moment in random_moments
            ])

            # Average height at the action boundaries, for comparison.
            action_heights = [highest_z_near(z_scores, timestamps, time, SEARCH_HALF_WIDTH_SECONDS)
                              for time in action_boundary_times]

            for coarse_time in coarse_boundary_times:
                coarse_height = highest_z_near(z_scores, timestamps, coarse_time, SEARCH_HALF_WIDTH_SECONDS)
                rank_among_peaks = int(np.sum(peak_heights > coarse_height)) + 1
                share_of_random_at_least_as_high = float(np.mean(random_heights >= coarse_height))

                rows.append({
                    "feature_set": feature_set_name,
                    "window_length": window_length,
                    "score": score_name,
                    "coarse_boundary_seconds": coarse_time,
                    "coarse_highest_z_within_2s": coarse_height,
                    "rank_among_peaks": rank_among_peaks,
                    "number_of_peaks": len(peak_heights),
                    "share_of_random_moments_at_least_as_high": share_of_random_at_least_as_high,
                    "action_boundaries_mean_highest_z_within_2s": float(np.mean(action_heights)),
                })
        print(f"{feature_set_name} M={window_length:2d} done")


def rank_text(row):
    """'5 of 231', or 'below all 15' when every peak of the curve is higher."""
    if row["rank_among_peaks"] > row["number_of_peaks"]:
        return f"below all {row['number_of_peaks']}"
    return f"{row['rank_among_peaks']} of {row['number_of_peaks']}"


def save_results():
    """Write all rows (possibly none) to the JSON file read by make_final_results.py."""
    experiment.METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({
        "video_id": experiment.VIDEO_ID,
        "history_length": HISTORY_LENGTH,
        "search_half_width_seconds": SEARCH_HALF_WIDTH_SECONDS,
        "random_moments": NUMBER_OF_RANDOM_MOMENTS,
        "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUTPUT_PATH}")


if number_of_curves == 0:
    raise SystemExit("STOP: no complete set of embedding files found.")

if len(coarse_boundary_times) == 0:
    # Nothing to check: the coarse activity never changes inside the evaluation interval.
    print(f"\n{experiment.VIDEO_ID} has no coarse boundary inside the evaluation interval.")
    save_results()
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# 3. Print the table and a one-line verdict
# ---------------------------------------------------------------------------

boundary_times_text = ", ".join(f"{time:.2f} s" for time in coarse_boundary_times)
print(f"\nCoarse boundaries: {boundary_times_text} | "
      f"height = highest z-score within +-{SEARCH_HALF_WIDTH_SECONDS:.0f} s\n")
print(f"{'features':8s} {'M':>3s}  {'score':14s} {'boundary':>9s} | {'height':>6s} {'picked up':>9s} "
      f"{'rank among peaks':>17s} {'random as high':>15s} | {'action bnd. height':>18s}")
for row in rows:
    picked_up_text = "yes" if row["coarse_highest_z_within_2s"] > STRONG_PEAK_Z else "no"
    print(f"{row['feature_set']:8s} {row['window_length']:3d}  {row['score']:14s} "
          f"{row['coarse_boundary_seconds']:8.1f}s | "
          f"{row['coarse_highest_z_within_2s']:+6.2f} {picked_up_text:>9s} "
          f"{rank_text(row):>17s} "
          f"{100 * row['share_of_random_moments_at_least_as_high']:>14.0f}% | "
          f"{row['action_boundaries_mean_highest_z_within_2s']:+18.2f}")

# One summary per coarse boundary: how many of the curves respond there?
any_picked_up = False
any_standing_out = False
for coarse_time in coarse_boundary_times:
    rows_here = [row for row in rows if row["coarse_boundary_seconds"] == coarse_time]
    picked_up = [row for row in rows_here if row["coarse_highest_z_within_2s"] > STRONG_PEAK_Z]
    standing_out = [row for row in rows_here if row["share_of_random_moments_at_least_as_high"] < 0.05]
    stronger_than_actions = [row for row in rows_here if row["coarse_highest_z_within_2s"]
                             > row["action_boundaries_mean_highest_z_within_2s"]]
    surprise_picked_up = [row for row in picked_up if row["score"] == "surprise"]
    any_picked_up = any_picked_up or len(picked_up) > 0
    any_standing_out = any_standing_out or len(standing_out) > 0 or len(stronger_than_actions) > len(rows_here) // 2

    print(f"\nCoarse boundary at {coarse_time:.2f} s, over {len(rows_here)} curves:")
    print(f"  strong peak (z > {STRONG_PEAK_Z:.1f}) at the coarse boundary:      {len(picked_up):2d}"
          f"   (surprise curves: {len(surprise_picked_up)})")
    print(f"  stands out (fewer than 5% of random moments as high): {len(standing_out):2d}")
    print(f"  higher than the average action boundary:            {len(stronger_than_actions):2d}")

print()
if not any_picked_up:
    print("VERDICT: confirmed - no curve has a strong peak at a coarse boundary.")
elif not any_standing_out:
    print("VERDICT: some curves have a peak there, but it is no bigger than at ordinary action "
          "boundaries, so the coarse level is not singled out.")
else:
    print("VERDICT: some curves do respond at a coarse boundary - check those rows.")
print(f"Note: this video has only {len(coarse_boundary_times)} coarse "
      f"{'boundary' if len(coarse_boundary_times) == 1 else 'boundaries'}, "
      "so this checks examples, not a statistic.")

save_results()
