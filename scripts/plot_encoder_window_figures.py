"""
Report figures for the window-length experiment (same style as the earlier
history-length figures made with ChatGPT). Works for V-JEPA 2 and DINOv2.

It makes three PNG files in outputs/figures/:

1. ..._overview.png
       Coarse bar, one row per action ("task"), and one surprise curve per
       window length M (history W = 64 for all) over the whole video.
       Raw surprise on a shared y-scale, peaks as dots, threshold as a dashed line.

2. ..._coarse_boundary_<time>s.png
       A 40-second close-up around each coarse boundary. The curves are shown
       as z-scores (each curve divided by its own standard deviation) so their
       heights can be compared directly.

3. ..._action_f1.png
       F1 score for action boundaries per window length, next to the random
       baseline with the same number of peaks (+-1 s and +-2 s tolerance).

No GPU is needed. Run first:
    python -I scripts/compare_encoder_windows.py --features vjepa2
Then:
    python -I scripts/plot_encoder_window_figures.py --features vjepa2
(Use --features dinov2 for the DINOv2 results.)
"""

from pathlib import Path
import argparse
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
import plotting_helpers as helpers


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PROJECT_DIRECTORY = SCRIPTS_DIRECTORY.parent
VIDEO_ID = experiment.VIDEO_ID       # rgb-01-1, unless --video-id is given
HISTORY_LENGTH = 64

# Half-width of the close-up window around each coarse boundary.
CLOSE_UP_HALF_WIDTH_SECONDS = 20.0

FIGURE_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "figures"
FIGURE_DOTS_PER_INCH = 150

argument_parser = argparse.ArgumentParser(description="Report figures for one feature extractor.")
argument_parser.add_argument("--features", default="vjepa2",
                             help="vjepa2 or dinov2 (default: vjepa2)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()
RESULT_NAME = f"{VIDEO_ID}_{arguments.features}_window_comparison_W{HISTORY_LENGTH}"


# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------

results = helpers.load_comparison_results(PROJECT_DIRECTORY, RESULT_NAME)
feature_name = results["feature_set_display_name"]
window_meaning = results["window_meaning"]

timestamps = results["timestamps"]                           # (1543,)
encoder_window_lengths = results["encoder_window_lengths"]   # (number of windows,), e.g. (5,)
surprise_scores = results["surprise_scores"]                 # (5, 1543)
is_peak = results["is_peak"]                                 # (5, 1543)
peak_thresholds = results["peak_thresholds"]                 # (5,)
z_scores = helpers.compute_z_scores(results)                 # (5, 1543)

action_segments = results["action_segments"]
coarse_segments = results["coarse_segments"]
action_boundary_times = results["action_boundary_times"]
coarse_boundary_times = results["coarse_boundary_times"]
evaluation_interval = results["evaluation_interval"]
results_per_window = results["results_per_window"]

number_of_curves = len(encoder_window_lengths)
video_end_seconds = action_segments[-1]["end_seconds"]

FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
output_prefix = FIGURE_DIRECTORY / results["result_name"]


def shared_legend_handles():
    """Legend entries used at the bottom of figures 1 and 2."""
    return [
        Line2D([], [], **helpers.ACTION_BOUNDARY_STYLE, label="Internal action boundary"),
        Line2D([], [], **helpers.COARSE_BOUNDARY_STYLE, label="Internal coarse boundary"),
        Line2D([], [], marker="o", color="black", linestyle="none", markersize=4, label="Detected peak"),
        Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="Peak threshold"),
        Patch(color=helpers.NOT_EVALUATED_COLOR, label="Not evaluated"),
    ]


# ---------------------------------------------------------------------------
# Figure 1: overview of the whole video
# ---------------------------------------------------------------------------

number_of_action_rows = len(helpers.action_names_in_order_of_appearance(action_segments))

height_ratios = [0.5, 0.17 * number_of_action_rows] + [1.3] * number_of_curves
overview_figure, overview_axes = plt.subplots(
    len(height_ratios), 1,
    figsize=(14, 7 + 1.6 * number_of_curves),
    sharex=True,
    gridspec_kw={"height_ratios": height_ratios, "hspace": 0.35},
)
coarse_axis = overview_axes[0]
action_axis = overview_axes[1]
curve_axes = overview_axes[2:]

helpers.draw_coarse_bar(coarse_axis, coarse_segments, minimum_seconds_for_text=15, font_size=9)
coarse_axis.set_ylabel("Coarse", rotation=0, ha="right", va="center", fontsize=10)
helpers.draw_annotated_boundaries(coarse_axis, [], coarse_boundary_times)

helpers.draw_action_rows(action_axis, action_segments, font_size=8)
helpers.draw_annotated_boundaries(action_axis, [], coarse_boundary_times)

# One shared y-scale for all raw curves, so heights can be compared honestly.
largest_score = np.nanmax(surprise_scores)
shared_y_limit = 1.08 * largest_score

for curve_index, curve_axis in enumerate(curve_axes):
    window_frames = int(encoder_window_lengths[curve_index])
    color = helpers.color_for_window(window_frames)
    curve_scores = surprise_scores[curve_index]                 # (1543,)
    curve_peaks = is_peak[curve_index]                          # (1543,) True/False

    helpers.shade_not_evaluated(curve_axis, evaluation_interval, 0.0, video_end_seconds)
    helpers.draw_annotated_boundaries(curve_axis, action_boundary_times, coarse_boundary_times)

    curve_axis.plot(timestamps, curve_scores, color=color, linewidth=0.9)
    curve_axis.plot(timestamps[curve_peaks], curve_scores[curve_peaks],
                    "o", color=color, markersize=3)
    curve_axis.axhline(peak_thresholds[curve_index], color=color, linestyle="--", linewidth=0.8)

    curve_axis.set_ylim(0, shared_y_limit)
    curve_axis.set_ylabel(
        f"M={window_frames}\n{window_frames / helpers.SAMPLED_FRAMES_PER_SECOND:.2f} s",
        rotation=0, ha="right", va="center", fontsize=10, labelpad=22,
    )
    curve_axis.grid(axis="y", alpha=0.25)

    # Write this curve's F1 scores in the top-right corner.
    action_metrics = results_per_window[curve_index]["action_boundaries"]
    metrics_text = (
        f"{results_per_window[curve_index]['number_of_peaks_in_interval']} peaks | "
        f"F1@1s {action_metrics['1s']['f1']:.2f} (random {action_metrics['1s']['random_f1_mean']:.2f}) | "
        f"F1@2s {action_metrics['2s']['f1']:.2f} (random {action_metrics['2s']['random_f1_mean']:.2f})"
    )
    curve_axis.text(0.995, 0.93, metrics_text, transform=curve_axis.transAxes,
                    ha="right", va="top", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})

coarse_axis.set_xlim(0, video_end_seconds)
curve_axes[-1].set_xlabel("Nominal video time (seconds)", fontsize=10)

overview_figure.suptitle(
    f"{VIDEO_ID} | {feature_name} | M = {window_meaning}\n"
    f"Vary M; history W={HISTORY_LENGTH} (~16 s) and advance (0.25 s) stay fixed | "
    "raw surprise, shared y-scale | dots = peaks above mean + 0.5 std | annotation timing provisional",
    fontsize=12,
)
overview_figure.legend(handles=shared_legend_handles(), loc="lower center", ncol=5,
                       frameon=False, fontsize=9)
overview_figure.subplots_adjust(left=0.14, right=0.98, top=0.93, bottom=0.06)

overview_path = Path(f"{output_prefix}_overview.png")
overview_figure.savefig(overview_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(overview_figure)
print(f"Saved overview: {overview_path}")


# ---------------------------------------------------------------------------
# Figure 2: close-up around each coarse boundary (z-scores)
# ---------------------------------------------------------------------------

for coarse_boundary_time in coarse_boundary_times:
    close_up_start = coarse_boundary_time - CLOSE_UP_HALF_WIDTH_SECONDS
    close_up_end = coarse_boundary_time + CLOSE_UP_HALF_WIDTH_SECONDS

    # Only the action segments that overlap the close-up get a row.
    visible_action_segments = []
    for segment in action_segments:
        if segment["end_seconds"] > close_up_start and segment["start_seconds"] < close_up_end:
            visible_action_segments.append(segment)
    number_of_visible_rows = len(helpers.action_names_in_order_of_appearance(visible_action_segments))

    # Boolean mask: which timestamps fall inside the close-up. Shape (1543,).
    inside_close_up = (timestamps >= close_up_start) & (timestamps <= close_up_end)

    height_ratios = [0.5, 0.25 * number_of_visible_rows] + [1.0] * number_of_curves
    close_up_figure, close_up_axes = plt.subplots(
        len(height_ratios), 1,
        figsize=(13, 5 + 1.2 * number_of_curves),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.3},
    )
    coarse_axis = close_up_axes[0]
    action_axis = close_up_axes[1]
    curve_axes = close_up_axes[2:]

    helpers.draw_coarse_bar(coarse_axis, coarse_segments, minimum_seconds_for_text=3, font_size=9)
    coarse_axis.set_ylabel("Coarse", rotation=0, ha="right", va="center", fontsize=10)
    helpers.draw_annotated_boundaries(coarse_axis, [], [coarse_boundary_time])

    helpers.draw_action_rows(action_axis, visible_action_segments, font_size=9)
    helpers.draw_annotated_boundaries(action_axis, action_boundary_times, [coarse_boundary_time])

    # Shared z-score y-limits for this close-up.
    visible_z_scores = z_scores[:, inside_close_up]                 # (5, number inside)
    lowest_z = min(-1.5, np.nanmin(visible_z_scores) - 0.3)
    highest_z = max(3.0, np.nanmax(visible_z_scores) + 0.3)

    for curve_index, curve_axis in enumerate(curve_axes):
        window_frames = int(encoder_window_lengths[curve_index])
        color = helpers.color_for_window(window_frames)
        curve_z = z_scores[curve_index]                             # (1543,)
        curve_peaks = is_peak[curve_index] & inside_close_up        # (1543,)

        helpers.draw_annotated_boundaries(curve_axis, action_boundary_times, [coarse_boundary_time])
        curve_axis.axhline(0.0, color="black", linewidth=0.5, alpha=0.4)

        # The peak rule (mean + 0.5 std) is exactly z = 0.5.
        peak_threshold_in_z = (
            (peak_thresholds[curve_index] - results["curve_means"][curve_index])
            / results["curve_standard_deviations"][curve_index]
        )
        curve_axis.axhline(peak_threshold_in_z, color=color, linestyle="--", linewidth=0.8)

        curve_axis.plot(timestamps[inside_close_up], curve_z[inside_close_up],
                        color=color, linewidth=1.6)
        curve_axis.plot(timestamps[curve_peaks], curve_z[curve_peaks],
                        "o", color=color, markersize=4)

        curve_axis.set_ylim(lowest_z, highest_z)
        curve_axis.set_ylabel(
            f"M={window_frames}\n{window_frames / helpers.SAMPLED_FRAMES_PER_SECOND:.2f} s",
            rotation=0, ha="right", va="center", fontsize=10, labelpad=22,
        )
        curve_axis.grid(axis="y", alpha=0.25)

        # Text: nearest peak to the boundary and the highest z-score within +-2 s.
        for coarse_result in results_per_window[curve_index]["coarse_boundaries"]:
            if abs(coarse_result["boundary_seconds"] - coarse_boundary_time) > 1e-6:
                continue
            nearest_offset = coarse_result["nearest_peak_offset_seconds"]
            if nearest_offset is None:
                nearest_text = "no peak"
            else:
                nearest_text = f"{nearest_offset:+.2f} s"
            curve_axis.text(
                0.995, 0.92,
                f"nearest peak {nearest_text} | highest z within +-2 s: "
                f"{coarse_result['highest_z_score_within_2s']:+.2f}",
                transform=curve_axis.transAxes, ha="right", va="top", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )

    coarse_axis.set_xlim(close_up_start, close_up_end)
    curve_axes[-1].set_xlabel("Nominal video time (seconds)", fontsize=10)

    close_up_figure.suptitle(
        f"{feature_name}: window comparison around coarse boundary {coarse_boundary_time:.2f} s\n"
        f"z-scores (each curve divided by its own std) | history W={HISTORY_LENGTH} | "
        "annotation timing provisional",
        fontsize=12,
    )
    close_up_figure.legend(handles=shared_legend_handles()[:4], loc="lower center", ncol=4,
                           frameon=False, fontsize=9)
    close_up_figure.subplots_adjust(left=0.15, right=0.98, top=0.91, bottom=0.08)

    close_up_path = Path(f"{output_prefix}_coarse_boundary_{coarse_boundary_time:.0f}s.png")
    close_up_figure.savefig(close_up_path, dpi=FIGURE_DOTS_PER_INCH)
    plt.close(close_up_figure)
    print(f"Saved coarse-boundary close-up: {close_up_path}")


# ---------------------------------------------------------------------------
# Figure 3: action-boundary F1 versus the random baseline
# ---------------------------------------------------------------------------

tolerance_keys = ["1s", "2s"]
f1_figure, f1_axes = plt.subplots(1, len(tolerance_keys), figsize=(11, 4.2), sharey=True)

bar_positions = np.arange(number_of_curves)          # (5,) one group per encoder window
bar_width = 0.38

for tolerance_index, tolerance_key in enumerate(tolerance_keys):
    axis = f1_axes[tolerance_index]

    real_f1 = []                  # length 5
    random_f1_mean = []           # length 5
    random_f1_spread = []         # length 5
    for window_result in results_per_window:
        metrics = window_result["action_boundaries"][tolerance_key]
        real_f1.append(metrics["f1"])
        random_f1_mean.append(metrics["random_f1_mean"])
        random_f1_spread.append(metrics["random_f1_std"])

    bar_colors = [helpers.color_for_window(length) for length in encoder_window_lengths]
    axis.bar(bar_positions - bar_width / 2, real_f1, width=bar_width,
             color=bar_colors, label="Surprise peaks")
    axis.bar(bar_positions + bar_width / 2, random_f1_mean, width=bar_width,
             yerr=random_f1_spread, capsize=3, color="#bbbbbb",
             label="Random peaks (mean +- std)")

    # Precision / recall under each colored bar.
    for curve_index, window_result in enumerate(results_per_window):
        metrics = window_result["action_boundaries"][tolerance_key]
        axis.text(bar_positions[curve_index] - bar_width / 2, real_f1[curve_index] + 0.01,
                  f"P {metrics['precision']:.2f}\nR {metrics['recall']:.2f}",
                  ha="center", va="bottom", fontsize=7)

    axis.set_xticks(bar_positions)
    axis.set_xticklabels([f"M={int(length)}" for length in encoder_window_lengths])
    axis.set_title(f"Tolerance +-{tolerance_key}", fontsize=11)
    axis.grid(axis="y", alpha=0.25)

f1_axes[0].set_ylabel("F1 (action boundaries)")
f1_axes[0].legend(fontsize=8, loc="upper right")
upper_limit = max(0.45, 1.6 * max(
    max(result["action_boundaries"][key]["f1"] for result in results_per_window)
    for key in tolerance_keys
))
f1_axes[0].set_ylim(0, upper_limit)

number_of_action_boundaries = len(action_boundary_times)
f1_figure.suptitle(
    f"{VIDEO_ID} | {feature_name}: action-boundary F1 per window (W={HISTORY_LENGTH})\n"
    f"{number_of_action_boundaries} boundaries in one video, so differences are not yet reliable",
    fontsize=11,
)
f1_figure.tight_layout()

f1_path = Path(f"{output_prefix}_action_f1.png")
f1_figure.savefig(f1_path, dpi=FIGURE_DOTS_PER_INCH)
plt.close(f1_figure)
print(f"Saved F1 comparison: {f1_path}")

print("PASS: encoder-window report figures created.")
