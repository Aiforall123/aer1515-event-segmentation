"""
Shared loading and drawing helpers for the encoder-window comparison.

Used by:
    scripts/plot_encoder_window_figures.py   -> report figures (PNG)
    scripts/render_encoder_window_video.py   -> synchronized review video (MP4)
    scripts/evaluate_precision_recall.py     -> precision-recall figures (PNG)

Keeping these in ONE file guarantees that the figures and the video use the
same colors, the same label names and the same boundary markers.

This file is not run directly. The two scripts above import it.
"""

from pathlib import Path
import json
import textwrap

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

SAMPLED_FRAMES_PER_SECOND = 16.0

# One color per window length M, so M=4 is always blue, M=64 always purple,
# whichever feature extractor is used (same colors as our teammate's video).
WINDOW_COLORS = {
    1: "tab:brown",
    4: "tab:blue",
    8: "tab:orange",
    16: "tab:green",
    32: "tab:red",
    64: "tab:purple",
}


def color_for_window(window_length):
    """Color used for the curve of one window length (gray if not listed)."""
    return WINDOW_COLORS.get(int(window_length), "tab:gray")

# Labels that mean "no activity is happening".
NON_ACTIVITY_LABELS = {"action_start", "action_end"}

# Colors for the coarse bar (same as the earlier ChatGPT figures).
COARSE_COLORS = {
    "action_start": "#dddddd",
    "ingredient_preparation": "#99d5b5",
    "dressing_preparation": "#f2c080",
    "finishing_and_serving": "#c5b0d5",
    "action_end": "#dddddd",
}

# How annotated boundaries are drawn everywhere.
ACTION_BOUNDARY_STYLE = {"color": "gray", "linestyle": ":", "linewidth": 0.8}
COARSE_BOUNDARY_STYLE = {"color": "crimson", "linestyle": "--", "linewidth": 1.4}

# Light gray shading for times that are NOT evaluated (warm-up, start, end).
NOT_EVALUATED_COLOR = "#eeeeee"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_comparison_results(project_directory, result_name):
    """
    Read the files written by compare_encoder_windows.py.

    result_name is for example "rgb-01-1_vjepa2_window_comparison_W64".

    Returns a dictionary. The arrays have these shapes (for rgb-01-1 and
    V-JEPA 2 with 5 window lengths; DINOv2 has 6):
        timestamps                (1543,)    end time of each clip, seconds
        encoder_window_lengths    (5,)       4, 8, 16, 32, 64
        surprise_scores           (5, 1543)  one row per window; NaN during warm-up
        is_peak                   (5, 1543)  True where a peak was detected
        peak_thresholds           (5,)       one threshold per curve
        curve_means               (5,)       mean of each curve inside the evaluation interval
        curve_standard_deviations (5,)       std of each curve inside the evaluation interval
    """
    metrics_directory = Path(project_directory) / "outputs" / "metrics"
    scores_path = metrics_directory / f"{result_name}.npz"
    summary_path = metrics_directory / f"{result_name}.json"

    for required_path in [scores_path, summary_path]:
        if not required_path.exists():
            raise SystemExit(
                f"STOP: missing {required_path}\n"
                "Run first: python -I scripts/compare_encoder_windows.py"
            )

    results = {"result_name": result_name}

    with np.load(scores_path, allow_pickle=False) as saved_scores:
        results["timestamps"] = saved_scores["timestamps"]
        results["encoder_window_lengths"] = saved_scores["encoder_window_lengths"]
        results["surprise_scores"] = saved_scores["surprise_scores"]
        results["is_peak"] = saved_scores["is_peak"]
        results["peak_thresholds"] = saved_scores["peak_thresholds"]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    results["summary"] = summary
    results["feature_set_display_name"] = summary.get("feature_set_display_name", "V-JEPA 2")
    results["window_meaning"] = summary.get("window_meaning", "frames seen by the video encoder")
    results["action_segments"] = summary["action_segments"]
    results["coarse_segments"] = summary["coarse_segments"]
    results["action_boundary_times"] = summary["action_boundary_times_seconds"]
    results["coarse_boundary_times"] = summary["coarse_boundary_times_seconds"]
    results["evaluation_interval"] = summary["evaluation_interval_seconds"]
    results["results_per_window"] = summary["results_per_encoder_window"]

    curve_means = []
    curve_standard_deviations = []
    for window_result in summary["results_per_encoder_window"]:
        curve_means.append(window_result["curve_mean"])
        curve_standard_deviations.append(window_result["curve_standard_deviation"])
    results["curve_means"] = np.array(curve_means)
    results["curve_standard_deviations"] = np.array(curve_standard_deviations)

    # Basic shape checks so a mismatch is caught here, not deep inside plotting.
    number_of_curves = len(results["encoder_window_lengths"])
    number_of_timestamps = len(results["timestamps"])
    assert results["surprise_scores"].shape == (number_of_curves, number_of_timestamps)
    assert results["is_peak"].shape == (number_of_curves, number_of_timestamps)
    assert len(results["results_per_window"]) == number_of_curves

    return results


def compute_z_scores(results):
    """
    Express every curve in units of its OWN standard deviation:
        z = (surprise - curve mean) / curve standard deviation

    This makes curves from different windows comparable in height.
    Returns an array of shape (number_of_windows, 1543).
    """
    means = results["curve_means"][:, np.newaxis]                              # (windows, 1)
    standard_deviations = results["curve_standard_deviations"][:, np.newaxis]  # (windows, 1)
    return (results["surprise_scores"] - means) / standard_deviations          # (windows, 1543)


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

def readable_label(label):
    """'place_tomato_into_bowl' -> 'place tomato into bowl'."""
    return label.replace("_", " ")


def window_description(window_frames):
    """64 -> 'M = 64 frames (4.00 s)'."""
    return f"M = {window_frames} frames ({window_frames / SAMPLED_FRAMES_PER_SECOND:.2f} s)"


def action_names_in_order_of_appearance(action_segments):
    """List of distinct action names, in the order they first appear in the video."""
    action_names = []
    for segment in action_segments:
        if segment["label"] not in action_names:
            action_names.append(segment["label"])
    return action_names


def action_color_lookup(action_names):
    """Dictionary: action name -> color, using matplotlib's 20-color palette."""
    palette = plt.get_cmap("tab20")
    color_for_action = {}
    for action_index, action_name in enumerate(action_names):
        color_for_action[action_name] = palette(action_index % 20)
    return color_for_action


# ---------------------------------------------------------------------------
# Drawing helpers (each one draws into an existing matplotlib axis)
# ---------------------------------------------------------------------------

def draw_coarse_bar(axis, coarse_segments, minimum_seconds_for_text, font_size):
    """One colored block per coarse segment, with its (wrapped) name inside."""
    for segment in coarse_segments:
        start_seconds = segment["start_seconds"]
        end_seconds = segment["end_seconds"]
        segment_width = end_seconds - start_seconds

        axis.axvspan(
            start_seconds, end_seconds,
            color=COARSE_COLORS.get(segment["label"], "#cccccc"), linewidth=0,
        )
        if segment_width >= minimum_seconds_for_text:
            # Break long names over two lines, e.g. "ingredient\npreparation".
            # break_long_words=False keeps whole words together.
            wrapped_name = "\n".join(textwrap.wrap(
                readable_label(segment["label"]), width=10, break_long_words=False
            ))
            axis.text(
                start_seconds + segment_width / 2, 0.5, wrapped_name,
                ha="center", va="center", fontsize=font_size, clip_on=True,
            )

    axis.set_ylim(0, 1)
    axis.set_yticks([])


def draw_action_rows(axis, action_segments, font_size):
    """
    Gantt-style chart: ONE ROW PER ACTION NAME (like the ChatGPT video).
    The first action to appear is at the top.
    """
    action_names = action_names_in_order_of_appearance(action_segments)
    color_for_action = action_color_lookup(action_names)

    for segment in action_segments:
        row_number = action_names.index(segment["label"])
        axis.barh(
            row_number,
            width=segment["end_seconds"] - segment["start_seconds"],
            left=segment["start_seconds"],
            height=0.7,
            color=color_for_action[segment["label"]],
        )

    readable_names = [readable_label(name) for name in action_names]
    axis.set_yticks(range(len(action_names)))
    axis.set_yticklabels(readable_names, fontsize=font_size)
    axis.set_ylim(len(action_names) - 0.5, -0.5)    # first action at the top
    axis.tick_params(axis="y", length=0)


def draw_annotated_boundaries(axis, action_boundary_times, coarse_boundary_times):
    """Gray dotted lines for action boundaries, crimson dashed for coarse boundaries."""
    for boundary_time in action_boundary_times:
        axis.axvline(boundary_time, **ACTION_BOUNDARY_STYLE)
    for boundary_time in coarse_boundary_times:
        axis.axvline(boundary_time, **COARSE_BOUNDARY_STYLE)


def shade_not_evaluated(axis, evaluation_interval, total_start, total_end):
    """Light gray background outside the evaluation interval."""
    evaluation_start, evaluation_end = evaluation_interval
    if evaluation_start > total_start:
        axis.axvspan(total_start, evaluation_start, color=NOT_EVALUATED_COLOR, linewidth=0, zorder=0)
    if evaluation_end < total_end:
        axis.axvspan(evaluation_end, total_end, color=NOT_EVALUATED_COLOR, linewidth=0, zorder=0)
