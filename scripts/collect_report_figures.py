"""
Collect the results of OUR METHOD (V-JEPA 2 surprise) for the report, from
every video that already has final results, into one folder:

    outputs/final/report/
        results.md    the important numbers in four small tables
        figures/      the figures to put in the report (copied and renamed)

Under WSL the folder is also copied to Documents\\aer1515\\report in Windows.

It only reads what make_final_results.py has saved (no GPU, takes seconds).

Run from the project folder:
    python -I scripts/collect_report_figures.py
"""

from pathlib import Path
import argparse
import csv
import json
import shutil
import subprocess


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
FINAL_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "final"
METRICS_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "metrics"
REPORT_DIRECTORY = FINAL_DIRECTORY / "report"
REPORT_FIGURES = REPORT_DIRECTORY / "figures"

FIRST_VIDEO_ID = "rgb-01-1"
HISTORY_LENGTH = 64
WINDOW_LENGTHS = [4, 8, 16, 32, 64]

# Figures taken from each video's final folder: (file there, new name, what it shows).
# The new name gets the video id in front, for example rgb-03-2_surprise_curves.png.
FIGURES_PER_VIDEO = [
    ("vjepa2_window_overview.png", "surprise_curves.png",
     "Our surprise curves (V-JEPA 2, every window M) over the whole video, with action and coarse annotations"),
    ("average_precision.png", "average_precision.png",
     "Average precision for action boundaries: our surprise vs cosine change, DINOv2 and random peaks"),
    ("peak_timing_aligned_average.png", "peak_timing.png",
     "Scores averaged around the action boundaries: when does the surprise peak come?"),
    ("region_surprise_average_precision.png", "region_surprise.png",
     "Surprise per image region (most surprised region, top 10%) vs the whole image"),
]

argument_parser = argparse.ArgumentParser(description="Collect the report figures and key numbers.")
argument_parser.add_argument("--video-ids", nargs="+", default=["rgb-01-1", "rgb-03-2"],
                             help="videos to include (default: rgb-01-1 rgb-03-2)")
arguments = argument_parser.parse_args()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def final_folder_of(video_id):
    """rgb-01-1 is directly in outputs/final; every other video has its own subfolder."""
    if video_id == FIRST_VIDEO_ID:
        return FINAL_DIRECTORY
    return FINAL_DIRECTORY / video_id


def read_metrics(video_id, name):
    """Read outputs/metrics/<video id>_<name>.json (None if it does not exist)."""
    path = METRICS_DIRECTORY / f"{video_id}_{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def find_row(rows, **wanted):
    """The first row (dictionary) whose values match all `wanted` values, or None."""
    for row in rows:
        if all(row.get(key) == value for key, value in wanted.items()):
            return row
    return None


def read_boundaries_caught(video_id):
    """
    {curve name: number of action boundaries caught} from the last row of
    <video id>_each_boundary_W64.csv (written by analyze_each_boundary.py).
    """
    path = METRICS_DIRECTORY / f"{video_id}_each_boundary_W{HISTORY_LENGTH}.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as csv_file:
        rows = list(csv.reader(csv_file))
    curve_names = rows[0][3:]                        # the first 3 columns are time, boundary, is_coarse
    caught_counts = rows[-1][3:]                     # last row: "boundaries caught"
    return {name: int(count) for name, count in zip(curve_names, caught_counts)}


def value_range(values, number_format="{:+.2f}"):
    """'+1.18 to +1.96' (or a single value if all are equal)."""
    low, high = min(values), max(values)
    if abs(high - low) < 1e-9:
        return number_format.format(low)
    return f"{number_format.format(low)} to {number_format.format(high)}"


def windows_report_folder():
    """Windows folder Documents\\aer1515\\report as a Linux path, or None outside WSL."""
    try:
        windows_answer = subprocess.run(["cmd.exe", "/c", "echo %USERPROFILE%"],
                                        capture_output=True, text=True, timeout=10, cwd="/mnt/c")
        conversion = subprocess.run(["wslpath", windows_answer.stdout.strip()],
                                    capture_output=True, text=True, timeout=10)
        if not windows_answer.stdout.strip() or not conversion.stdout.strip():
            return None
        return Path(conversion.stdout.strip()) / "Documents" / "aer1515" / "report"
    except (FileNotFoundError, NotADirectoryError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# 1. Which videos have results?
# ---------------------------------------------------------------------------

video_ids = []
for video_id in arguments.video_ids:
    if (final_folder_of(video_id) / "summary.md").exists() and read_metrics(video_id, "precision_recall_W64"):
        video_ids.append(video_id)
    else:
        print(f"Skipping {video_id}: no final results (run make_final_results.py --video-id {video_id}).")
if not video_ids:
    raise SystemExit("STOP: no video has final results yet.")

# Start a clean report folder (it only ever contains copies).
if REPORT_DIRECTORY.exists():
    shutil.rmtree(REPORT_DIRECTORY)
REPORT_FIGURES.mkdir(parents=True)


# ---------------------------------------------------------------------------
# 2. Copy the figures
# ---------------------------------------------------------------------------

figure_list = []      # (new file name, description), in reading order
for video_id in video_ids:
    source_figures = final_folder_of(video_id) / "figures"
    for source_name, new_name, description in FIGURES_PER_VIDEO:
        if (source_figures / source_name).exists():
            shutil.copyfile(source_figures / source_name, REPORT_FIGURES / f"{video_id}_{new_name}")
            figure_list.append((f"{video_id}_{new_name}", description))

    # One close-up of our surprise curves around each coarse boundary.
    comparison = read_metrics(video_id, f"vjepa2_window_comparison_W{HISTORY_LENGTH}")
    coarse_boundary_times = comparison["coarse_boundary_times_seconds"]
    for coarse_time in coarse_boundary_times:
        if len(coarse_boundary_times) == 1:
            source_name = "vjepa2_coarse_boundary_closeup.png"
        else:
            source_name = f"vjepa2_coarse_boundary_closeup_{coarse_time:.0f}s.png"
        if (source_figures / source_name).exists():
            new_name = f"{video_id}_coarse_boundary_{coarse_time:.0f}s.png"
            shutil.copyfile(source_figures / source_name, REPORT_FIGURES / new_name)
            figure_list.append((new_name, f"Our surprise curves (z-scores) in the 40 s around the coarse "
                                          f"boundary at {coarse_time:.1f} s"))


# ---------------------------------------------------------------------------
# 3. results.md: the important numbers for our method
# ---------------------------------------------------------------------------

lines = ["# Results of our method (V-JEPA 2 surprise)", ""]
lines.append(f"Videos: {', '.join(video_ids)}. History W = {HISTORY_LENGTH} embeddings (~16 s). "
             "AP = average precision for ACTION boundaries (peaks ranked by height, matched within "
             "±1 s or ±2 s). 'Shifted' = AP after moving all peaks earlier by the best delay.")
lines.append("")

# (a) Action boundaries, every window length M.
lines.append("## 1. Action boundaries")
lines.append("")
lines.append("| video | M | AP ±1 s | AP ±2 s | best delay | AP ±1 s shifted | boundaries caught |")
lines.append("|---|---|---|---|---|---|---|")
best_other_lines = []
for video_id in video_ids:
    precision_recall = read_metrics(video_id, f"precision_recall_W{HISTORY_LENGTH}")
    timing = read_metrics(video_id, f"peak_timing_W{HISTORY_LENGTH}")
    caught = read_boundaries_caught(video_id)
    number_of_boundaries = precision_recall["number_of_action_boundaries"]

    for window_length in WINDOW_LENGTHS:
        one_second = find_row(precision_recall["results"], feature_set="vjepa2", window_length=window_length,
                              score="surprise", tolerance_seconds=1.0)
        two_seconds = find_row(precision_recall["results"], feature_set="vjepa2", window_length=window_length,
                               score="surprise", tolerance_seconds=2.0)
        timing_row = find_row(timing["results"], feature_set="vjepa2", window_length=window_length,
                              score="surprise")
        caught_text = caught.get(f"V-JEPA 2 M={window_length} surprise", "-")
        lines.append(f"| {video_id} | {window_length} | {one_second['average_precision']:.3f} | "
                     f"{two_seconds['average_precision']:.3f} | {timing_row['best_delay_seconds']:+.2f} s | "
                     f"{timing_row['average_precision_best_delay']:.3f} | {caught_text} of {number_of_boundaries} |")

    random_one = precision_recall["random_baseline"]["1s"]
    random_two = precision_recall["random_baseline"]["2s"]
    random_timing = timing["random_peaks"]
    lines.append(f"| {video_id} | random peaks | {random_one['average_precision_mean']:.3f} "
                 f"± {random_one['average_precision_std']:.3f} | {random_two['average_precision_mean']:.3f} "
                 f"± {random_two['average_precision_std']:.3f} | - | "
                 f"{random_timing['average_precision_best_delay_mean']:.3f} | "
                 f"about {0.05 * number_of_boundaries:.0f} by luck |")

    # For comparison: the best score that is NOT our method (±1 s, no shift).
    other_rows = [row for row in precision_recall["results"] if row["tolerance_seconds"] == 1.0
                  and not (row["feature_set"] == "vjepa2" and row["score"] == "surprise")]
    best_other = max(other_rows, key=lambda row: row["average_precision"])
    best_other_lines.append(f"- {video_id}: {best_other['feature_set']} {best_other['score']}, "
                            f"M = {best_other['window_length']}: AP ±1 s = {best_other['average_precision']:.3f}")
lines.append("")
lines.append("Best other score for comparison (cosine change or DINOv2):")
lines.append("")
lines.extend(best_other_lines)
lines.append("")

# (b) Coarse boundaries.
lines.append("## 2. Coarse boundaries")
lines.append("")
lines.append("Height = highest z-score of our surprise within ±2 s of the boundary (over the 5 window lengths). "
             "'Random as high' = share of random moments with the same height (below 5% = stands out).")
lines.append("")
lines.append("| video | time | change | height | typical action boundary | random as high |")
lines.append("|---|---|---|---|---|---|")
for video_id in video_ids:
    coarse_check = read_metrics(video_id, f"coarse_boundary_check_W{HISTORY_LENGTH}")
    comparison = read_metrics(video_id, f"vjepa2_window_comparison_W{HISTORY_LENGTH}")
    coarse_segments = comparison["coarse_segments"]
    for coarse_time in comparison["coarse_boundary_times_seconds"]:
        rows_here = [row for row in coarse_check["rows"] if row["feature_set"] == "vjepa2"
                     and row["score"] == "surprise" and abs(row["coarse_boundary_seconds"] - coarse_time) < 1e-6]
        label_before = next(segment["label"] for segment in coarse_segments
                            if abs(segment["end_seconds"] - coarse_time) < 1e-6)
        label_after = next(segment["label"] for segment in coarse_segments
                           if abs(segment["start_seconds"] - coarse_time) < 1e-6)
        heights = [row["coarse_highest_z_within_2s"] for row in rows_here]
        action_heights = [row["action_boundaries_mean_highest_z_within_2s"] for row in rows_here]
        random_shares = [100 * row["share_of_random_moments_at_least_as_high"] for row in rows_here]
        lines.append(f"| {video_id} | {coarse_time:.1f} s | {label_before.replace('_', ' ')} → "
                     f"{label_after.replace('_', ' ')} | {value_range(heights)} | {value_range(action_heights)} | "
                     f"{value_range(random_shares, '{:.0f}')}% |")
lines.append("")

# (c) Surprise per image region.
region_lines = []
for video_id in video_ids:
    patch_results = read_metrics(video_id, f"patch_surprise_W{HISTORY_LENGTH}")
    if patch_results is None:
        continue
    caught = read_boundaries_caught(video_id)
    number_of_boundaries = read_metrics(video_id, f"precision_recall_W{HISTORY_LENGTH}")["number_of_action_boundaries"]
    caught_name = {"whole image": "surprise", "top 10% regions": "top 10% regions",
                   "most surprised region": "most surprised region"}
    window_lengths_here = sorted({row["window_length"] for row in patch_results["results"]})
    for window_length in window_lengths_here:
        for variant in ["whole image", "top 10% regions", "most surprised region"]:
            row = find_row(patch_results["results"], window_length=window_length, variant=variant)
            caught_text = caught.get(f"V-JEPA 2 M={window_length} {caught_name[variant]}", "-")
            region_lines.append(f"| {video_id} | {window_length} | {variant} | {row['average_precision_1s']:.3f} | "
                                f"{row['average_precision_2s']:.3f} | {caught_text} of {number_of_boundaries} |")
if region_lines:
    lines.append("## 3. Surprise per image region (8 x 8 regions)")
    lines.append("")
    lines.append("| video | M | variant | AP ±1 s | AP ±2 s | boundaries caught |")
    lines.append("|---|---|---|---|---|---|")
    lines.extend(region_lines)
    lines.append("")

# (d) Figure list.
lines.append("## Figures (in `figures/`)")
lines.append("")
for file_name, description in figure_list:
    lines.append(f"- `{file_name}`: {description}")
lines.append("")
lines.append("Review videos (not in this folder): `outputs/videos/window_comparison/<video id>_vjepa2_window_comparison_W64.mp4`")

(REPORT_DIRECTORY / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Report, and copy to Windows
# ---------------------------------------------------------------------------

print(f"Report folder: {REPORT_DIRECTORY}")
print("   results.md")
for file_name, _ in figure_list:
    print(f"   figures/{file_name}")

windows_folder = windows_report_folder()
if windows_folder is not None:
    if windows_folder.exists():
        shutil.rmtree(windows_folder)
    shutil.copytree(REPORT_DIRECTORY, windows_folder)
    print(f"Windows copy (open this one): {windows_folder}")
print("PASS: report figures and results collected.")
