"""
Recreate every final figure and table of ONE video with one command, and
collect them in outputs/final/ (the only part of outputs/ that goes to GitHub).

It needs the saved embeddings of that video (no GPU, no model download):
    outputs/embeddings/<video id>_M{4,8,16,32,64}_step4.npz          (V-JEPA 2)
    outputs/embeddings/<video id>_dinov2_M{1,4,8,16,32,64}_step4.npz  (DINOv2)
and, optionally, the V-JEPA 2 region embeddings:
    outputs/embeddings/<video id>_vjepa2_regions8x8_M*_step4.npz

Steps it runs (each is a normal script you can also run on its own):
    1. compute_and_plot_surprise.py          first V-JEPA 2 curve (M = 64, W = 64)   [rgb-01-1 only]
    2. compare_surprise_histories.py         history length W = 16 ... 256           [rgb-01-1 only]
    3. compare_encoder_windows.py            window length M, for V-JEPA 2 and DINOv2
    4. plot_encoder_window_figures.py        overview and coarse-boundary figures
    5. evaluate_precision_recall.py          average precision (main result)
    6. analyze_peak_timing.py                are peaks early or late?
    7. verify_coarse_boundary.py             are the coarse boundaries picked up?
    8. evaluate_patch_surprise.py            surprise per image region (only if region embeddings exist)
    9. analyze_each_boundary.py              which action boundaries are caught?
  (10. render_encoder_window_video.py        only with --with-videos, ~6 min each)

Result:
    outputs/final/                 for the first video, rgb-01-1
    outputs/final/<video id>/      for every other video
        summary.md     key numbers in tables, and the list of figures
        figures/       the figures for the report
        tables/        the numbers as CSV files (open in Excel)

Under WSL, the result folder is also copied to the Windows folder
Documents\\aer1515\\final, where Windows apps can open the files.

Run from the project folder:
    python -I scripts/make_final_results.py
    python -I scripts/make_final_results.py --with-videos
    python -I scripts/make_final_results.py --video-id rgb-03-2 --with-videos
"""

from pathlib import Path
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment

PROJECT_DIRECTORY = SCRIPTS_DIRECTORY.parent
VIDEO_ID = experiment.VIDEO_ID       # rgb-01-1, unless --video-id is given
IS_FIRST_VIDEO = VIDEO_ID == experiment.DEFAULT_VIDEO_ID
HISTORY_LENGTH = 64

OUTPUTS_DIRECTORY = PROJECT_DIRECTORY / "outputs"
SOURCE_FIGURES = OUTPUTS_DIRECTORY / "figures"
SOURCE_METRICS = OUTPUTS_DIRECTORY / "metrics"

# The first video keeps its place directly in outputs/final/ (where it was
# before we had a second video); every other video gets its own subfolder.
if IS_FIRST_VIDEO:
    FINAL_DIRECTORY = OUTPUTS_DIRECTORY / "final"
else:
    FINAL_DIRECTORY = OUTPUTS_DIRECTORY / "final" / VIDEO_ID
FINAL_FIGURES = FINAL_DIRECTORY / "figures"
FINAL_TABLES = FINAL_DIRECTORY / "tables"

FEATURE_SETS = ["vjepa2", "dinov2"]

argument_parser = argparse.ArgumentParser(description="Recreate all final figures and tables of one video.")
argument_parser.add_argument("--with-videos", action="store_true",
                             help="also render the two review videos (about 6 minutes each)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def run_script(script_name, extra_arguments=None):
    """Run one of our scripts with the same Python, in isolated mode (-I)."""
    if extra_arguments is None:
        extra_arguments = []
    if not IS_FIRST_VIDEO:
        extra_arguments = extra_arguments + ["--video-id", VIDEO_ID]      # every step works on the same video
    command = [sys.executable, "-I", str(SCRIPTS_DIRECTORY / script_name)] + extra_arguments
    print("\n" + "=" * 78)
    print("RUNNING:", script_name, " ".join(extra_arguments))
    print("=" * 78, flush=True)
    finished = subprocess.run(command, cwd=PROJECT_DIRECTORY)
    if finished.returncode != 0:
        raise SystemExit(f"STOP: {script_name} failed (exit code {finished.returncode}). "
                         "Fix that error first; nothing was copied to outputs/final.")


def copy_into_final(source_path, destination_folder, new_name):
    """Copy one file into outputs/final under a short, clear name."""
    if not source_path.exists():
        raise SystemExit(f"STOP: expected output is missing: {source_path}")
    destination_folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, destination_folder / new_name)
    return new_name


def single_match(folder, pattern):
    """The one file in `folder` matching `pattern` (stops if there is none)."""
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise SystemExit(f"STOP: no file matching {pattern} in {folder}")
    return matches[0]


def number_or_dash(value):
    """'+0.45' for a number, '-' for NaN (for example: no coarse boundary in this video)."""
    if value != value:          # only NaN is not equal to itself
        return "-"
    return f"{value:+.2f}"


def rank_text(row):
    """'5 of 231', or 'below all 15' when every peak of the curve is higher."""
    if row["rank_among_peaks"] > row["number_of_peaks"]:
        return f"below all {row['number_of_peaks']}"
    return f"{row['rank_among_peaks']} of {row['number_of_peaks']}"


def write_csv(path, rows):
    """Write a list of dictionaries (all with the same keys) as a CSV file. Nothing is written for no rows."""
    if len(rows) == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def windows_documents_folder():
    """Windows folder Documents\\aer1515\\final as a Linux path, or None outside WSL."""
    try:
        windows_answer = subprocess.run(["cmd.exe", "/c", "echo %USERPROFILE%"],
                                        capture_output=True, text=True, timeout=10, cwd="/mnt/c")
        windows_home = windows_answer.stdout.strip()
        if not windows_home:
            return None
        conversion = subprocess.run(["wslpath", windows_home], capture_output=True, text=True, timeout=10)
        if not conversion.stdout.strip():
            return None
        windows_final_folder = Path(conversion.stdout.strip()) / "Documents" / "aer1515" / "final"
        if IS_FIRST_VIDEO:
            return windows_final_folder
        return windows_final_folder / VIDEO_ID
    except (FileNotFoundError, NotADirectoryError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# 1. Check that the embeddings exist
# ---------------------------------------------------------------------------

required_embeddings = []
for window_length in [4, 8, 16, 32, 64]:
    required_embeddings.append(OUTPUTS_DIRECTORY / "embeddings" / f"{VIDEO_ID}_M{window_length}_step4.npz")
for window_length in [1, 4, 8, 16, 32, 64]:
    required_embeddings.append(OUTPUTS_DIRECTORY / "embeddings" / f"{VIDEO_ID}_dinov2_M{window_length}_step4.npz")

missing_embeddings = [path.name for path in required_embeddings if not path.exists()]
if missing_embeddings:
    raise SystemExit("STOP: these embedding files are missing (see README: 'From scratch' for rgb-01-1, "
                     "'Another video' for any other video):\n  " + "\n  ".join(missing_embeddings))

start_clock = time.perf_counter()


# ---------------------------------------------------------------------------
# 2. Run every analysis
# ---------------------------------------------------------------------------

if IS_FIRST_VIDEO:
    # These two early scripts were written for rgb-01-1 only.
    run_script("compute_and_plot_surprise.py")
    run_script("compare_surprise_histories.py")
for feature_set_name in FEATURE_SETS:
    run_script("compare_encoder_windows.py", ["--features", feature_set_name])
    run_script("plot_encoder_window_figures.py", ["--features", feature_set_name])
run_script("evaluate_precision_recall.py")
run_script("analyze_peak_timing.py")
run_script("verify_coarse_boundary.py")

# Region (patch) results are optional: they need the region embeddings from the GPU step.
region_files = sorted((OUTPUTS_DIRECTORY / "embeddings").glob(f"{VIDEO_ID}_vjepa2_regions*_M*_step4.npz"))
have_region_results = len(region_files) > 0
if have_region_results:
    run_script("evaluate_patch_surprise.py")
else:
    print("\nNo region embeddings found: skipping evaluate_patch_surprise.py.")
run_script("analyze_each_boundary.py")
if arguments.with_videos:
    for feature_set_name in FEATURE_SETS:
        run_script("render_encoder_window_video.py", ["--features", feature_set_name])


# ---------------------------------------------------------------------------
# 3. Start clean (the final folder only ever contains copies)
# ---------------------------------------------------------------------------

# Only this video's figures/ and tables/ are removed; the results of other
# videos in outputs/final/ are left alone.
for old_folder in [FINAL_FIGURES, FINAL_TABLES]:
    if old_folder.exists():
        shutil.rmtree(old_folder)
FINAL_FIGURES.mkdir(parents=True)
FINAL_TABLES.mkdir(parents=True)


# ---------------------------------------------------------------------------
# 4. Copy the final figures under clear names
# ---------------------------------------------------------------------------

precision_recall_name = f"{VIDEO_ID}_precision_recall_W{HISTORY_LENGTH}"
timing_name = f"{VIDEO_ID}_peak_timing_W{HISTORY_LENGTH}"

# Boundaries and coarse segments of this video, as saved by compare_encoder_windows.py.
vjepa2_comparison = json.loads(
    (SOURCE_METRICS / f"{VIDEO_ID}_vjepa2_window_comparison_W{HISTORY_LENGTH}.json").read_text(encoding="utf-8")
)
coarse_boundary_times = vjepa2_comparison["coarse_boundary_times_seconds"]
coarse_segments = vjepa2_comparison["coarse_segments"]
number_of_action_boundaries = len(vjepa2_comparison["action_boundary_times_seconds"])
number_of_coarse_boundaries = len(coarse_boundary_times)

figure_list = []   # (file name, one-line description), in reading order
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{precision_recall_name}_average_precision.png",
                                    FINAL_FIGURES, "average_precision.png"),
                    "MAIN RESULT: average precision for action boundaries, every model / window / score vs random"))
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{precision_recall_name}_curves_1s.png",
                                    FINAL_FIGURES, "precision_recall_curves_1s.png"),
                    "Precision-recall curves behind the AP numbers (+-1 s)"))
for feature_set_name in FEATURE_SETS:
    comparison_name = f"{VIDEO_ID}_{feature_set_name}_window_comparison_W{HISTORY_LENGTH}"
    figure_list.append((copy_into_final(SOURCE_FIGURES / f"{comparison_name}_overview.png",
                                        FINAL_FIGURES, f"{feature_set_name}_window_overview.png"),
                        f"{feature_set_name}: surprise curves for every window M over the whole video, with task rows"))
    # One close-up per coarse boundary. The file names end in the boundary time, for example "_245s.png".
    for coarse_time in coarse_boundary_times:
        close_up_path = SOURCE_FIGURES / f"{comparison_name}_coarse_boundary_{coarse_time:.0f}s.png"
        if len(coarse_boundary_times) == 1:
            final_name = f"{feature_set_name}_coarse_boundary_closeup.png"
        else:
            final_name = f"{feature_set_name}_coarse_boundary_closeup_{coarse_time:.0f}s.png"
        figure_list.append((copy_into_final(close_up_path, FINAL_FIGURES, final_name),
                            f"{feature_set_name}: 40 s around the coarse boundary at {coarse_time:.1f} s (z-scores)"))
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{timing_name}_aligned_average.png",
                                    FINAL_FIGURES, "peak_timing_aligned_average.png"),
                    f"Scores averaged around the {number_of_action_boundaries} action boundaries: "
                    "do they rise early or late?"))
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{timing_name}_delay_sweep.png",
                                    FINAL_FIGURES, "peak_timing_delay_sweep.png"),
                    "AP after shifting all peaks by an assumed delay"))
each_boundary_name = f"{VIDEO_ID}_each_boundary_W{HISTORY_LENGTH}"
patch_name = f"{VIDEO_ID}_patch_surprise_W{HISTORY_LENGTH}"
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{each_boundary_name}.png",
                                    FINAL_FIGURES, "each_boundary_response.png"),
                    f"Response after each of the {number_of_action_boundaries} action boundaries, "
                    "for every curve (which are caught?)"))
if have_region_results:
    figure_list.append((copy_into_final(SOURCE_FIGURES / f"{patch_name}_average_precision.png",
                                        FINAL_FIGURES, "region_surprise_average_precision.png"),
                        "V-JEPA 2 surprise per image region vs whole image (AP)"))
    figure_list.append((copy_into_final(SOURCE_FIGURES / f"{patch_name}_region_maps.png",
                                        FINAL_FIGURES, "region_surprise_maps.png"),
                        "Where in the image the surprise is, after each action boundary"))
if IS_FIRST_VIDEO:
    figure_list.append((copy_into_final(SOURCE_FIGURES / f"{VIDEO_ID}_M64_step4_history_comparison.png",
                                        FINAL_FIGURES, "vjepa2_history_comparison.png"),
                        "vjepa2, M = 64: history length W = 16 ... 256"))
    figure_list.append((copy_into_final(single_match(SOURCE_FIGURES,
                                                     f"{VIDEO_ID}_M64_step4_history_comparison_coarse_boundary_*.png"),
                                        FINAL_FIGURES, "vjepa2_history_comparison_coarse_boundary.png"),
                        "vjepa2, M = 64: history lengths around the coarse boundary"))


# ---------------------------------------------------------------------------
# 5. Tables (CSV) from the saved metric files
# ---------------------------------------------------------------------------

# (a) Average precision: the CSV already exists.
copy_into_final(SOURCE_METRICS / f"{precision_recall_name}.csv", FINAL_TABLES, "average_precision.csv")
precision_recall = json.loads((SOURCE_METRICS / f"{precision_recall_name}.json").read_text(encoding="utf-8"))

# (b) Coarse-boundary check.
coarse_check = json.loads(
    (SOURCE_METRICS / f"{VIDEO_ID}_coarse_boundary_check_W{HISTORY_LENGTH}.json").read_text(encoding="utf-8")
)
write_csv(FINAL_TABLES / "coarse_boundary_check.csv", coarse_check["rows"])

# (c) Peak timing.
timing = json.loads((SOURCE_METRICS / f"{timing_name}.json").read_text(encoding="utf-8"))
write_csv(FINAL_TABLES / "peak_timing.csv", timing["results"])

# (d) Fixed-threshold F1 per window (the earlier, threshold-dependent numbers).
f1_rows = []
for feature_set_name in FEATURE_SETS:
    comparison = json.loads((SOURCE_METRICS / f"{VIDEO_ID}_{feature_set_name}_window_comparison_W{HISTORY_LENGTH}.json")
                            .read_text(encoding="utf-8"))
    for window_result in comparison["results_per_encoder_window"]:
        for tolerance_key in ["1s", "2s"]:
            metrics = window_result["action_boundaries"][tolerance_key]
            f1_rows.append({
                "feature_set": feature_set_name,
                "window_length": window_result["encoder_window_frames"],
                "tolerance": tolerance_key,
                "number_of_peaks": window_result["number_of_peaks_in_interval"],
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "random_f1_mean": round(metrics["random_f1_mean"], 4),
                "random_f1_std": round(metrics["random_f1_std"], 4),
            })
write_csv(FINAL_TABLES / "fixed_threshold_f1.csv", f1_rows)

# (e) Response after each action boundary (one row per boundary, one column per curve).
copy_into_final(SOURCE_METRICS / f"{each_boundary_name}.csv", FINAL_TABLES, "each_boundary_response.csv")
with (SOURCE_METRICS / f"{each_boundary_name}.csv").open(encoding="utf-8") as csv_file:
    each_boundary_rows = list(csv.reader(csv_file))
# Layout: header, one row per action boundary, "chance level" row, "boundaries caught" row.
each_boundary_header = each_boundary_rows[0]
each_boundary_curve_names = each_boundary_header[3:]
each_boundary_body = each_boundary_rows[1:-2]
each_boundary_chance = [float(value) for value in each_boundary_rows[-2][3:]]
each_boundary_caught_counts = [int(value) for value in each_boundary_rows[-1][3:]]

# (f) Region (patch) surprise, if available.
if have_region_results:
    copy_into_final(SOURCE_METRICS / f"{patch_name}.csv", FINAL_TABLES, "region_surprise.csv")
    patch_results = json.loads((SOURCE_METRICS / f"{patch_name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 6. summary.md: the key numbers in one place
# ---------------------------------------------------------------------------

def average_precision_of(feature_set_name, window_length, score_name, tolerance):
    for row in precision_recall["results"]:
        if (row["feature_set"] == feature_set_name and row["window_length"] == window_length
                and row["score"] == score_name and abs(row["tolerance_seconds"] - tolerance) < 1e-9):
            return row["average_precision"]
    return float("nan")


window_lengths_by_feature = {}
for row in precision_recall["results"]:
    window_lengths_by_feature.setdefault(row["feature_set"], [])
    if row["window_length"] not in window_lengths_by_feature[row["feature_set"]]:
        window_lengths_by_feature[row["feature_set"]].append(row["window_length"])

lines = []
lines.append(f"# Final results: {VIDEO_ID}")
lines.append("")
coarse_boundary_word = "coarse boundary" if number_of_coarse_boundaries == 1 else "coarse boundaries"
lines.append(f"Generated by `scripts/make_final_results.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
             f"One video, {precision_recall['number_of_action_boundaries']} action boundaries, "
             f"{number_of_coarse_boundaries} {coarse_boundary_word}, history W = {HISTORY_LENGTH} (~16 s). "
             "Label timing is provisional.")
lines.append("")
lines.append("## 1. Average precision for action boundaries (main result)")
lines.append("")
lines.append("Higher is better. Peaks are ranked by height, so no threshold is chosen.")
lines.append("")
lines.append("| model | M | surprise ±1 s | cosine change ±1 s | surprise ±2 s | cosine change ±2 s |")
lines.append("|---|---|---|---|---|---|")
for feature_set_name in FEATURE_SETS:
    for window_length in window_lengths_by_feature.get(feature_set_name, []):
        values = [average_precision_of(feature_set_name, window_length, score, tolerance)
                  for tolerance in [1.0, 2.0] for score in ["surprise", "cosine change"]]
        lines.append(f"| {feature_set_name} | {window_length} | {values[0]:.3f} | {values[1]:.3f} | "
                     f"{values[2]:.3f} | {values[3]:.3f} |")
random_baseline = precision_recall["random_baseline"]
lines.append(f"| random peaks | - | {random_baseline['1s']['average_precision_mean']:.3f} "
             f"± {random_baseline['1s']['average_precision_std']:.3f} | | "
             f"{random_baseline['2s']['average_precision_mean']:.3f} "
             f"± {random_baseline['2s']['average_precision_std']:.3f} | |")
lines.append("")

lines.append("## 2. Coarse boundary check")
lines.append("")
if number_of_coarse_boundaries == 0:
    lines.append("This video has no coarse boundary inside the evaluation interval.")
    lines.append("")
else:
    lines.append("Height = highest z-score within ±2 s of the coarse boundary. "
                 "'Picked up' = height above 2.0. 'Random as high' = share of random moments at least as high.")
    lines.append("")

    # First a short overview: one line per coarse boundary.
    lines.append("| coarse boundary | change | curves with a strong peak (z > 2) | surprise curves with a strong peak |")
    lines.append("|---|---|---|---|")
    for coarse_time in coarse_boundary_times:
        label_before = next(segment["label"] for segment in coarse_segments
                            if abs(segment["end_seconds"] - coarse_time) < 1e-6)
        label_after = next(segment["label"] for segment in coarse_segments
                           if abs(segment["start_seconds"] - coarse_time) < 1e-6)
        rows_here = [row for row in coarse_check["rows"] if abs(row["coarse_boundary_seconds"] - coarse_time) < 1e-6]
        picked_up_rows = [row for row in rows_here if row["coarse_highest_z_within_2s"] > 2.0]
        surprise_rows = [row for row in rows_here if row["score"] == "surprise"]
        surprise_picked_up_rows = [row for row in picked_up_rows if row["score"] == "surprise"]
        lines.append(f"| {coarse_time:.2f} s | {label_before.replace('_', ' ')} → {label_after.replace('_', ' ')} | "
                     f"{len(picked_up_rows)} of {len(rows_here)} | "
                     f"{len(surprise_picked_up_rows)} of {len(surprise_rows)} |")
    lines.append("")

    # Then every curve at every coarse boundary.
    lines.append("| coarse boundary | model | M | score | height | picked up | rank among peaks | random as high | "
                 "action boundaries (mean height) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in coarse_check["rows"]:
        picked_up_text = "yes" if row["coarse_highest_z_within_2s"] > 2.0 else "no"
        lines.append(f"| {row['coarse_boundary_seconds']:.2f} s | {row['feature_set']} | {row['window_length']} | "
                     f"{row['score']} | {row['coarse_highest_z_within_2s']:+.2f} | {picked_up_text} | "
                     f"{rank_text(row)} | "
                     f"{100 * row['share_of_random_moments_at_least_as_high']:.0f}% | "
                     f"{row['action_boundaries_mean_highest_z_within_2s']:+.2f} |")
    lines.append("")

lines.append("## 3. Peak timing")
lines.append("")
lines.append("Best delay > 0 means peaks come AFTER the annotated boundary. "
             f"'Aligned peak' = where the score, averaged around the {number_of_action_boundaries} "
             "action boundaries, is highest.")
lines.append("")
lines.append("| model | M | score | AP ±1 s (no shift) | best delay | AP at best delay | aligned peak | beyond chance |")
lines.append("|---|---|---|---|---|---|---|---|")
for row in timing["results"]:
    lines.append(f"| {row['feature_set']} | {row['window_length']} | {row['score']} | "
                 f"{row['average_precision_no_delay']:.3f} | {row['best_delay_seconds']:+.2f} s | "
                 f"{row['average_precision_best_delay']:.3f} | {row['aligned_peak_time_seconds']:+.2f} s | "
                 f"{'yes' if row.get('aligned_peak_above_chance') else 'no'} |")
random_peaks = timing["random_peaks"]
lines.append(f"| random peaks | - | - | {random_peaks['average_precision_no_delay_mean']:.3f} | - | "
             f"{random_peaks['average_precision_best_delay_mean']:.3f} | - | - |")
lines.append("")

lines.append("## 4. Each action boundary")
lines.append("")
lines.append("Response = highest z-score in the 4 s after the boundary. A curve 'catches' a boundary when the "
             "response is above 95% of its responses after random moments away from boundaries. "
             f"About {0.05 * len(each_boundary_body):.1f} of {len(each_boundary_body)} boundaries per curve "
             "are expected to be caught by luck.")
lines.append("")
lines.append("| time | boundary | caught by | best curve (response) |")
lines.append("|---|---|---|---|")
for row in each_boundary_body:
    values = [float(value) for value in row[3:]]
    caught_count = sum(1 for value, chance in zip(values, each_boundary_chance) if value > chance)
    best_index = max(range(len(values)), key=lambda index: values[index])
    coarse_text = " (coarse)" if row[2] == "True" else ""
    lines.append(f"| {float(row[0]):.1f} s | {row[1]}{coarse_text} | {caught_count} of {len(values)} curves | "
                 f"{each_boundary_curve_names[best_index]} ({values[best_index]:+.1f}) |")
lines.append("")
lines.append(f"Boundaries caught per curve (out of {len(each_boundary_body)}), best 10:")
lines.append("")
ranked_curves = sorted(range(len(each_boundary_curve_names)),
                       key=lambda index: -each_boundary_caught_counts[index])
for curve_index in ranked_curves[:10]:
    lines.append(f"- {each_boundary_caught_counts[curve_index]}: {each_boundary_curve_names[curve_index]}")
lines.append("")

if have_region_results:
    lines.append("## 5. Surprise per image region (V-JEPA 2)")
    lines.append("")
    lines.append("Surprise computed for each of 64 image regions separately, then combined. "
                 "If averaging the whole image hides small changes, the region versions should do better. "
                 "The coarse boundary height is the average over this video's coarse boundaries.")
    lines.append("")
    lines.append("| M | variant | AP ±1 s | AP ±2 s | AP ±1 s after best delay | best delay | "
                 "mean response after action boundaries | coarse boundary height |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in patch_results["results"]:
        lines.append(f"| {row['window_length']} | {row['variant']} | {row['average_precision_1s']:.3f} | "
                     f"{row['average_precision_2s']:.3f} | {row['average_precision_1s_best_delay']:.3f} | "
                     f"{row['best_delay_seconds']:+.2f} s | {row['mean_response_after_action_boundaries']:+.2f} | "
                     f"{number_or_dash(row['coarse_boundary_height'])} |")
    random_patch = patch_results["random_peaks"]
    lines.append(f"| - | random peaks | {random_patch['average_precision_1s']['mean']:.3f} | "
                 f"{random_patch['average_precision_2s']['mean']:.3f} | "
                 f"{random_patch['average_precision_1s_best_delay']['mean']:.3f} | - | - | - |")
    lines.append("")

lines.append("## Figures (in reading order)")
lines.append("")
for file_name, description in figure_list:
    lines.append(f"- `figures/{file_name}`: {description}")
lines.append("")
lines.append("## Tables")
lines.append("")
lines.append(f"- `tables/average_precision.csv`: every AP, best F1 and F1 at {number_of_action_boundaries} peaks")
if number_of_coarse_boundaries > 0:
    lines.append("- `tables/coarse_boundary_check.csv`: section 2 in full")
lines.append("- `tables/peak_timing.csv`: section 3 in full")
lines.append("- `tables/fixed_threshold_f1.csv`: F1 with the earlier fixed threshold (mean + 0.5 std)")
lines.append("- `tables/each_boundary_response.csv`: section 4 in full (every curve, every boundary)")
if have_region_results:
    lines.append("- `tables/region_surprise.csv`: section 5")
lines.append("")
lines.append("Review videos are not in this folder (too large for GitHub); they are in "
             f"`outputs/videos/window_comparison/` (file names start with `{VIDEO_ID}`).")

(FINAL_DIRECTORY / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Report, and copy to Windows for easy viewing
# ---------------------------------------------------------------------------

print("\n" + "=" * 78)
print(f"Final results of {VIDEO_ID} written to {FINAL_DIRECTORY}")
print("   summary.md")
for folder in [FINAL_FIGURES, FINAL_TABLES]:
    for path in sorted(folder.iterdir()):
        print("  ", path.relative_to(FINAL_DIRECTORY))

windows_folder = windows_documents_folder()
if windows_folder is not None:
    try:
        # Replace this video's figures and tables in the Windows copy as well.
        for folder in [FINAL_FIGURES, FINAL_TABLES]:
            shutil.copytree(folder, windows_folder / folder.name, dirs_exist_ok=True)
        shutil.copyfile(FINAL_DIRECTORY / "summary.md", windows_folder / "summary.md")
        print(f"Windows copy (open this one): {windows_folder}")
    except OSError as copy_error:
        print(f"Note: could not copy to Windows: {copy_error}")

print(f"Total time: {(time.perf_counter() - start_clock) / 60:.1f} minutes")
print("PASS: final results recreated.")
