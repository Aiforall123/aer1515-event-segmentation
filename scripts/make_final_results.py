"""
Recreate every final figure and table with ONE command, and collect them in
outputs/final/ (the only part of outputs/ that goes to GitHub).

It needs the saved embeddings (no GPU, no model download):
    outputs/embeddings/rgb-01-1_M{4,8,16,32,64}_step4.npz          (V-JEPA 2)
    outputs/embeddings/rgb-01-1_dinov2_M{1,4,8,16,32,64}_step4.npz  (DINOv2)

Steps it runs (each is a normal script you can also run on its own):
    1. compute_and_plot_surprise.py          first V-JEPA 2 curve (M = 64, W = 64)
    2. compare_surprise_histories.py         history length W = 16 ... 256
    3. compare_encoder_windows.py            window length M, for V-JEPA 2 and DINOv2
    4. plot_encoder_window_figures.py        overview and coarse-boundary figures
    5. evaluate_precision_recall.py          average precision (main result)
    6. analyze_peak_timing.py                are peaks early or late?
    7. verify_coarse_boundary.py             is the coarse boundary picked up?
   (8. render_encoder_window_video.py        only with --with-videos, ~6 min each)

Result:
    outputs/final/
        summary.md     key numbers in tables, and the list of figures
        figures/       the figures for the report
        tables/        the numbers as CSV files (open in Excel)

Under WSL, outputs/final/ is also copied to the Windows folder
Documents\\aer1515\\final, where Windows apps can open the files.

Run from the project folder:
    python -I scripts/make_final_results.py
    python -I scripts/make_final_results.py --with-videos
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

SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = SCRIPTS_DIRECTORY.parent
VIDEO_ID = "rgb-01-1"
HISTORY_LENGTH = 64

OUTPUTS_DIRECTORY = PROJECT_DIRECTORY / "outputs"
SOURCE_FIGURES = OUTPUTS_DIRECTORY / "figures"
SOURCE_METRICS = OUTPUTS_DIRECTORY / "metrics"
FINAL_DIRECTORY = OUTPUTS_DIRECTORY / "final"
FINAL_FIGURES = FINAL_DIRECTORY / "figures"
FINAL_TABLES = FINAL_DIRECTORY / "tables"

FEATURE_SETS = ["vjepa2", "dinov2"]

argument_parser = argparse.ArgumentParser(description="Recreate all final figures and tables.")
argument_parser.add_argument("--with-videos", action="store_true",
                             help="also render the two review videos (about 6 minutes each)")
arguments = argument_parser.parse_args()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def run_script(script_name, extra_arguments=None):
    """Run one of our scripts with the same Python, in isolated mode (-I)."""
    if extra_arguments is None:
        extra_arguments = []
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


def write_csv(path, rows):
    """Write a list of dictionaries (all with the same keys) as a CSV file."""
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
        return Path(conversion.stdout.strip()) / "Documents" / "aer1515" / "final"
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
    raise SystemExit("STOP: these embedding files are missing (see README, 'From scratch'):\n  "
                     + "\n  ".join(missing_embeddings))

start_clock = time.perf_counter()


# ---------------------------------------------------------------------------
# 2. Run every analysis
# ---------------------------------------------------------------------------

run_script("compute_and_plot_surprise.py")
run_script("compare_surprise_histories.py")
for feature_set_name in FEATURE_SETS:
    run_script("compare_encoder_windows.py", ["--features", feature_set_name])
    run_script("plot_encoder_window_figures.py", ["--features", feature_set_name])
run_script("evaluate_precision_recall.py")
run_script("analyze_peak_timing.py")
run_script("verify_coarse_boundary.py")
if arguments.with_videos:
    for feature_set_name in FEATURE_SETS:
        run_script("render_encoder_window_video.py", ["--features", feature_set_name])


# ---------------------------------------------------------------------------
# 3. Start a clean outputs/final folder (it only ever contains copies)
# ---------------------------------------------------------------------------

if FINAL_DIRECTORY.exists():
    assert FINAL_DIRECTORY.name == "final" and FINAL_DIRECTORY.parent == OUTPUTS_DIRECTORY
    shutil.rmtree(FINAL_DIRECTORY)
FINAL_FIGURES.mkdir(parents=True)
FINAL_TABLES.mkdir(parents=True)


# ---------------------------------------------------------------------------
# 4. Copy the final figures under clear names
# ---------------------------------------------------------------------------

precision_recall_name = f"{VIDEO_ID}_precision_recall_W{HISTORY_LENGTH}"
timing_name = f"{VIDEO_ID}_peak_timing_W{HISTORY_LENGTH}"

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
    figure_list.append((copy_into_final(single_match(SOURCE_FIGURES, f"{comparison_name}_coarse_boundary_*s.png"),
                                        FINAL_FIGURES, f"{feature_set_name}_coarse_boundary_closeup.png"),
                        f"{feature_set_name}: 40 s around the coarse boundary (z-scores)"))
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{timing_name}_aligned_average.png",
                                    FINAL_FIGURES, "peak_timing_aligned_average.png"),
                    "Scores averaged around the 12 action boundaries: do they rise early or late?"))
figure_list.append((copy_into_final(SOURCE_FIGURES / f"{timing_name}_delay_sweep.png",
                                    FINAL_FIGURES, "peak_timing_delay_sweep.png"),
                    "AP after shifting all peaks by an assumed delay"))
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
lines.append(f"Generated by `scripts/make_final_results.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
             f"One video, {precision_recall['number_of_action_boundaries']} action boundaries, "
             f"1 coarse boundary, history W = {HISTORY_LENGTH} (~16 s). Label timing is provisional.")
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
lines.append("Height = highest z-score within ±2 s of the coarse boundary. "
             "'Picked up' = height above 2.0. 'Random as high' = share of random moments at least as high.")
lines.append("")
lines.append("| model | M | score | height | picked up | rank among peaks | random as high | action boundaries (mean height) |")
lines.append("|---|---|---|---|---|---|---|---|")
for row in coarse_check["rows"]:
    picked_up_text = "yes" if row["coarse_highest_z_within_2s"] > 2.0 else "no"
    lines.append(f"| {row['feature_set']} | {row['window_length']} | {row['score']} | "
                 f"{row['coarse_highest_z_within_2s']:+.2f} | {picked_up_text} | "
                 f"{row['rank_among_peaks']} of {row['number_of_peaks']} | "
                 f"{100 * row['share_of_random_moments_at_least_as_high']:.0f}% | "
                 f"{row['action_boundaries_mean_highest_z_within_2s']:+.2f} |")
lines.append("")

lines.append("## 3. Peak timing")
lines.append("")
lines.append("Best delay > 0 means peaks come AFTER the annotated boundary. "
             "'Aligned peak' = where the score, averaged around the 12 boundaries, is highest.")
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

lines.append("## Figures (in reading order)")
lines.append("")
for file_name, description in figure_list:
    lines.append(f"- `figures/{file_name}`: {description}")
lines.append("")
lines.append("## Tables")
lines.append("")
lines.append("- `tables/average_precision.csv`: every AP, best F1 and F1 at 12 peaks")
lines.append("- `tables/coarse_boundary_check.csv`: section 2 in full")
lines.append("- `tables/peak_timing.csv`: section 3 in full")
lines.append("- `tables/fixed_threshold_f1.csv`: F1 with the earlier fixed threshold (mean + 0.5 std)")
lines.append("")
lines.append("Review videos are not in this folder (too large for GitHub); they are in "
             "`outputs/videos/window_comparison/`.")

(FINAL_DIRECTORY / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Report, and copy to Windows for easy viewing
# ---------------------------------------------------------------------------

print("\n" + "=" * 78)
print(f"Final results written to {FINAL_DIRECTORY}")
for path in sorted(FINAL_DIRECTORY.rglob("*")):
    if path.is_file():
        print("  ", path.relative_to(FINAL_DIRECTORY))

windows_folder = windows_documents_folder()
if windows_folder is not None:
    try:
        shutil.copytree(FINAL_DIRECTORY, windows_folder, dirs_exist_ok=True)
        print(f"Windows copy (open this one): {windows_folder}")
    except OSError as copy_error:
        print(f"Note: could not copy to Windows: {copy_error}")

print(f"Total time: {(time.perf_counter() - start_clock) / 60:.1f} minutes")
print("PASS: final results recreated.")
