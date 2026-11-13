"""
Synchronized review video for the window-length experiment
(V-JEPA 2 or DINOv2 features).

    LEFT  : the 50 Salads video, the current ACTION and COARSE annotation,
            a red "COARSE BOUNDARY" tag within 3 s of a coarse boundary,
            and one box per window length M showing its latest score.
            A box lights up for 1 s after a STRONG peak on that curve.

    RIGHT, top (drawn once):
            coarse annotation bar, action annotations (one row per task),
            and one surprise curve per window length over the whole video.

    RIGHT, bottom (redrawn every frame):
            a moving 40-second close-up of all curves, stacked.

All curves are shown as z-scores: how many standard deviations a value is
above that curve's own average. This makes curves from different window
lengths (and different models) directly comparable.

Strong peaks
------------
Only peaks above z = 2.0 (two standard deviations above average) are shown
as dots and light up the boxes. The earlier version used mean + 0.5 std,
which gave 60-100 "peaks" per curve, so boxes lit up almost everywhere,
including at the coarse boundary, even though the curves are ordinary there
(see verify_coarse_boundary.py). Change it with --peak-threshold.

Each curve title also shows "coarse boundary: z = ...", the highest value
within +-2 s of the coarse boundary, so you can check it directly.

No GPU is needed. Run first:
    python -I scripts/compare_encoder_windows.py --features vjepa2
    python -I scripts/compare_encoder_windows.py --features dinov2

Then (about 6 minutes each):
    python -I scripts/render_encoder_window_video.py --features vjepa2
    python -I scripts/render_encoder_window_video.py --features dinov2

Short preview around the coarse boundary:
    python -I scripts/render_encoder_window_video.py --features vjepa2 --start-seconds 225 --duration-seconds 40

Videos are saved in outputs/videos/window_comparison/ and, under WSL, also
copied to the Windows folder Videos\\aer1515\\window_comparison.
"""

from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")          # draw figures into memory, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from tqdm import tqdm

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

VIDEO_PATH = PROJECT_DIRECTORY / "data" / "raw" / f"{VIDEO_ID}.avi"
VIDEO_OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "videos" / "window_comparison"
PRECISION_RECALL_PATH = (
    PROJECT_DIRECTORY / "outputs" / "metrics" / f"{VIDEO_ID}_precision_recall_W{HISTORY_LENGTH}.json"
)

# Output video: 1920 x 1080 pixels, 15 frames per second.
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080
OUTPUT_FRAMES_PER_SECOND = 15

# Page layout in pixels.
LEFT_COLUMN_WIDTH = 700                                  # video and text
RIGHT_COLUMN_WIDTH = OUTPUT_WIDTH - LEFT_COLUMN_WIDTH    # 1220: figures
MAIN_FIGURE_HEIGHT = 810                                 # static figure
CLOSE_UP_FIGURE_HEIGHT = OUTPUT_HEIGHT - MAIN_FIGURE_HEIGHT   # 270: moving close-up
FIGURE_DOTS_PER_INCH = 100

# Every plot on the right starts and ends at the same pixel columns,
# so the close-up lines up with the plots above it.
PLOT_LEFT_PIXELS = 190
PLOT_WIDTH_PIXELS = RIGHT_COLUMN_WIDTH - PLOT_LEFT_PIXELS - 20   # 1010

# Where the original 640 x 480 video goes in the left column.
VIDEO_LEFT = 24
VIDEO_TOP = 130

# Peaks: at least 1 s apart (4 embeddings of 0.25 s).
MINIMUM_PEAK_DISTANCE_IN_EMBEDDINGS = 4

# The coarse-boundary check looks +-2 s around the boundary;
# the red tag on the left is shown within +-3 s.
COARSE_CHECK_HALF_WIDTH_SECONDS = 2.0
COARSE_TAG_HALF_WIDTH_SECONDS = 3.0

# Close-up settings.
CLOSE_UP_HALF_WIDTH_SECONDS = 20.0
CLOSE_UP_ROW_SPACING = 3.5        # vertical distance between stacked curves
CLOSE_UP_Z_SCALE = 0.6            # z-scores are shrunk so rows rarely overlap

# A box stays lit for this many seconds AFTER a strong peak.
# (Scores only use past frames, so a peak cannot be shown before it happens.)
PEAK_BOX_SECONDS = 1.0

# Fonts shipped with matplotlib, so nothing extra has to be installed.
FONT_DIRECTORY = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
REGULAR_FONT_PATH = str(FONT_DIRECTORY / "DejaVuSans.ttf")
BOLD_FONT_PATH = str(FONT_DIRECTORY / "DejaVuSans-Bold.ttf")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def add_axes_in_pixels(figure, figure_width, figure_height, left, top, width, height):
    """
    Add an axis using pixel positions measured from the TOP-LEFT corner.
    (Matplotlib itself measures from the bottom-left, as fractions of the figure.)
    """
    return figure.add_axes([
        left / figure_width,
        1 - (top + height) / figure_height,
        width / figure_width,
        height / figure_height,
    ])


def figure_to_rgb_array(figure):
    """Render a matplotlib figure and return it as an RGB array (height, width, 3)."""
    figure.canvas.draw()
    rgba_pixels = np.asarray(figure.canvas.buffer_rgba())     # (height, width, 4)
    return rgba_pixels[:, :, :3].copy()                        # (height, width, 3)


def color_to_rgb_integers(color):
    """'tab:blue' -> (31, 119, 180), for drawing with PIL and OpenCV."""
    red, green, blue = matplotlib.colors.to_rgb(color)        # floats from 0 to 1
    return (int(red * 255), int(green * 255), int(blue * 255))


def label_at_time(segments, time_in_seconds):
    """Return the label of the segment that contains this time."""
    for segment in segments:
        if segment["start_seconds"] <= time_in_seconds < segment["end_seconds"]:
            return segment["label"]
    return "unlabelled"


def find_windows_videos_folder():
    """
    When running inside WSL, return the Windows folder
        C:\\Users\\<your name>\\Videos\\aer1515\\window_comparison
    written as a Linux path (/mnt/c/Users/<your name>/Videos/...).

    Why: Windows video apps often refuse to open files stored inside WSL
    ("you don't have permission to view this file"), but they open files in
    normal Windows folders without problems.

    Returns None when not running inside WSL.
    """
    try:
        # Ask Windows for the user's home folder, e.g. C:\Users\moham.
        # cwd="/mnt/c" avoids a warning from cmd.exe about WSL paths.
        windows_answer = subprocess.run(
            ["cmd.exe", "/c", "echo %USERPROFILE%"],
            capture_output=True, text=True, timeout=10, cwd="/mnt/c",
        )
        windows_home = windows_answer.stdout.strip()
        if not windows_home:
            return None

        # Convert C:\Users\moham into /mnt/c/Users/moham.
        conversion = subprocess.run(
            ["wslpath", windows_home], capture_output=True, text=True, timeout=10,
        )
        linux_path_of_windows_home = conversion.stdout.strip()
        if not linux_path_of_windows_home:
            return None
    except (FileNotFoundError, NotADirectoryError, subprocess.TimeoutExpired):
        return None

    return Path(linux_path_of_windows_home) / "Videos" / "aer1515" / "window_comparison"


def vertical_pixel_range(axis, figure_height):
    """Top and bottom pixel rows of an axis, counted from the top of the figure."""
    bounding_box = axis.get_window_extent()
    top_row = int(round(figure_height - bounding_box.y1))
    bottom_row = int(round(figure_height - bounding_box.y0))
    return top_row, bottom_row


# ---------------------------------------------------------------------------
# 1. Command-line options and saved results
# ---------------------------------------------------------------------------

argument_parser = argparse.ArgumentParser(description="Render the window-length review video.")
argument_parser.add_argument("--features", default="vjepa2",
                             help="vjepa2 or dinov2 (default: vjepa2)")
argument_parser.add_argument("--start-seconds", type=float, default=0.0,
                             help="where the output video starts (default 0)")
argument_parser.add_argument("--duration-seconds", type=float, default=None,
                             help="how long the output video is (default: until the end)")
argument_parser.add_argument("--peak-threshold", type=float, default=2.0,
                             help="strong peak = z-score above this value (default 2.0)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()
STRONG_PEAK_Z = arguments.peak_threshold

RESULT_NAME = f"{VIDEO_ID}_{arguments.features}_window_comparison_W{HISTORY_LENGTH}"
results = helpers.load_comparison_results(PROJECT_DIRECTORY, RESULT_NAME)
feature_name = results["feature_set_display_name"]
window_meaning = results["window_meaning"]

timestamps = results["timestamps"]                           # (1543,)
encoder_window_lengths = results["encoder_window_lengths"]   # (number of windows,), e.g. (5,)
z_scores = helpers.compute_z_scores(results)                 # (number of windows, 1543)

action_segments = results["action_segments"]
coarse_segments = results["coarse_segments"]
action_boundary_times = results["action_boundary_times"]
coarse_boundary_times = results["coarse_boundary_times"]
evaluation_interval = results["evaluation_interval"]

number_of_curves = len(encoder_window_lengths)
curve_colors = [helpers.color_for_window(length) for length in encoder_window_lengths]
curve_colors_rgb = [color_to_rgb_integers(color) for color in curve_colors]


# ---------------------------------------------------------------------------
# 2. Strong peaks and the coarse-boundary check, for every curve
# ---------------------------------------------------------------------------

is_strong_peak = np.zeros(z_scores.shape, dtype=bool)        # (number of windows, 1543)
strong_peak_times_per_curve = []                             # list of arrays, one per curve
coarse_height_per_curve = []                                 # highest z within +-2 s of the coarse boundary

print(f"{feature_name}: strong peak = z above {STRONG_PEAK_Z:.1f}")
for curve_index in range(number_of_curves):
    curve_z = z_scores[curve_index]                                            # (1543,)
    # find_peaks cannot handle NaN, so the warm-up NaNs become -infinity (never peaks).
    curve_for_search = np.where(np.isfinite(curve_z), curve_z, -np.inf)
    peak_indices, _ = find_peaks(curve_for_search, height=STRONG_PEAK_Z,
                                 distance=MINIMUM_PEAK_DISTANCE_IN_EMBEDDINGS)
    is_strong_peak[curve_index, peak_indices] = True
    strong_peak_times_per_curve.append(timestamps[peak_indices])

    coarse_heights = []
    for coarse_time in coarse_boundary_times:
        near_boundary = np.abs(timestamps - coarse_time) <= COARSE_CHECK_HALF_WIDTH_SECONDS   # (1543,)
        coarse_heights.append(float(np.nanmax(curve_z[near_boundary])))
    coarse_height_per_curve.append(coarse_heights)

    strong_near_coarse = 0
    for coarse_time in coarse_boundary_times:
        strong_near_coarse += int(np.sum(np.abs(timestamps[peak_indices] - coarse_time)
                                         <= COARSE_CHECK_HALF_WIDTH_SECONDS))
    heights_text = ", ".join(f"{height:+.2f}" for height in coarse_heights)
    print(f"  M={int(encoder_window_lengths[curve_index]):2d}: {len(peak_indices):3d} strong peaks | "
          f"coarse boundary: highest z within +-2 s = {heights_text}, "
          f"strong peaks within +-2 s = {strong_near_coarse}")

# Optional: AP from evaluate_precision_recall.py, shown in each curve title.
average_precision_lookup = {}
random_average_precision = None
if PRECISION_RECALL_PATH.exists():
    precision_recall_summary = json.loads(PRECISION_RECALL_PATH.read_text(encoding="utf-8"))
    for row in precision_recall_summary["results"]:
        if (row["feature_set"] == arguments.features and row["score"] == "surprise"
                and abs(row["tolerance_seconds"] - 1.0) < 1e-9):
            average_precision_lookup[int(row["window_length"])] = row["average_precision"]
    random_average_precision = precision_recall_summary["random_baseline"]["1s"]["average_precision_mean"]


# ---------------------------------------------------------------------------
# 3. Open the video: frame rate, duration and the requested interval
# ---------------------------------------------------------------------------

if not VIDEO_PATH.exists():
    raise SystemExit(f"STOP: missing video {VIDEO_PATH}")

video_reader = cv2.VideoCapture(str(VIDEO_PATH))
if not video_reader.isOpened():
    raise SystemExit(f"STOP: could not open {VIDEO_PATH}")

source_frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)        # 30.0
reported_frame_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
video_duration_seconds = reported_frame_count / source_frames_per_second

start_seconds = max(0.0, arguments.start_seconds)
if arguments.duration_seconds is None:
    end_seconds = video_duration_seconds
else:
    end_seconds = min(video_duration_seconds, start_seconds + arguments.duration_seconds)

# Small margin so we never ask for a frame past the decodable end.
end_seconds = min(end_seconds, (reported_frame_count - 2) / source_frames_per_second)
number_of_output_frames = int(np.floor((end_seconds - start_seconds) * OUTPUT_FRAMES_PER_SECOND))
if number_of_output_frames <= 0:
    raise SystemExit("STOP: the requested interval is empty.")


# ---------------------------------------------------------------------------
# 4. Static figure (drawn ONCE): coarse bar, task rows, one full curve per window
# ---------------------------------------------------------------------------

main_figure = plt.figure(
    figsize=(RIGHT_COLUMN_WIDTH / FIGURE_DOTS_PER_INCH, MAIN_FIGURE_HEIGHT / FIGURE_DOTS_PER_INCH),
    dpi=FIGURE_DOTS_PER_INCH, facecolor="white",
)
main_figure.text(
    (PLOT_LEFT_PIXELS + PLOT_WIDTH_PIXELS / 2) / RIGHT_COLUMN_WIDTH, 1 - 22 / MAIN_FIGURE_HEIGHT,
    f"{feature_name} | surprise as z-score | history W = {HISTORY_LENGTH} (~16 s)",
    ha="center", va="center", fontsize=14,
)

# Coarse bar.
coarse_axis = add_axes_in_pixels(main_figure, RIGHT_COLUMN_WIDTH, MAIN_FIGURE_HEIGHT,
                                 PLOT_LEFT_PIXELS, 62, PLOT_WIDTH_PIXELS, 40)
helpers.draw_coarse_bar(coarse_axis, coarse_segments, minimum_seconds_for_text=15, font_size=8)
helpers.draw_annotated_boundaries(coarse_axis, [], coarse_boundary_times)
coarse_axis.set_title("Coarse annotations", loc="left", fontsize=10, pad=3)

# Action annotations: one row per task.
action_axis = add_axes_in_pixels(main_figure, RIGHT_COLUMN_WIDTH, MAIN_FIGURE_HEIGHT,
                                 PLOT_LEFT_PIXELS, 128, PLOT_WIDTH_PIXELS, 170)
helpers.draw_action_rows(action_axis, action_segments, font_size=7.5)
helpers.draw_annotated_boundaries(action_axis, [], coarse_boundary_times)
action_axis.set_title("Action annotations (one row per task)", loc="left", fontsize=10, pad=3)

# One full-length z-score curve per window, all with the same y-scale.
lowest_z = np.nanmin(z_scores)
highest_z = np.nanmax(z_scores)
shared_y_limits = (min(-2.0, lowest_z - 0.2), max(STRONG_PEAK_Z + 1.0, highest_z * 1.08))

# The curves share the space between pixel rows 330 and 790,
# so 5 curves (V-JEPA 2) or 6 curves (DINOv2) both fit.
first_curve_top = 330
curve_gap = 28                                            # room for each curve's title
space_per_curve = (790 - first_curve_top) / number_of_curves
curve_height = int(space_per_curve - curve_gap)           # 64 pixels for 5 curves, 48 for 6

curve_axes = []
for curve_index in range(number_of_curves):
    window_frames = int(encoder_window_lengths[curve_index])
    curve_z = z_scores[curve_index]                       # (1543,)
    curve_peaks = is_strong_peak[curve_index]             # (1543,) True/False

    curve_axis = add_axes_in_pixels(
        main_figure, RIGHT_COLUMN_WIDTH, MAIN_FIGURE_HEIGHT,
        PLOT_LEFT_PIXELS, int(first_curve_top + curve_index * space_per_curve),
        PLOT_WIDTH_PIXELS, curve_height,
    )
    helpers.shade_not_evaluated(curve_axis, evaluation_interval, 0.0, video_duration_seconds)
    helpers.draw_annotated_boundaries(curve_axis, action_boundary_times, coarse_boundary_times)

    curve_axis.axhline(0.0, color="black", linewidth=0.4, alpha=0.4)                  # the average
    curve_axis.axhline(STRONG_PEAK_Z, color=curve_colors[curve_index], linestyle="--", linewidth=0.7)
    curve_axis.plot(timestamps, curve_z, color=curve_colors[curve_index], linewidth=0.8)
    curve_axis.plot(timestamps[curve_peaks], curve_z[curve_peaks], "o",
                    color=curve_colors[curve_index], markersize=3)

    title_parts = [helpers.window_description(window_frames)]
    if window_frames in average_precision_lookup:
        title_parts.append(f"AP@1s {average_precision_lookup[window_frames]:.2f} "
                           f"(random {random_average_precision:.2f})")
    coarse_heights_text = ", ".join(f"{height:+.1f}" for height in coarse_height_per_curve[curve_index])
    title_parts.append(f"coarse boundary: z = {coarse_heights_text}")
    curve_axis.set_title("   |   ".join(title_parts), loc="left", fontsize=8.5, pad=3)

    curve_axis.set_ylim(*shared_y_limits)
    curve_axis.tick_params(labelsize=7)
    curve_axis.set_ylabel("z", fontsize=8)
    if curve_index < number_of_curves - 1:
        curve_axis.tick_params(labelbottom=False)
    curve_axes.append(curve_axis)

curve_axes[-1].set_xlabel("Nominal video time (seconds)", fontsize=8, labelpad=1)

for axis in [coarse_axis, action_axis] + curve_axes:
    axis.set_xlim(0, video_duration_seconds)
for axis in [coarse_axis, action_axis]:
    axis.tick_params(labelbottom=False)

main_figure_rgb = figure_to_rgb_array(main_figure)          # (810, 1220, 3)
assert main_figure_rgb.shape == (MAIN_FIGURE_HEIGHT, RIGHT_COLUMN_WIDTH, 3), main_figure_rgb.shape

# Convert "time in seconds" -> pixel column inside the right column.
pixel_at_time_zero = curve_axes[-1].transData.transform((0.0, 0.0))[0]
pixel_at_video_end = curve_axes[-1].transData.transform((video_duration_seconds, 0.0))[0]
pixels_per_second = (pixel_at_video_end - pixel_at_time_zero) / video_duration_seconds

# Pixel rows where the time cursor is drawn (one range per plot, not across titles).
cursor_row_ranges = []
for axis in [coarse_axis, action_axis] + curve_axes:
    cursor_row_ranges.append(vertical_pixel_range(axis, MAIN_FIGURE_HEIGHT))
plt.close(main_figure)


# ---------------------------------------------------------------------------
# 5. Close-up figure (created once, but redrawn for every output frame)
# ---------------------------------------------------------------------------

close_up_figure = plt.figure(
    figsize=(RIGHT_COLUMN_WIDTH / FIGURE_DOTS_PER_INCH, CLOSE_UP_FIGURE_HEIGHT / FIGURE_DOTS_PER_INCH),
    dpi=FIGURE_DOTS_PER_INCH, facecolor="white",
)
close_up_axis = add_axes_in_pixels(close_up_figure, RIGHT_COLUMN_WIDTH, CLOSE_UP_FIGURE_HEIGHT,
                                   PLOT_LEFT_PIXELS, 26, PLOT_WIDTH_PIXELS, 170)
close_up_axis.set_title(
    f"Moving 40-second close-up | all curves stacked (z-scores) | dots: strong peaks (z > {STRONG_PEAK_Z:.1f})",
    loc="left", fontsize=10, pad=3,
)

# Vertical offset of each curve: the first window at the top. Shape (number of windows,).
row_offsets = np.array([
    (number_of_curves - 1 - curve_index) * CLOSE_UP_ROW_SPACING
    for curve_index in range(number_of_curves)
])

helpers.draw_annotated_boundaries(close_up_axis, action_boundary_times, coarse_boundary_times)

for curve_index in range(number_of_curves):
    offset = row_offsets[curve_index]
    displayed_curve = offset + CLOSE_UP_Z_SCALE * z_scores[curve_index]        # (1543,)
    curve_peaks = is_strong_peak[curve_index]                                   # (1543,)

    close_up_axis.axhline(offset, color="black", linewidth=0.4, alpha=0.3)      # z = 0
    close_up_axis.axhline(offset + CLOSE_UP_Z_SCALE * STRONG_PEAK_Z, color=curve_colors[curve_index],
                          linestyle="--", linewidth=0.6, alpha=0.6)            # strong-peak level
    close_up_axis.plot(timestamps, displayed_curve, color=curve_colors[curve_index], linewidth=1.3)
    close_up_axis.plot(timestamps[curve_peaks], displayed_curve[curve_peaks], "o",
                       color=curve_colors[curve_index], markersize=4)

close_up_axis.set_yticks(row_offsets)
close_up_axis.set_yticklabels([f"M={int(length)}" for length in encoder_window_lengths], fontsize=8)
close_up_axis.set_ylim(-1.5, row_offsets.max() + CLOSE_UP_ROW_SPACING * 1.3)
close_up_axis.tick_params(axis="x", labelsize=8)
close_up_axis.set_xlabel("Seconds relative to the current video frame", fontsize=8, labelpad=1)

# Things that move every frame: the time cursor and the latest-score markers.
close_up_cursor = close_up_axis.axvline(0.0, color="black", linewidth=1.4)
latest_score_markers = close_up_axis.scatter(
    np.full(number_of_curves, np.nan), np.full(number_of_curves, np.nan),
    s=30, c=curve_colors, edgecolors="black", linewidths=0.8, zorder=5,
)

legend_handles = [
    Line2D([], [], color="black", linewidth=1.4, label="Video time"),
    Line2D([], [], **helpers.ACTION_BOUNDARY_STYLE, label="Action boundary"),
    Line2D([], [], **helpers.COARSE_BOUNDARY_STYLE, label="Coarse boundary"),
    Line2D([], [], marker="o", color="gray", linestyle="none", markersize=4, label="Strong peak"),
    Line2D([], [], marker="o", color="white", markeredgecolor="black", linestyle="none",
           markersize=6, label="Latest available score"),
]
close_up_figure.legend(
    handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=8,
    bbox_to_anchor=((PLOT_LEFT_PIXELS + PLOT_WIDTH_PIXELS / 2) / RIGHT_COLUMN_WIDTH, 0.0),
)

# Tick positions relative to the cursor, e.g. -20, -15, ..., +20 seconds.
relative_tick_seconds = np.arange(-CLOSE_UP_HALF_WIDTH_SECONDS, CLOSE_UP_HALF_WIDTH_SECONDS + 0.1, 5.0)
relative_tick_labels = [f"{tick:+.0f}" if tick != 0 else "0" for tick in relative_tick_seconds]


# ---------------------------------------------------------------------------
# 6. Left column: fonts and the text that never changes
# ---------------------------------------------------------------------------

title_font = ImageFont.truetype(BOLD_FONT_PATH, 30)
subtitle_font = ImageFont.truetype(REGULAR_FONT_PATH, 18)
time_font = ImageFont.truetype(REGULAR_FONT_PATH, 20)
section_font = ImageFont.truetype(REGULAR_FONT_PATH, 14)
label_font = ImageFont.truetype(BOLD_FONT_PATH, 24)
box_font = ImageFont.truetype(REGULAR_FONT_PATH, 17)
box_bold_font = ImageFont.truetype(BOLD_FONT_PATH, 17)
tag_font = ImageFont.truetype(BOLD_FONT_PATH, 15)
footer_font = ImageFont.truetype(REGULAR_FONT_PATH, 14)

DARK_TEXT = (30, 30, 30)
GRAY_TEXT = (110, 110, 110)
WARNING_TEXT = (170, 30, 50)
COARSE_TAG_COLOR = (220, 20, 60)          # crimson, like the coarse boundary lines

ACTION_SECTION_TOP = 628
COARSE_SECTION_TOP = 690
SURPRISE_SECTION_TOP = 752
FIRST_BOX_TOP = 776
# The boxes share the rows between 776 and 984, so 5 or 6 boxes both fit.
BOX_SPACING = min(44, int((984 - FIRST_BOX_TOP) / number_of_curves))
BOX_HEIGHT = BOX_SPACING - 6
BOX_RIGHT = VIDEO_LEFT + 640
FOOTER_TOP = 992

# White canvas, shape (1080, 1920, 3), RGB values 0-255.
background_frame = np.full((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), 255, dtype=np.uint8)
background_frame[:MAIN_FIGURE_HEIGHT, LEFT_COLUMN_WIDTH:] = main_figure_rgb

left_column_image = Image.fromarray(np.ascontiguousarray(background_frame[:, :LEFT_COLUMN_WIDTH]))
left_drawer = ImageDraw.Draw(left_column_image)
left_drawer.text((VIDEO_LEFT, 18), "50 SALADS", font=title_font, fill=DARK_TEXT)
left_drawer.text((VIDEO_LEFT, 60), f"{VIDEO_ID} | {arguments.features} window comparison",
                 font=subtitle_font, fill=DARK_TEXT)
left_drawer.text((VIDEO_LEFT, ACTION_SECTION_TOP), "ACTION ANNOTATION", font=section_font, fill=GRAY_TEXT)
left_drawer.text((VIDEO_LEFT, COARSE_SECTION_TOP), "COARSE ANNOTATION", font=section_font, fill=GRAY_TEXT)
left_drawer.text((VIDEO_LEFT, SURPRISE_SECTION_TOP), "LATEST SURPRISE (z-score)", font=section_font, fill=GRAY_TEXT)
left_drawer.text((VIDEO_LEFT, FOOTER_TOP), f"M = {window_meaning}",
                 font=footer_font, fill=DARK_TEXT)
left_drawer.text((VIDEO_LEFT, FOOTER_TOP + 20),
                 f"z = std above the curve's average | history W = {HISTORY_LENGTH} (~16 s)",
                 font=footer_font, fill=DARK_TEXT)
left_drawer.text((VIDEO_LEFT, FOOTER_TOP + 40),
                 f"Box lit for {PEAK_BOX_SECONDS:.0f} s after a strong peak (z > {STRONG_PEAK_Z:.1f}) | offline graphs",
                 font=footer_font, fill=DARK_TEXT)
left_drawer.text((VIDEO_LEFT, FOOTER_TOP + 60), "Annotation timing remains provisional.",
                 font=footer_font, fill=WARNING_TEXT)
background_frame[:, :LEFT_COLUMN_WIDTH] = np.asarray(left_column_image)


# ---------------------------------------------------------------------------
# 7. Render every output frame
# ---------------------------------------------------------------------------

VIDEO_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
if arguments.duration_seconds is None and start_seconds == 0:
    output_video_path = VIDEO_OUTPUT_DIRECTORY / f"{RESULT_NAME}.mp4"
else:
    output_video_path = VIDEO_OUTPUT_DIRECTORY / f"{RESULT_NAME}_{start_seconds:.0f}s-{end_seconds:.0f}s.mp4"

video_writer = imageio_ffmpeg.write_frames(
    str(output_video_path),
    (OUTPUT_WIDTH, OUTPUT_HEIGHT),              # (width, height)
    fps=OUTPUT_FRAMES_PER_SECOND,
    codec="libx264",
    pix_fmt_in="rgb24",
    pix_fmt_out="yuv420p",                      # plays in Windows and browsers
    quality=None,
    output_params=["-crf", "20"],
    macro_block_size=8,
    ffmpeg_log_level="error",
)
video_writer.send(None)                         # start the encoder

print(f"\nRendering {start_seconds:.2f}-{end_seconds:.2f} s "
      f"({number_of_output_frames} frames at {OUTPUT_FRAMES_PER_SECOND} fps, "
      f"{OUTPUT_WIDTH} x {OUTPUT_HEIGHT}). No GPU is used.")

next_source_frame_index = 0          # index of the frame that read() will return next
current_video_frame_bgr = None       # last decoded frame, shape (480, 640, 3), BGR order
render_start_clock = time.perf_counter()

try:
    for output_frame_number in tqdm(range(number_of_output_frames), unit="frame"):
        current_time = start_seconds + output_frame_number / OUTPUT_FRAMES_PER_SECOND
        wanted_source_frame_index = int(round(current_time * source_frames_per_second))

        # --- Decode forward until we reach the wanted frame (reading in order
        #     is the most reliable way to get exact frame numbers from this AVI). ---
        while next_source_frame_index <= wanted_source_frame_index:
            success, decoded_frame = video_reader.read()
            if not success:
                break
            current_video_frame_bgr = decoded_frame
            next_source_frame_index += 1

        if current_video_frame_bgr is None:
            raise SystemExit("STOP: could not decode any video frame.")
        shown_frame_index = next_source_frame_index - 1

        # --- Most recent embedding at or before the current time (-1 = none yet). ---
        latest_embedding_index = int(np.searchsorted(timestamps, current_time, side="right")) - 1

        # Start from the unchanging background. Shape (1080, 1920, 3).
        output_frame = background_frame.copy()

        # --- Paste the video (OpenCV gives BGR; our canvas is RGB). ---
        video_frame_rgb = cv2.cvtColor(current_video_frame_bgr, cv2.COLOR_BGR2RGB)   # (480, 640, 3)
        frame_height, frame_width = video_frame_rgb.shape[:2]
        output_frame[VIDEO_TOP:VIDEO_TOP + frame_height,
                     VIDEO_LEFT:VIDEO_LEFT + frame_width] = video_frame_rgb

        # --- Time cursor on the static figure (one short line per plot). ---
        cursor_column = int(round(LEFT_COLUMN_WIDTH + pixel_at_time_zero + pixels_per_second * current_time))
        for top_row, bottom_row in cursor_row_ranges:
            cv2.line(output_frame, (cursor_column, top_row), (cursor_column, bottom_row), (0, 0, 0), 2)

        # --- Redraw the moving close-up and paste it under the static figure. ---
        close_up_axis.set_xlim(current_time - CLOSE_UP_HALF_WIDTH_SECONDS,
                               current_time + CLOSE_UP_HALF_WIDTH_SECONDS)
        close_up_axis.set_xticks(current_time + relative_tick_seconds, labels=relative_tick_labels)
        close_up_cursor.set_xdata([current_time, current_time])

        # Latest score marker positions: x and y arrays of shape (number of windows,).
        marker_x = np.full(number_of_curves, np.nan)
        marker_y = np.full(number_of_curves, np.nan)
        if latest_embedding_index >= 0:
            for curve_index in range(number_of_curves):
                latest_z = z_scores[curve_index, latest_embedding_index]
                if np.isfinite(latest_z):
                    marker_x[curve_index] = timestamps[latest_embedding_index]
                    marker_y[curve_index] = row_offsets[curve_index] + CLOSE_UP_Z_SCALE * latest_z
        latest_score_markers.set_offsets(np.column_stack([marker_x, marker_y]))   # (windows, 2)

        close_up_rgb = figure_to_rgb_array(close_up_figure)       # (270, 1220, 3)
        output_frame[MAIN_FIGURE_HEIGHT:, LEFT_COLUMN_WIDTH:] = close_up_rgb

        # --- Left column text (drawn with PIL for nicer fonts). ---
        left_column_image = Image.fromarray(np.ascontiguousarray(output_frame[:, :LEFT_COLUMN_WIDTH]))
        left_drawer = ImageDraw.Draw(left_column_image)

        left_drawer.text((VIDEO_LEFT, 90), f"Video: {current_time:7.2f} s   |   frame {shown_frame_index}",
                         font=time_font, fill=DARK_TEXT)
        left_drawer.rectangle([VIDEO_LEFT - 1, VIDEO_TOP - 1, VIDEO_LEFT + frame_width, VIDEO_TOP + frame_height],
                              outline=(0, 0, 0), width=2)

        current_action = helpers.readable_label(label_at_time(action_segments, current_time))
        current_coarse = helpers.readable_label(label_at_time(coarse_segments, current_time))
        left_drawer.text((VIDEO_LEFT, ACTION_SECTION_TOP + 20), current_action, font=label_font, fill=DARK_TEXT)
        left_drawer.text((VIDEO_LEFT, COARSE_SECTION_TOP + 20), current_coarse, font=label_font, fill=DARK_TEXT)

        # Red tag while we are within 3 s of a coarse boundary, so the viewer
        # can check whether any box lights up there.
        for coarse_time in coarse_boundary_times:
            if abs(current_time - coarse_time) <= COARSE_TAG_HALF_WIDTH_SECONDS:
                left_drawer.rounded_rectangle([VIDEO_LEFT + 200, COARSE_SECTION_TOP - 4,
                                               BOX_RIGHT, COARSE_SECTION_TOP + 18],
                                              radius=4, fill=COARSE_TAG_COLOR)
                left_drawer.text((VIDEO_LEFT + 210, COARSE_SECTION_TOP - 2),
                                 f"COARSE BOUNDARY at {coarse_time:.2f} s ({current_time - coarse_time:+.1f} s)",
                                 font=tag_font, fill=(255, 255, 255))

        if latest_embedding_index >= 0:
            embedding_text = f"embedding ends at {timestamps[latest_embedding_index]:.3f} s"
        else:
            embedding_text = "no embedding yet"
        left_drawer.text((VIDEO_LEFT + 260, SURPRISE_SECTION_TOP), embedding_text,
                         font=section_font, fill=GRAY_TEXT)

        # One box per window length.
        for curve_index in range(number_of_curves):
            window_frames = int(encoder_window_lengths[curve_index])
            box_top = FIRST_BOX_TOP + curve_index * BOX_SPACING
            box_bottom = box_top + BOX_HEIGHT
            text_top = box_top + (BOX_HEIGHT - 20) // 2     # centre the text vertically

            strong_peak_times = strong_peak_times_per_curve[curve_index]     # (number of strong peaks,)
            had_recent_strong_peak = bool(np.any(
                (strong_peak_times <= current_time) & (strong_peak_times >= current_time - PEAK_BOX_SECONDS)
            ))

            latest_z = np.nan
            if latest_embedding_index >= 0:
                latest_z = z_scores[curve_index, latest_embedding_index]
            score_text = f"z = {latest_z:+.2f}" if np.isfinite(latest_z) else "--"

            window_text = (f"M={window_frames} frames "
                           f"({window_frames / helpers.SAMPLED_FRAMES_PER_SECOND:.2f} s)")

            if had_recent_strong_peak:
                left_drawer.rounded_rectangle([VIDEO_LEFT, box_top, BOX_RIGHT, box_bottom],
                                              radius=6, fill=curve_colors_rgb[curve_index])
                left_drawer.text((VIDEO_LEFT + 14, text_top), window_text, font=box_bold_font, fill=(255, 255, 255))
                left_drawer.text((VIDEO_LEFT + 330, text_top), score_text, font=box_bold_font, fill=(255, 255, 255))
                left_drawer.text((VIDEO_LEFT + 540, text_top), "PEAK", font=box_bold_font, fill=(255, 255, 255))
            else:
                left_drawer.rounded_rectangle([VIDEO_LEFT, box_top, BOX_RIGHT, box_bottom],
                                              radius=6, outline=(205, 205, 205), width=2)
                circle_top = box_top + BOX_HEIGHT // 2 - 6
                left_drawer.ellipse([VIDEO_LEFT + 12, circle_top, VIDEO_LEFT + 24, circle_top + 12],
                                    fill=curve_colors_rgb[curve_index])
                left_drawer.text((VIDEO_LEFT + 34, text_top), window_text, font=box_font, fill=GRAY_TEXT)
                left_drawer.text((VIDEO_LEFT + 330, text_top), score_text, font=box_font, fill=DARK_TEXT)

        output_frame[:, :LEFT_COLUMN_WIDTH] = np.asarray(left_column_image)

        video_writer.send(np.ascontiguousarray(output_frame))
finally:
    video_writer.close()
    video_reader.release()
    plt.close(close_up_figure)

render_minutes = (time.perf_counter() - render_start_clock) / 60
print(f"\nOutput duration: {number_of_output_frames / OUTPUT_FRAMES_PER_SECOND:.2f} seconds")
print(f"Rendering time: {render_minutes:.2f} minutes")
print(f"Saved video: {output_video_path}")

# Also put a copy in your Windows Videos folder, which Windows apps can always open.
windows_videos_folder = find_windows_videos_folder()
if windows_videos_folder is None:
    print("Not running inside WSL; no Windows copy made.")
else:
    try:
        windows_videos_folder.mkdir(parents=True, exist_ok=True)
        windows_copy_path = windows_videos_folder / output_video_path.name
        shutil.copyfile(output_video_path, windows_copy_path)
        print(f"Windows copy (open this one): {windows_copy_path}")
    except OSError as copy_error:
        print(f"Note: could not copy the video to Windows: {copy_error}")

print("PASS: window-length review video created.")
