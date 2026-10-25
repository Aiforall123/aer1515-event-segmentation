"""Create a short video for checking 50 Salads annotation timing by eye.

Run from the project folder:
    python -I scripts/create_alignment_review.py

The review joins four excerpts, each spanning roughly three seconds before
and three seconds after an annotated action change. It shows both action
and coarse labels. The source video and annotation files are not modified.

PROVISIONAL ASSUMPTION: annotation row i describes decoded video frame i.
The purpose of this review is to inspect that assumption, not confirm it
automatically. Times are decoded-frame indices divided by the frame rate.
"""

from pathlib import Path
import json
import math

import cv2 as opencv
import numpy
import imageio_ffmpeg


# 1. Define the input files and review settings.

script_path = Path(__file__).resolve()
project_directory = script_path.parent.parent
VIDEO_IDENTIFIER = "rgb-01-1"

# These zero-based annotation rows cover four representative transitions.
# Row 7358 is also the internal coarse transition in this sequence.
BOUNDARY_ROWS = [604, 3491, 7358, 10343]
SECONDS_BEFORE_BOUNDARY = 3.0
SECONDS_AFTER_BOUNDARY = 3.0

SOURCE_FRAME_SHAPE = (480, 640, 3)  # (height, width, color channels)
HEADER_HEIGHT = 224  # Pixels reserved for text above the original image.
REVIEW_FRAME_SHAPE = (704, 640, 3)  # 224 text rows + 480 image rows.

video_path = project_directory / "data/raw" / f"{VIDEO_IDENTIFIER}.avi"
action_label_path = (
    project_directory / "data/annotations/avt" / f"{VIDEO_IDENTIFIER}.txt"
)
coarse_label_path = (
    project_directory / "data/annotations/coarse" / f"{VIDEO_IDENTIFIER}.txt"
)
data_information_path = (
    project_directory / "configs" / f"{VIDEO_IDENTIFIER}_data.json"
)
coarse_configuration_path = project_directory / "configs/coarse_labels.json"

required_paths = [
    video_path,
    action_label_path,
    coarse_label_path,
    data_information_path,
    coarse_configuration_path,
]

for required_path in required_paths:
    if not required_path.is_file():
        raise SystemExit(f"STOP: required input is missing: {required_path}")

output_directory = project_directory / "outputs/figures"
output_directory.mkdir(parents=True, exist_ok=True)
review_path = output_directory / f"{VIDEO_IDENTIFIER}_alignment_review.mp4"
temporary_review_path = review_path.with_suffix(".partial.mp4")


# 2. Read the labels and saved configuration.

# action_labels: Python list of strings; expected length = 11,679.
# coarse_group_identifiers: Python list of integers; same length and row order.
# These lists do not have a NumPy .shape property; check their lengths instead.
action_labels = []
coarse_group_identifiers = []

action_label_text = action_label_path.read_text(encoding="utf-8")
for row_index, line_text in enumerate(action_label_text.splitlines()):
    action_name = line_text.strip()
    if action_name == "":
        raise SystemExit(f"STOP: blank action label at row {row_index}.")
    action_labels.append(action_name)

coarse_label_text = coarse_label_path.read_text(encoding="utf-8")
for row_index, line_text in enumerate(coarse_label_text.splitlines()):
    if line_text.strip() == "":
        raise SystemExit(f"STOP: blank coarse label at row {row_index}.")
    coarse_group_identifiers.append(int(line_text))

if len(action_labels) != len(coarse_group_identifiers):
    raise SystemExit("STOP: action and coarse label counts differ.")

data_information = json.loads(data_information_path.read_text(encoding="utf-8"))
coarse_configuration = json.loads(
    coarse_configuration_path.read_text(encoding="utf-8")
)

# JSON object keys are strings, so later we look up group names with str(...).
group_display_names = coarse_configuration["group_display_names"]
for group_identifier in coarse_group_identifiers:
    if str(group_identifier) not in group_display_names:
        raise SystemExit(f"STOP: no name for coarse group {group_identifier}.")

source_frames_per_second = float(data_information["source_fps"])
if not math.isfinite(source_frames_per_second) or source_frames_per_second <= 0:
    raise SystemExit("STOP: invalid source frame rate in the saved configuration.")


# 3. Choose the source frames included in each review excerpt.

# A duration in seconds multiplied by frames/second gives a frame count.
# At 30 frames/second, three seconds corresponds to 90 frames.
frames_before_boundary = round(SECONDS_BEFORE_BOUNDARY * source_frames_per_second)
frames_after_boundary = round(SECONDS_AFTER_BOUNDARY * source_frames_per_second)

# review_windows: a list of four dictionaries, one per selected transition.
# start_frame and end_frame are BOTH included in the preview.
review_windows = []
previous_window_end = -1

print("Transitions selected for inspection:")
for boundary_row in BOUNDARY_ROWS:
    if boundary_row <= 0 or boundary_row >= len(action_labels):
        raise SystemExit(f"STOP: boundary row {boundary_row} is out of range.")

    action_before = action_labels[boundary_row - 1]
    action_after = action_labels[boundary_row]
    if action_before == action_after:
        raise SystemExit(f"STOP: row {boundary_row} is not an action change.")

    start_frame = boundary_row - frames_before_boundary
    end_frame = boundary_row + frames_after_boundary

    if start_frame < 0 or end_frame >= len(action_labels):
        raise SystemExit("STOP: a review excerpt extends outside the label range.")

    if start_frame <= previous_window_end:
        raise SystemExit("STOP: review excerpts must be ordered and non-overlapping.")

    review_window = {
        "boundary_row": boundary_row,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "action_before": action_before,
        "action_after": action_after,
        "written_frames": 0,
    }
    review_windows.append(review_window)
    previous_window_end = end_frame

    nominal_boundary_time = boundary_row / source_frames_per_second
    print(
        f"Row {boundary_row}, approximately {nominal_boundary_time:.2f} s: "
        f"{action_before} -> {action_after}"
    )


# 4. Decode frames sequentially and write the selected excerpts.

# Sequential decoding keeps frame indices consistent with our earlier count.
# We do not seek to approximate timestamps or load the whole video into memory.
video_reader = opencv.VideoCapture(str(video_path))
if not video_reader.isOpened():
    video_reader.release()
    raise SystemExit("STOP: OpenCV could not open the source video.")

video_writer = None
decoded_frame_index = 0
review_window_index = 0
written_frame_count = 0

try:
    measured_frame_rate = video_reader.get(opencv.CAP_PROP_FPS)
    if not math.isclose(measured_frame_rate, source_frames_per_second):
        raise SystemExit("STOP: video frame rate differs from the saved configuration.")

    # The writer expects size=(width, height), unlike NumPy's (height, width, 3).
    # H.264 is the video codec; yuv420p is a common playback-compatible format.
    # libx264 encodes on the CPU, so this review does not need GPU memory.
    video_writer = imageio_ffmpeg.write_frames(
        str(temporary_review_path),
        size=(640, 704),
        fps=source_frames_per_second,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )

    # Start the writer. Subsequent send(...) calls supply individual frames.
    video_writer.send(None)
    print("\nCreating the review video...", flush=True)

    while review_window_index < len(review_windows):
        frame_was_read, video_frame = video_reader.read()
        if not frame_was_read:
            raise SystemExit("STOP: video ended before all review excerpts were read.")

        # video_frame: NumPy array, shape (480, 640, 3), data type uint8.
        # OpenCV orders its color channels blue, green, red.
        if video_frame.shape != SOURCE_FRAME_SHAPE:
            raise SystemExit(f"STOP: unexpected source frame shape {video_frame.shape}.")
        if video_frame.dtype != numpy.uint8:
            raise SystemExit("STOP: source pixels must have data type uint8.")

        current_window = review_windows[review_window_index]
        start_frame = current_window["start_frame"]
        end_frame = current_window["end_frame"]

        if start_frame <= decoded_frame_index <= end_frame:
            boundary_row = current_window["boundary_row"]
            nominal_source_time = decoded_frame_index / source_frames_per_second
            relative_time = (
                decoded_frame_index - boundary_row
            ) / source_frames_per_second

            current_action = action_labels[decoded_frame_index]
            current_group = coarse_group_identifiers[decoded_frame_index]
            current_activity = group_display_names[str(current_group)]

            # review_frame: NumPy array, shape (704, 640, 3), uint8, BGR order.
            # zeros(...) initially fills every pixel with black.
            review_frame = numpy.zeros(REVIEW_FRAME_SHAPE, dtype=numpy.uint8)

            # The lower slice has shape (480, 640, 3), matching video_frame.
            # The colon means "all entries" along the corresponding axis.
            review_frame[HEADER_HEIGHT:, :, :] = video_frame

            # These are text strings, not arrays. Each becomes one header line.
            header_lines = [
                f"Review {review_window_index + 1}/4 | LABEL TIMING UNVERIFIED",
                f"Expected: {current_window['action_before']} -> {current_window['action_after']}",
                f"Source frame: {decoded_frame_index} | nominal time: {nominal_source_time:.2f} s",
                f"Relative to boundary: {relative_time:+.2f} s",
                f"Action: {current_action}",
                f"Coarse: {current_activity}",
                "Assumption: label row = decoded frame index",
            ]

            for line_index, line_text in enumerate(header_lines):
                vertical_position = 26 + 28 * line_index
                text_color = (240, 240, 240)  # Nearly white, in BGR order.
                if line_index == 3 and abs(relative_time) <= 0.25:
                    text_color = (80, 200, 255)  # Highlight near the boundary.

                # putText modifies review_frame directly, preserving its shape.
                opencv.putText(
                    review_frame,
                    line_text,
                    (12, vertical_position),
                    opencv.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    text_color,
                    1,
                    opencv.LINE_AA,
                )

            # Color conversion preserves shape (704, 640, 3) and uint8 type.
            # The writer expects red, green, blue channel order.
            review_frame_rgb = opencv.cvtColor(review_frame, opencv.COLOR_BGR2RGB)
            if review_frame_rgb.shape != REVIEW_FRAME_SHAPE:
                raise SystemExit("STOP: unexpected output frame dimensions.")

            # tobytes() supplies the pixel bytes to the video encoder.
            video_writer.send(review_frame_rgb.tobytes())
            written_frame_count += 1
            current_window["written_frames"] += 1

        if decoded_frame_index == end_frame:
            review_window_index += 1

        decoded_frame_index += 1
finally:
    video_reader.release()
    if video_writer is not None:
        video_writer.close()


# 5. Check excerpt lengths, then give the completed video its final name.

for review_window in review_windows:
    expected_frame_count = (
        review_window["end_frame"] - review_window["start_frame"] + 1
    )
    if review_window["written_frames"] != expected_frame_count:
        raise SystemExit("STOP: a review excerpt contains an unexpected frame count.")

if not temporary_review_path.is_file() or temporary_review_path.stat().st_size == 0:
    raise SystemExit("STOP: the encoded review video is missing or empty.")

temporary_review_path.replace(review_path)

# Record the assumptions used to create this review. Do not mark alignment
# as confirmed: that decision requires inspecting the visible activities.
review_information = {
    "video_id": VIDEO_IDENTIFIER,
    "source_fps": source_frames_per_second,
    "frame_to_label_assumption": "annotation_row_equals_decoded_frame_index",
    "timestamp_basis": "decoded_frame_index_divided_by_source_fps",
    "annotation_alignment_status": "unverified",
    "review_windows": review_windows,
    "written_frames": written_frame_count,
}
review_information_path = review_path.with_suffix(".json")
review_information_path.write_text(
    json.dumps(review_information, indent=2) + "\n",
    encoding="utf-8",
)

review_duration = written_frame_count / source_frames_per_second
print("Review frames:", written_frame_count)
print(f"Review video duration: {review_duration:.2f} seconds")
print("Saved:", review_path)
print("PASS: review video created. Timing alignment is not yet confirmed.")
