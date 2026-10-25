"""Download and inspect one 50 Salads video and its action annotations.

Run from the project folder with:
    python -I scripts/download_and_inspect_50salads.py

What this script does:
1. Creates the project folders.
2. Downloads the same video used on the lab computer.
3. Checks the video fingerprint to verify the downloaded file.
4. Downloads and reads the action labels.
5. Reads video frames one at a time and checks their shapes and data types.
6. Prints the action intervals and saves a record of the data sources.

The video-to-annotation timing still needs visual inspection afterwards.
"""

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib
import io
import json
import math
import shutil

# OpenCV's Python package is named cv2. Use the clearer name opencv below.
import cv2 as opencv


# 1. Define the file locations and create the project folders.

# __file__ is this script's location. Its parent is the scripts folder,
# and that folder's parent is the main project folder.
script_path = Path(__file__).resolve()
project_directory = script_path.parent.parent

VIDEO_IDENTIFIER = "rgb-01-1"
EXPECTED_ANNOTATION_COUNT = 11679

# An image has three axes: (height, width, color channels).
# This tuple describes the expected shape; it is not itself an image.
EXPECTED_FRAME_SHAPE = (480, 640, 3)

# Use a particular GitHub revision so the download source is reproducible.
# This is a community-hosted video copy, not the original dataset server.
VIDEO_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/Muhammad4hmed/VideoLlama/"
    "08ba93c6434c76704d30b91e572113609d81300b/"
    "video_chatgpt/demo/demo_sample_videos/rgb-01-1.avi"
)

# SHA-256 produces a fingerprint of a file's bytes.
# A matching fingerprint confirms that this is the same file as before;
# it does not confirm the video's timing alignment with its labels.
EXPECTED_VIDEO_FINGERPRINT = (
    "a3bdc1682fc277789a5c960e135d1daa9"
    "cbc4a4ef943616521429679aa3d3511"
)

# Meta's AVT repository links to this annotation archive.
ANNOTATION_DOWNLOAD_URL = (
    "https://dl.fbaipublicfiles.com/"
    "avt/datasets/50salads/annotations.zip"
)

project_folder_names = [
    "scripts",
    "configs",
    "data/raw",
    "data/annotations/avt",
    "data/annotations/coarse",
    "outputs/embeddings",
    "outputs/figures",
    "outputs/metrics",
]

for folder_name in project_folder_names:
    folder_path = project_directory / folder_name
    # parents=True also creates missing parent folders.
    # exist_ok=True allows us to rerun the script without a folder error.
    folder_path.mkdir(parents=True, exist_ok=True)

video_path = project_directory / "data/raw" / f"{VIDEO_IDENTIFIER}.avi"
annotation_directory = project_directory / "data/annotations/avt"
action_label_path = annotation_directory / f"{VIDEO_IDENTIFIER}.txt"
class_mapping_path = annotation_directory / "mapping.txt"


# 2. Download the video and verify its fingerprint.

if video_path.exists():
    print("Video already exists; checking its fingerprint.", flush=True)
    downloaded_video_path = video_path
else:
    print("Downloading the video, approximately 38 MB...", flush=True)

    # The .part extension marks a download that has not yet been verified.
    # A failed download will not be mistaken for the completed .avi file.
    downloaded_video_path = video_path.with_suffix(".avi.part")

    # A 'with' block closes its connection or file when the block finishes.
    with urlopen(VIDEO_DOWNLOAD_URL, timeout=60) as download_response:
        with downloaded_video_path.open("wb") as output_file:
            # "wb" means write binary data, rather than text.
            shutil.copyfileobj(download_response, output_file)

# These are compressed file bytes, not an array of decoded video frames.
video_file_bytes = downloaded_video_path.read_bytes()
video_fingerprint = hashlib.sha256(video_file_bytes).hexdigest()
del video_file_bytes  # Release this temporary copy of the compressed file.

if video_fingerprint != EXPECTED_VIDEO_FINGERPRINT:
    raise SystemExit("STOP: video fingerprint does not match the lab copy.")

# Rename a verified new download to its final .avi filename.
if downloaded_video_path != video_path:
    downloaded_video_path.replace(video_path)

print("PASS: video fingerprint matches.")


# 3. Download the annotation archive and save the two files we need.

print("Downloading action annotations...", flush=True)

with urlopen(ANNOTATION_DOWNLOAD_URL, timeout=60) as download_response:
    annotation_archive_bytes = download_response.read()

# BytesIO lets Python read the downloaded bytes like an in-memory file.
annotation_archive_file = io.BytesIO(annotation_archive_bytes)

with ZipFile(annotation_archive_file) as annotation_archive:
    # These are exact filenames inside the ZIP archive.
    label_archive_path = (
        f"annotations/50salads/groundTruth/{VIDEO_IDENTIFIER}.txt"
    )
    mapping_archive_path = "annotations/50salads/mapping.txt"

    action_label_bytes = annotation_archive.read(label_archive_path)
    class_mapping_bytes = annotation_archive.read(mapping_archive_path)

action_label_path.write_bytes(action_label_bytes)
class_mapping_path.write_bytes(class_mapping_bytes)

# The class mapping associates numeric class identifiers with action names.
# The label file already contains the action names, so we can read it directly.
annotation_text = action_label_path.read_text(encoding="utf-8")
annotation_lines = annotation_text.splitlines()

# action_labels: Python list of strings; expected length = 11,679.
# It is not a NumPy matrix, so it has a length rather than a .shape property.
# Each entry is one annotation row, for example "cut_tomato".
action_labels = []

for row_index, line_text in enumerate(annotation_lines):
    # enumerate gives both a zero-based row index and the text in that row.
    action_name = line_text.strip()

    # Never silently delete blank rows: doing so would shift later labels.
    if action_name == "":
        raise SystemExit(f"STOP: empty annotation at row {row_index}.")

    action_labels.append(action_name)

annotation_count = len(action_labels)  # One integer: number of label rows.

if annotation_count != EXPECTED_ANNOTATION_COUNT:
    raise SystemExit(
        f"STOP: expected {EXPECTED_ANNOTATION_COUNT} annotation rows, "
        f"but found {annotation_count}."
    )


# 4. Read the video and check every successfully decoded frame.

video_reader = opencv.VideoCapture(str(video_path))

if not video_reader.isOpened():
    video_reader.release()
    raise SystemExit("STOP: OpenCV could not open the video.")

# 'finally' guarantees that the reader is released even if a check fails.
try:
    # The frame rate is a scalar: one number measured in frames per second.
    source_frames_per_second = video_reader.get(opencv.CAP_PROP_FPS)

    # This count comes from file metadata; it may differ from actual reads.
    reported_frame_count = int(video_reader.get(opencv.CAP_PROP_FRAME_COUNT))

    if not math.isfinite(source_frames_per_second):
        raise SystemExit("STOP: the video's reported frame rate is not finite.")

    if source_frames_per_second <= 0:
        raise SystemExit("STOP: the video's reported frame rate must be positive.")

    decoded_frame_count = 0
    print("Reading video frames and checking their dimensions...", flush=True)

    while True:
        # read() returns a success flag and one decoded image.
        frame_was_read, video_frame = video_reader.read()

        # At the end of the video, no image is returned. Check this first,
        # before accessing video_frame.shape or video_frame.dtype.
        if not frame_was_read:
            break

        # video_frame: NumPy array with shape (480, 640, 3).
        # Axis 0: 480 rows of pixels, giving the image height.
        # Axis 1: 640 columns of pixels, giving the image width.
        # Axis 2: 3 color channels, ordered blue, green, red by OpenCV.
        # Data type: uint8, meaning integer pixel values from 0 to 255.
        if video_frame.shape != EXPECTED_FRAME_SHAPE:
            raise SystemExit(
                f"STOP: decoded frame {decoded_frame_count} has shape "
                f"{video_frame.shape}; expected {EXPECTED_FRAME_SHAPE}."
            )

        if video_frame.dtype.name != "uint8":
            raise SystemExit(
                f"STOP: decoded frame {decoded_frame_count} has data type "
                f"{video_frame.dtype}; expected uint8."
            )

        if decoded_frame_count == 0:
            print("First decoded frame shape:", video_frame.shape)
            print("First decoded frame data type:", video_frame.dtype)

        # Add one only after a frame has been read and checked successfully.
        # We do not append frames to a list, keeping memory usage small.
        decoded_frame_count += 1
finally:
    video_reader.release()

if decoded_frame_count == 0:
    raise SystemExit("STOP: no video frames could be decoded.")

print(
    f"PASS: all {decoded_frame_count} decoded frames have shape "
    f"{EXPECTED_FRAME_SHAPE} and uint8 pixel values."
)


# 5. Group consecutive equal action labels into intervals.

# action_segments: Python list of tuples, one tuple per continuous action.
# Each tuple has 3 entries: (start_row, end_row, action_name).
# For this sequence we previously found 15 segments. This is not a matrix:
# the first two entries are integers and the third is a string.
action_segments = []
segment_start_row = 0

for row_index in range(1, annotation_count):
    previous_action_name = action_labels[row_index - 1]
    current_action_name = action_labels[row_index]

    if current_action_name != previous_action_name:
        # A changed label ends the previous segment and starts a new one.
        segment_action_name = action_labels[segment_start_row]
        finished_segment = (segment_start_row, row_index, segment_action_name)
        action_segments.append(finished_segment)
        segment_start_row = row_index

# The last segment has no following label change, so add it after the loop.
last_action_name = action_labels[segment_start_row]
last_segment = (segment_start_row, annotation_count, last_action_name)
action_segments.append(last_segment)

# Intervals use [start, end): start is included, end is excluded.
# For example, [604, 2199) includes annotation rows 604 through 2198.
print("\nAction segments: [start row, end row), action")
for start_row, end_row, action_name in action_segments:
    print(f"[{start_row}, {end_row})  {action_name}")

frame_count_difference = decoded_frame_count - annotation_count

print("\nVideo identifier:", VIDEO_IDENTIFIER)
print(f"Source frame rate: {source_frames_per_second:.3f} frames/second")
print("Reported video frames:", reported_frame_count)
print("Successfully decoded frames:", decoded_frame_count)
print("Annotation rows:", annotation_count)
print("Decoded frames minus annotation rows:", frame_count_difference)


# 6. Save a readable record of the sources, fingerprints, and measurements.

annotation_archive_fingerprint = hashlib.sha256(annotation_archive_bytes).hexdigest()
action_label_fingerprint = hashlib.sha256(action_label_bytes).hexdigest()

# data_information is a dictionary: each named field stores one piece of data.
# The field names below are kept consistent with the other project scripts.
data_information = {
    "video_id": VIDEO_IDENTIFIER,
    "video_url": VIDEO_DOWNLOAD_URL,
    "video_sha256": video_fingerprint,
    "annotation_url": ANNOTATION_DOWNLOAD_URL,
    "annotation_archive_sha256": annotation_archive_fingerprint,
    "action_labels_sha256": action_label_fingerprint,
    "source_fps": source_frames_per_second,
    "reported_video_frames": reported_frame_count,
    "decoded_video_frames": decoded_frame_count,
    "annotation_rows": annotation_count,
    "annotation_alignment_status": "unverified",
}

# JSON stores this dictionary in a text format that people and programs can read.
# indent=2 formats nested fields using two spaces for easier reading.
information_text = json.dumps(data_information, indent=2)
information_path = project_directory / "configs" / f"{VIDEO_IDENTIFIER}_data.json"
information_path.write_text(information_text + "\n", encoding="utf-8")

print("\nSaved video:", video_path)
print("Saved action labels:", action_label_path)
print("Saved data source information:", information_path)
print("PASS: video and action labels are ready for alignment inspection.")
print("Exact video-to-label timing alignment is NOT yet confirmed.")
