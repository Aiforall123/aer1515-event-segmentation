"""
Prepare one more 50 Salads video, so it has exactly the same files as the
first video (rgb-01-1):

    data/raw/<video id>.avi                     the video
    data/annotations/avt/<video id>.txt         one action name per video frame
    data/annotations/coarse/<video id>.txt      one coarse group number per video frame (0 ... 4)

The video comes from the same community mirror (a GitHub repository) as
rgb-01-1 and is checked by its SHA-256 fingerprint. The mirror has these
10 of the 50 videos:
    rgb-01-1 rgb-01-2 rgb-03-2 rgb-05-2 rgb-10-2 rgb-11-2 rgb-15-2 rgb-18-2 rgb-24-2 rgb-27-2

Run from the project folder:
    python -I scripts/prepare_video_and_labels.py --video-id rgb-03-2

Existing files are never overwritten.
"""

from pathlib import Path
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile

import cv2

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The same mirror (and the same version of it) that rgb-01-1.avi came from.
MIRROR_FOLDER_URL = ("https://raw.githubusercontent.com/Muhammad4hmed/VideoLlama/"
                     "08ba93c6434c76704d30b91e572113609d81300b/video_chatgpt/demo/demo_sample_videos")

# SHA-256 fingerprint of every video in the mirror (checked on 2026-11-13).
# A download is only kept if its fingerprint matches.
MIRROR_VIDEO_FINGERPRINTS = {
    "rgb-01-1": "a3bdc1682fc277789a5c960e135d1daa9cbc4a4ef943616521429679aa3d3511",
    "rgb-01-2": "5101f8f143de68f80c8cc3eec5ec8808460e059510fcd7e96b24dc375f40d955",
    "rgb-03-2": "d3a088a96ff93ac78eecf6ee8fa2751524040e40d1be2817e647990b56d2be83",
    "rgb-05-2": "0b8375df13398e565a559fd27a9bbda3ff87edf43cfee9cd225a7c8794a4b95e",
    "rgb-10-2": "bdaa27b21dd0b7f8d25fd00d2bc5ed351d5bd5376fb9aec8a326f821a8ea7da1",
    "rgb-11-2": "0414bfe8b15e5cd0bb1a263ab160185d8d8fa621f3f73130cd1fcb7667c6868e",
    "rgb-15-2": "1d6c8f87e180a6ad755d748155fb8d999a7c85b89fba48dc2646831983fdb562",
    "rgb-18-2": "085c26a25056e5389b07de21a5ddffc7564bb4bf47d075af60a28bd65d99559f",
    "rgb-24-2": "2c5e5f30a560c5c242eeec14ed077f5dfaaf3102cd8b65c3f621aa021bc966b8",
    "rgb-27-2": "a5b516c8485db36d79252eadbb203a3ff2665937b00fb82913686fc67a0b3e55",
}

# Action labels: the same public archive we used for rgb-01-1 (it has all 50 videos).
ACTION_LABEL_ARCHIVE_URL = "https://dl.fbaipublicfiles.com/avt/datasets/50salads/annotations.zip"

DATA_DIRECTORY = experiment.PROJECT_DIRECTORY / "data"
DOWNLOADS_DIRECTORY = DATA_DIRECTORY / "downloads"
ACTION_LABEL_DIRECTORY = DATA_DIRECTORY / "annotations" / "avt"
COARSE_LABEL_DIRECTORY = DATA_DIRECTORY / "annotations" / "coarse"

# Coarse group of every action, written with the group numbers of COARSE_GROUP_NAMES
# in experiment_helpers.py. These are the dataset's three high-level activities:
#   1 = ingredient preparation, 2 = dressing preparation, 3 = finishing and serving.
# The script checks that this table gives exactly our coarse labels of rgb-01-1.
COARSE_GROUP_OF_ACTION = {
    "action_start": "0",
    "peel_cucumber": "1",
    "cut_cucumber": "1",
    "place_cucumber_into_bowl": "1",
    "cut_tomato": "1",
    "place_tomato_into_bowl": "1",
    "cut_cheese": "1",
    "place_cheese_into_bowl": "1",
    "cut_lettuce": "1",
    "place_lettuce_into_bowl": "1",
    "mix_ingredients": "1",
    "add_oil": "2",
    "add_vinegar": "2",
    "add_salt": "2",
    "add_pepper": "2",
    "mix_dressing": "2",
    "serve_salad_onto_plate": "3",
    "add_dressing": "3",
    "action_end": "4",
}

argument_parser = argparse.ArgumentParser(description="Prepare the video and labels of one 50 Salads video.")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()

VIDEO_ID = experiment.VIDEO_ID
VIDEO_PATH = experiment.video_path(VIDEO_ID)
ACTION_LABEL_PATH = ACTION_LABEL_DIRECTORY / f"{VIDEO_ID}.txt"
COARSE_LABEL_PATH = COARSE_LABEL_DIRECTORY / f"{VIDEO_ID}.txt"


def sha256_of_file(path):
    """SHA-256 fingerprint of a file, read in pieces of 1 MB."""
    fingerprint = hashlib.sha256()
    with path.open("rb") as file:
        for piece in iter(lambda: file.read(1024 * 1024), b""):
            fingerprint.update(piece)
    return fingerprint.hexdigest()


def find_file_in_zip(zip_path, wanted_file_name):
    """
    Name inside the zip file of the member called `wanted_file_name`
    (for example "rgb-03-2.txt" is found as "annotations/50salads/groundTruth/rgb-03-2.txt"), or None.
    """
    if not zipfile.is_zipfile(zip_path):
        return None
    with zipfile.ZipFile(zip_path) as archive:
        for member_name in archive.namelist():
            if member_name.split("/")[-1] == wanted_file_name:
                return member_name
    return None


def copy_file_out_of_zip(zip_path, member_name, destination_path):
    """Copy one file out of a zip archive (without unpacking the rest)."""
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member_name) as source, destination_path.open("wb") as destination:
            shutil.copyfileobj(source, destination)


# ---------------------------------------------------------------------------
# 1. The video (from the same mirror as rgb-01-1)
# ---------------------------------------------------------------------------

print(f"Video: {VIDEO_ID}")

if VIDEO_PATH.exists():
    print(f"1. video already there: {VIDEO_PATH}")
else:
    if VIDEO_ID not in MIRROR_VIDEO_FINGERPRINTS:
        raise SystemExit(f"STOP: {VIDEO_ID} is not in the mirror. Choose one of:\n  "
                         + " ".join(MIRROR_VIDEO_FINGERPRINTS))
    video_url = f"{MIRROR_FOLDER_URL}/{VIDEO_ID}.avi"
    print(f"1. downloading {video_url}")
    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    unfinished_path = VIDEO_PATH.with_name(VIDEO_PATH.name + ".part")
    urllib.request.urlretrieve(video_url, unfinished_path)

    # Only keep the file if it is exactly the video we checked.
    if sha256_of_file(unfinished_path) != MIRROR_VIDEO_FINGERPRINTS[VIDEO_ID]:
        unfinished_path.unlink()
        raise SystemExit("STOP: the downloaded file has the wrong SHA-256 fingerprint; it was deleted.")
    unfinished_path.rename(VIDEO_PATH)
    print("   SHA-256 fingerprint checked")

video_reader = cv2.VideoCapture(str(VIDEO_PATH))
frame_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)
video_reader.release()
print(f"   {frame_count} frames at {frames_per_second:.0f} frames/s = {frame_count / frames_per_second:.1f} s")


# ---------------------------------------------------------------------------
# 2. Action labels (one per video frame)
# ---------------------------------------------------------------------------

if ACTION_LABEL_PATH.exists():
    print(f"2. action labels already there: {ACTION_LABEL_PATH}")
else:
    # Use the label archive if it is already on this computer; otherwise download it (a few MB).
    label_archive_path = None
    for zip_path in sorted(DATA_DIRECTORY.rglob("*.zip")):
        if find_file_in_zip(zip_path, "mapping.txt") and find_file_in_zip(zip_path, f"{VIDEO_ID}.txt"):
            label_archive_path = zip_path
            break
    if label_archive_path is None:
        label_archive_path = DOWNLOADS_DIRECTORY / "50salads_annotations.zip"
        print(f"2. downloading {ACTION_LABEL_ARCHIVE_URL}")
        DOWNLOADS_DIRECTORY.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ACTION_LABEL_ARCHIVE_URL, label_archive_path)

    member_name = find_file_in_zip(label_archive_path, f"{VIDEO_ID}.txt")
    if member_name is None:
        raise SystemExit(f"STOP: no labels for {VIDEO_ID} in {label_archive_path}")
    copy_file_out_of_zip(label_archive_path, member_name, ACTION_LABEL_PATH)
    print(f"2. action labels saved: {ACTION_LABEL_PATH}")

action_label_rows = experiment.read_label_rows(ACTION_LABEL_PATH)        # one action name per frame
print(f"   {len(action_label_rows)} label rows (the video has {frame_count} frames)")


# ---------------------------------------------------------------------------
# 3. Coarse labels (one group number per video frame)
# ---------------------------------------------------------------------------

# Check: the table must reproduce the coarse labels we already use for rgb-01-1.
first_action_path = ACTION_LABEL_DIRECTORY / f"{experiment.DEFAULT_VIDEO_ID}.txt"
first_coarse_path = COARSE_LABEL_DIRECTORY / f"{experiment.DEFAULT_VIDEO_ID}.txt"
if first_action_path.exists() and first_coarse_path.exists():
    rebuilt_rows = [COARSE_GROUP_OF_ACTION[action] for action in experiment.read_label_rows(first_action_path)]
    saved_rows = experiment.read_label_rows(first_coarse_path)
    number_of_different_rows = sum(1 for rebuilt, saved in zip(rebuilt_rows, saved_rows) if rebuilt != saved)
    if number_of_different_rows == 0 and len(rebuilt_rows) == len(saved_rows):
        print(f"3. check: the coarse table reproduces the coarse labels of {experiment.DEFAULT_VIDEO_ID}")
    else:
        print(f"3. WARNING: the coarse table differs from the coarse labels of {experiment.DEFAULT_VIDEO_ID} "
              f"in {number_of_different_rows} rows. Please report this.")

if COARSE_LABEL_PATH.exists():
    print(f"3. coarse labels already there: {COARSE_LABEL_PATH}")
else:
    unknown_actions = sorted(set(action_label_rows) - set(COARSE_GROUP_OF_ACTION))
    if unknown_actions:
        raise SystemExit(f"STOP: no coarse group for {unknown_actions}. Add them to COARSE_GROUP_OF_ACTION.")
    coarse_label_rows = [COARSE_GROUP_OF_ACTION[action] for action in action_label_rows]   # one group per frame
    COARSE_LABEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    COARSE_LABEL_PATH.write_text("\n".join(coarse_label_rows) + "\n", encoding="utf-8")
    print(f"3. coarse labels saved: {COARSE_LABEL_PATH}")


# ---------------------------------------------------------------------------
# 4. Summary: segments and boundaries
# ---------------------------------------------------------------------------

annotations = experiment.load_annotations(VIDEO_ID)
coarse_boundary_times = annotations["coarse_boundary_times"]

print("\nSegments (>>> = coarse boundary):")
for segment in annotations["action_segments"]:
    starts_coarse = any(abs(segment["start_seconds"] - time) < 1e-6 for time in coarse_boundary_times)
    group_number = COARSE_GROUP_OF_ACTION[segment["label"]]
    print(f"  {'>>>' if starts_coarse else '   '} {segment['start_seconds']:7.2f} - {segment['end_seconds']:7.2f} s  "
          f"{segment['label']:26s} {experiment.COARSE_GROUP_NAMES[group_number]}")

print(f"\nAction boundaries: {len(annotations['action_boundary_times'])} | "
      f"coarse boundaries: {len(coarse_boundary_times)} at {[round(time, 2) for time in coarse_boundary_times]} s")
print(f"PASS: {VIDEO_ID} is ready.")
print(f"Next: python -I scripts/extract_vjepa_embeddings.py --video-id {VIDEO_ID}")
