"""
Extract ALL V-JEPA 2 embeddings of one video, in a single pass over the video.

For the first video (rgb-01-1) the embeddings were made step by step by four
scripts (extract_video_embeddings.py, extract_short_window_embeddings.py,
extract_patch_embeddings.py, ...). This script does the same work for ANY
video with one command, using the same frames, preprocessing and model.

What is computed
----------------
Frames are sampled at 16 frames/s. Every 4 sampled frames (0.25 s) is one
TIMESTAMP. At every timestamp, for every window length M = 4, 8, 16, 32, 64,
the frozen V-JEPA 2 encoder looks at the most recent M frames and returns
(M / 2) x 16 x 16 token vectors of 1024 numbers. From these tokens we save:

1. the CLIP embedding: the average of all tokens                 (1024,)
       outputs/embeddings/<video id>_M{M}_step4.npz
       keys: embeddings (T, 1024) float32, timestamps (T,), config_json

2. the REGION embeddings, for M = 4, 16, 64: tokens averaged over time and
   over 2 x 2 neighbouring patches, giving an 8 x 8 grid       (64, 1024)
       outputs/embeddings/<video id>_vjepa2_regions8x8_M{M}_step4.npz
       keys: region_embeddings (T, 64, 1024) float16, timestamps (T,), config_json

T is the number of timestamps (1543 for rgb-01-1). The first timestamp is the
moment 64 sampled frames are available (about 3.9 s), as in all other files.

Run (GPU; about 30 minutes on an RTX 4070 laptop for a 6.5-minute video):
    python -I scripts/extract_vjepa_embeddings.py --video-id rgb-03-2
"""

import os
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

# Keep downloaded model weights inside the project (same place as the other scripts).
# This must be set BEFORE transformers is imported.
os.environ.setdefault("HF_HOME", str(PROJECT_DIRECTORY / "models" / "huggingface"))

import argparse
from collections import deque
import json
import sys
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoVideoProcessor

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"

CLIP_WINDOW_LENGTHS = experiment.FEATURE_SETS["vjepa2"]["window_lengths"]    # [4, 8, 16, 32, 64]
REGION_WINDOW_LENGTHS = [4, 16, 64]            # region embeddings are large, so only three window lengths
LONGEST_WINDOW = max(CLIP_WINDOW_LENGTHS)      # 64: the first timestamp needs 64 sampled frames

TUBELET_FRAMES = 2             # each V-JEPA 2 token covers 2 frames
PATCHES_PER_SIDE = 16          # 256 / 16 pixels
REGIONS_PER_SIDE = experiment.REGION_GRID_SIZE                  # 8
PATCHES_PER_REGION_SIDE = PATCHES_PER_SIDE // REGIONS_PER_SIDE  # 2

argument_parser = argparse.ArgumentParser(description="Extract all V-JEPA 2 embeddings of one video.")
experiment.add_video_id_argument(argument_parser)
argument_parser.add_argument("--overwrite", action="store_true",
                             help="replace embedding files that already exist")
argument_parser.add_argument("--allow-cpu", action="store_true",
                             help="run without a GPU (extremely slow; only for testing)")
arguments = argument_parser.parse_args()

VIDEO_ID = experiment.VIDEO_ID
VIDEO_PATH = experiment.video_path(VIDEO_ID)


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def tokens_to_region_embeddings(tokens, window_length):
    """
    Turn the encoder tokens of one clip into one vector per image region.

    Input:  tokens, shape (N, 1024) with N = (M / 2) x 16 x 16; order: time, row, column
    Output: shape (64, 1024), regions in reading order (row by row)
    """
    temporal_groups = window_length // TUBELET_FRAMES
    feature_dimension = tokens.shape[1]

    grid = tokens.reshape(temporal_groups, PATCHES_PER_SIDE, PATCHES_PER_SIDE, feature_dimension)  # (M/2, 16, 16, D)
    spatial = grid.mean(dim=0)                                             # (16, 16, D)

    # Average 2 x 2 blocks of patches: (8, 2, 8, 2, D) -> mean over the two "2" axes -> (8, 8, D).
    blocks = spatial.reshape(REGIONS_PER_SIDE, PATCHES_PER_REGION_SIDE,
                             REGIONS_PER_SIDE, PATCHES_PER_REGION_SIDE, feature_dimension)
    regions = blocks.mean(dim=(1, 3))                                      # (8, 8, D)
    return regions.reshape(REGIONS_PER_SIDE * REGIONS_PER_SIDE, feature_dimension)   # (64, D)


def extract_embeddings(video_path):
    """
    Read a video once and compute the embeddings at every timestamp.

    Returns:
        clip_embeddings:   dictionary {M: array (T, 1024) float32}
        region_embeddings: dictionary {M: array (T, 64, 1024) float16}, for REGION_WINDOW_LENGTHS
        timestamps:        array (T,), seconds; time of the LAST frame of each clip
        source_frames_per_second: frame rate of the video file (30.0)
    """
    video_reader = cv2.VideoCapture(str(video_path))
    if not video_reader.isOpened():
        raise SystemExit(f"STOP: could not open {video_path}")
    source_frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)            # 30.0
    reported_frame_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))

    # Expected number of timestamps, only for the progress bar.
    expected_samples = int(reported_frame_count * experiment.SAMPLED_FRAMES_PER_SECOND / source_frames_per_second)
    expected_rows = max(0, (expected_samples - LONGEST_WINDOW) // experiment.STEP_IN_SAMPLED_FRAMES + 1)

    frame_buffer = deque(maxlen=LONGEST_WINDOW)     # the latest 64 preprocessed frames, each (3, 256, 256)
    index_buffer = deque(maxlen=LONGEST_WINDOW)     # their frame numbers in the video file
    pending_frames = []                             # up to 4 new RGB frames waiting for preprocessing
    pending_indices = []

    clip_lists = {window_length: [] for window_length in CLIP_WINDOW_LENGTHS}       # lists of (1024,) arrays
    region_lists = {window_length: [] for window_length in REGION_WINDOW_LENGTHS}   # lists of (64, 1024) arrays
    timestamps = []
    decoded_frame_count = 0
    sample_count = 0
    next_sampled_frame_index = 0
    progress_bar = tqdm(total=expected_rows, unit="timestamp")

    try:
        with torch.inference_mode():
            while True:
                success, frame_bgr = video_reader.read()
                if not success:
                    break
                frame_index = decoded_frame_count
                decoded_frame_count += 1
                if frame_index != next_sampled_frame_index:
                    continue

                # This frame is one of the 16 frames/s samples.
                sample_count += 1
                next_sampled_frame_index = int(np.rint(
                    sample_count * source_frames_per_second / experiment.SAMPLED_FRAMES_PER_SECOND
                ))

                # OpenCV gives BGR; the model expects RGB.
                pending_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))   # (480, 640, 3)
                pending_indices.append(frame_index)
                if len(pending_frames) < experiment.STEP_IN_SAMPLED_FRAMES:
                    continue

                # Preprocess the 4 new frames: resize, centre crop 256 x 256, normalize.
                batch = torch.from_numpy(np.stack(pending_frames)).permute(0, 3, 1, 2).contiguous()  # (4, 3, 480, 640)
                processed = video_processor(videos=batch, do_sample_frames=False,
                                            return_tensors="pt")["pixel_values_videos"]              # (1, 4, 3, 256, 256)
                frame_buffer.extend(processed[0].to(device).unbind(dim=0))
                index_buffer.extend(pending_indices)
                pending_frames = []
                pending_indices = []

                if len(frame_buffer) < LONGEST_WINDOW:
                    continue

                # One timestamp: run the encoder once per window length.
                full_window = torch.stack(list(frame_buffer))                    # (64, 3, 256, 256)
                for window_length in CLIP_WINDOW_LENGTHS:
                    # The most recent M frames: every window ends at the same frame.
                    model_input = full_window[-window_length:].unsqueeze(0)      # (1, M, 3, 256, 256)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                        token_features = model(pixel_values_videos=model_input,
                                               skip_predictor=True).last_hidden_state   # (1, N, 1024)
                    tokens = token_features[0].float()                           # (N, 1024)

                    expected_tokens = (window_length // TUBELET_FRAMES) * PATCHES_PER_SIDE * PATCHES_PER_SIDE
                    if tokens.shape[0] != expected_tokens:
                        raise SystemExit(f"STOP: expected {expected_tokens} tokens for M={window_length}, "
                                         f"got {tokens.shape[0]}.")

                    clip_lists[window_length].append(tokens.mean(dim=0).cpu().numpy())   # (1024,)
                    if window_length in REGION_WINDOW_LENGTHS:
                        region_lists[window_length].append(
                            tokens_to_region_embeddings(tokens, window_length).cpu().numpy().astype(np.float16)
                        )                                                        # (64, 1024)

                timestamps.append(index_buffer[-1] / source_frames_per_second)
                progress_bar.update(1)
    finally:
        progress_bar.close()
        video_reader.release()

    if len(timestamps) == 0:
        raise SystemExit(f"STOP: {video_path.name} is too short: no timestamp could be computed.")

    clip_embeddings = {window_length: np.stack(vectors).astype(np.float32)       # (T, 1024)
                       for window_length, vectors in clip_lists.items()}
    region_embeddings = {window_length: np.stack(vectors)                        # (T, 64, 1024)
                         for window_length, vectors in region_lists.items()}
    return clip_embeddings, region_embeddings, np.array(timestamps), source_frames_per_second


# ---------------------------------------------------------------------------
# 1. Check the inputs and outputs before loading the model
# ---------------------------------------------------------------------------

if not VIDEO_PATH.exists():
    raise SystemExit(f"STOP: missing video {VIDEO_PATH}\n"
                     f"Run first: python -I scripts/prepare_video_and_labels.py --video-id {VIDEO_ID}")

output_paths = [experiment.embedding_path("vjepa2", window_length) for window_length in CLIP_WINDOW_LENGTHS]
output_paths += [experiment.region_embedding_path(window_length) for window_length in REGION_WINDOW_LENGTHS]
existing_outputs = [path.name for path in output_paths if path.exists()]
if existing_outputs and not arguments.overwrite:
    raise SystemExit("STOP: these embedding files already exist (add --overwrite to replace them):\n  "
                     + "\n  ".join(existing_outputs))


# ---------------------------------------------------------------------------
# 2. Load V-JEPA 2
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
elif arguments.allow_cpu:
    device = "cpu"
    print("WARNING: no GPU found; running on the CPU (--allow-cpu).")
else:
    raise SystemExit("STOP: no GPU found. This step needs the GPU.")

print(f"Video: {VIDEO_ID}")
print(f"Model: {MODEL_ID} (revision {MODEL_REVISION})")
print(f"Clip embeddings for M = {CLIP_WINDOW_LENGTHS}; region embeddings for M = {REGION_WINDOW_LENGTHS}")

video_processor = AutoVideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                  attn_implementation="sdpa", dtype=torch.float32).to(device)
model.eval()
model.requires_grad_(False)
start_clock = time.perf_counter()


# ---------------------------------------------------------------------------
# 3. The video
# ---------------------------------------------------------------------------

print(f"\nExtracting {VIDEO_ID}...")
clip_embeddings, region_embeddings, timestamps, source_frames_per_second = extract_embeddings(VIDEO_PATH)
number_of_timestamps = timestamps.shape[0]
print(f"{number_of_timestamps} timestamps ({timestamps[0]:.3f}-{timestamps[-1]:.3f} s)")


# ---------------------------------------------------------------------------
# 4. Save one file per window length
# ---------------------------------------------------------------------------

shared_config = {
    "video_id": VIDEO_ID,
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "autocast_dtype": "bfloat16" if device == "cuda" else "none (CPU)",
    "sample_fps": experiment.SAMPLED_FRAMES_PER_SECOND,
    "step_sampled_frames": experiment.STEP_IN_SAMPLED_FRAMES,
    "source_fps": source_frames_per_second,
    "timestamp_meaning": "time of the last video frame of each clip",
    "created_by": "extract_vjepa_embeddings.py",
    "annotation_alignment_status": "provisional",
}

experiment.EMBEDDING_DIRECTORY.mkdir(parents=True, exist_ok=True)
for window_length in CLIP_WINDOW_LENGTHS:
    config = dict(shared_config, window_length_sampled_frames=window_length,
                  pooling="mean of all encoder tokens")
    output_path = experiment.embedding_path("vjepa2", window_length)
    np.savez_compressed(output_path, embeddings=clip_embeddings[window_length],        # (T, 1024)
                        timestamps=timestamps, config_json=json.dumps(config))
    print(f"M={window_length:2d}: clip embeddings {clip_embeddings[window_length].shape}; saved {output_path}")

for window_length in REGION_WINDOW_LENGTHS:
    config = dict(shared_config, window_length_sampled_frames=window_length,
                  regions=f"{REGIONS_PER_SIDE} x {REGIONS_PER_SIDE} grid over the 256 x 256 crop, row by row",
                  pooling="tokens averaged over time, then over 2 x 2 neighbouring patches",
                  stored_dtype="float16")
    output_path = experiment.region_embedding_path(window_length)
    np.savez_compressed(output_path, region_embeddings=region_embeddings[window_length],   # (T, 64, 1024)
                        timestamps=timestamps, config_json=json.dumps(config))
    print(f"M={window_length:2d}: region embeddings {region_embeddings[window_length].shape}; saved {output_path}")

print(f"Elapsed time: {(time.perf_counter() - start_clock) / 60:.1f} minutes")
if device == "cuda":
    print(f"Peak PyTorch GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
print("PASS: V-JEPA 2 embeddings extracted.")
print(f"Next: python -I scripts/extract_dino_frame_embeddings.py --video-id {VIDEO_ID}")
