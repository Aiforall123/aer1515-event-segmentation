"""
Extract V-JEPA 2 REGION embeddings, so surprise can be measured per image
region instead of for the whole image at once.

Why?
----
extract_video_embeddings.py averages all 8192 token vectors of a clip into
ONE vector. A change confined to the hands (for example picking up the oil
bottle instead of the vinegar bottle) then barely moves the average, because
most tokens show the unchanged counter. Keeping one vector per region lets
us test that explanation directly (see evaluate_patch_surprise.py).

How the tokens are arranged
---------------------------
For a clip of M frames, V-JEPA 2 returns (1, N, 1024) tokens with
N = (M / 2) x 16 x 16: each token covers 2 frames x 16 x 16 pixels of the
256 x 256 crop. For every clip we:
    1. reshape the tokens to             (M / 2, 16, 16, 1024)
    2. average over time                 (16, 16, 1024)
    3. average 2 x 2 neighbouring patches (8, 8, 1024) = 64 regions of 32 x 32 pixels
Averaging the 64 regions gives exactly the usual clip embedding; we use that
as a check against the existing embedding files.

The same video frames, sampling (16 frames/s), preprocessing, model and
timestamps are used as in extract_video_embeddings.py.

Run (GPU; about 25 minutes on an RTX 4070 laptop for the default M = 4, 16, 64):
    python -I scripts/extract_patch_embeddings.py
    python -I scripts/extract_patch_embeddings.py --window-lengths 4 8 16 32 64

Output, one file per window length M:
    outputs/embeddings/rgb-01-1_vjepa2_regions8x8_M{M}_step4.npz
        region_embeddings (1543, 64, 1024) float16, timestamps (1543,), config_json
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

# Used only if the existing embedding file does not record the model it used.
DEFAULT_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"

LONGEST_WINDOW = 64            # the first embedding needs 64 sampled frames, as in all other files
TUBELET_FRAMES = 2             # each V-JEPA 2 token covers 2 frames
PATCHES_PER_SIDE = 16          # 256 / 16 pixels
REGIONS_PER_SIDE = experiment.REGION_GRID_SIZE                  # 8
PATCHES_PER_REGION_SIDE = PATCHES_PER_SIDE // REGIONS_PER_SIDE  # 2

VIDEO_PATH = experiment.video_path()
REFERENCE_EMBEDDING_PATH = experiment.embedding_path("vjepa2", LONGEST_WINDOW)

argument_parser = argparse.ArgumentParser(description="Extract V-JEPA 2 region embeddings.")
argument_parser.add_argument("--window-lengths", type=int, nargs="+", default=[4, 16, 64],
                             help="window lengths M in sampled frames (even numbers up to 64)")
experiment.add_video_id_argument(argument_parser)
arguments = argument_parser.parse_args()
WINDOW_LENGTHS = sorted(set(arguments.window_lengths))

for window_length in WINDOW_LENGTHS:
    if window_length % TUBELET_FRAMES != 0 or not 2 <= window_length <= LONGEST_WINDOW:
        raise SystemExit(f"STOP: M={window_length} must be an even number between 2 and {LONGEST_WINDOW}.")


def tokens_to_region_embeddings(token_features, window_length):
    """
    Turn the encoder tokens of one clip into one vector per region.

    Input:  token_features, shape (1, N, 1024) with N = (M / 2) x 16 x 16
    Output: shape (64, 1024), float32, regions in reading order (row by row)
    """
    temporal_groups = window_length // TUBELET_FRAMES
    tokens = token_features[0].float()                                     # (N, 1024)
    feature_dimension = tokens.shape[1]
    expected_tokens = temporal_groups * PATCHES_PER_SIDE * PATCHES_PER_SIDE
    if tokens.shape[0] != expected_tokens:
        raise SystemExit(f"STOP: expected {expected_tokens} tokens for M={window_length}, got {tokens.shape[0]}.")

    # Token order is time first, then row, then column.
    grid = tokens.reshape(temporal_groups, PATCHES_PER_SIDE, PATCHES_PER_SIDE, feature_dimension)  # (M/2, 16, 16, D)
    spatial = grid.mean(dim=0)                                             # (16, 16, D)

    # Average 2 x 2 blocks of patches: (8, 2, 8, 2, D) -> mean over the two "2" axes -> (8, 8, D).
    blocks = spatial.reshape(REGIONS_PER_SIDE, PATCHES_PER_REGION_SIDE,
                             REGIONS_PER_SIDE, PATCHES_PER_REGION_SIDE, feature_dimension)
    regions = blocks.mean(dim=(1, 3))                                      # (8, 8, D)
    return regions.reshape(REGIONS_PER_SIDE * REGIONS_PER_SIDE, feature_dimension)   # (64, D)


# ---------------------------------------------------------------------------
# 1. Reference timestamps and the model that made the existing embeddings
# ---------------------------------------------------------------------------

reference_embeddings, reference_timestamps = experiment.load_embeddings(REFERENCE_EMBEDDING_PATH)
number_of_timestamps = reference_timestamps.shape[0]                     # 1543

reference_config = {}
with np.load(REFERENCE_EMBEDDING_PATH, allow_pickle=False) as saved_file:
    if "config_json" in saved_file:
        reference_config = json.loads(saved_file["config_json"].item())
model_id = reference_config.get("model_id", DEFAULT_MODEL_ID)
model_revision = reference_config.get("model_revision", DEFAULT_MODEL_REVISION)

# Existing whole-clip embeddings for the same M, used for the consistency check.
existing_embeddings = {}
for window_length in WINDOW_LENGTHS:
    existing_path = experiment.embedding_path("vjepa2", window_length)
    if existing_path.exists():
        existing_embeddings[window_length] = experiment.load_embeddings(existing_path)[0]   # (1543, 1024)
rows_to_check = [0, number_of_timestamps // 2, number_of_timestamps - 1]


# ---------------------------------------------------------------------------
# 2. Load V-JEPA 2
# ---------------------------------------------------------------------------

if not torch.cuda.is_available():
    raise SystemExit("STOP: no GPU found. This step needs the GPU.")
print("GPU:", torch.cuda.get_device_name(0))
print(f"Model: {model_id} (revision {model_revision})")
print(f"Window lengths: {WINDOW_LENGTHS} | regions: {REGIONS_PER_SIDE} x {REGIONS_PER_SIDE}")

video_processor = AutoVideoProcessor.from_pretrained(model_id, revision=model_revision)
model = AutoModel.from_pretrained(model_id, revision=model_revision,
                                  attn_implementation="sdpa", dtype=torch.float32).to("cuda")
model.eval()
model.requires_grad_(False)


# ---------------------------------------------------------------------------
# 3. Read the video once; run every window length at every timestamp
# ---------------------------------------------------------------------------

video_reader = cv2.VideoCapture(str(VIDEO_PATH))
if not video_reader.isOpened():
    raise SystemExit(f"STOP: could not open {VIDEO_PATH}")
source_frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)            # 30.0

frame_buffer = deque(maxlen=LONGEST_WINDOW)     # the latest 64 preprocessed frames, each (3, 256, 256)
index_buffer = deque(maxlen=LONGEST_WINDOW)     # their decoded frame numbers
pending_frames = []                             # up to 4 new RGB frames waiting for preprocessing
pending_indices = []

regions_by_window = {window_length: [] for window_length in WINDOW_LENGTHS}   # lists of (64, D) arrays
collected_timestamps = []
decoded_frame_count = 0
sample_count = 0
next_sampled_frame_index = 0
start_clock = time.perf_counter()
progress_bar = tqdm(total=number_of_timestamps, unit="timestamp")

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

            # Keep this frame (same 16 frames/s rule as the other scripts). OpenCV gives BGR.
            pending_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))   # (480, 640, 3)
            pending_indices.append(frame_index)
            sample_count += 1
            next_sampled_frame_index = int(np.rint(
                sample_count * source_frames_per_second / experiment.SAMPLED_FRAMES_PER_SECOND
            ))
            if len(pending_frames) < experiment.STEP_IN_SAMPLED_FRAMES:
                continue

            # Preprocess the 4 new frames: resize, centre crop 256 x 256, normalize.
            batch = torch.from_numpy(np.stack(pending_frames)).permute(0, 3, 1, 2).contiguous()  # (4, 3, 480, 640)
            processed = video_processor(videos=batch, do_sample_frames=False,
                                        return_tensors="pt")["pixel_values_videos"]              # (1, 4, 3, 256, 256)
            frame_buffer.extend(processed[0].to("cuda").unbind(dim=0))
            index_buffer.extend(pending_indices)
            pending_frames = []
            pending_indices = []

            if len(frame_buffer) < LONGEST_WINDOW:
                continue

            full_window = torch.stack(list(frame_buffer))                    # (64, 3, 256, 256)
            for window_length in WINDOW_LENGTHS:
                # The most recent M frames: every window ends at the same frame.
                model_input = full_window[-window_length:].unsqueeze(0)      # (1, M, 3, 256, 256)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    token_features = model(pixel_values_videos=model_input,
                                           skip_predictor=True).last_hidden_state   # (1, N, 1024)
                region_embeddings = tokens_to_region_embeddings(token_features, window_length)   # (64, 1024)

                # Check: the average of the 64 regions must equal the usual clip embedding.
                row = len(collected_timestamps)
                if window_length in existing_embeddings and row in rows_to_check:
                    whole_clip = region_embeddings.mean(dim=0).cpu().numpy()                 # (1024,)
                    difference = np.max(np.abs(whole_clip - existing_embeddings[window_length][row]))
                    if difference > 1e-3:
                        raise SystemExit(f"STOP: M={window_length} row {row} differs from the existing "
                                         f"embedding by {difference:.6f}.")
                    progress_bar.write(f"PASS: M={window_length} row {row}: mean of regions matches the "
                                       f"existing embedding (max difference {difference:.2e})")

                regions_by_window[window_length].append(
                    region_embeddings.cpu().numpy().astype(np.float16)
                )
            collected_timestamps.append(index_buffer[-1] / source_frames_per_second)
            progress_bar.update(1)
finally:
    progress_bar.close()
    video_reader.release()

collected_timestamps = np.array(collected_timestamps)                       # (1543,)
if collected_timestamps.shape != reference_timestamps.shape or not np.allclose(
        collected_timestamps, reference_timestamps):
    raise SystemExit("STOP: timestamps differ from the existing V-JEPA 2 embeddings; nothing was saved.")
print("PASS: timestamps match the existing V-JEPA 2 embeddings.")


# ---------------------------------------------------------------------------
# 4. Save one file per window length
# ---------------------------------------------------------------------------

experiment.EMBEDDING_DIRECTORY.mkdir(parents=True, exist_ok=True)
for window_length in WINDOW_LENGTHS:
    region_array = np.stack(regions_by_window[window_length])               # (1543, 64, 1024)
    config = {
        "model_id": model_id,
        "model_revision": model_revision,
        "window_length_sampled_frames": window_length,
        "regions": f"{REGIONS_PER_SIDE} x {REGIONS_PER_SIDE} grid over the 256 x 256 crop, row by row",
        "pooling": "tokens averaged over time, then over 2 x 2 neighbouring patches",
        "autocast_dtype": "bfloat16",
        "stored_dtype": "float16",
        "sample_fps": experiment.SAMPLED_FRAMES_PER_SECOND,
        "source_fps": source_frames_per_second,
    }
    output_path = experiment.region_embedding_path(window_length)
    np.savez_compressed(output_path, region_embeddings=region_array,
                        timestamps=collected_timestamps, config_json=json.dumps(config))
    print(f"M={window_length:2d}: region embeddings {region_array.shape}; saved {output_path}")

print(f"Elapsed time: {(time.perf_counter() - start_clock) / 60:.1f} minutes")
print(f"Peak PyTorch GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
print("PASS: region embeddings extracted.")
print("Next: python -I scripts/evaluate_patch_surprise.py")
