"""
Extract DINOv2 image embeddings for the 50 Salads video, at exactly the same
timestamps as our V-JEPA 2 embeddings, so both can be compared with the same
surprise code and the same evaluation.

Why DINOv2?
-----------
Our teammate also tried DINO features, and the TA asked why we only use
V-JEPA 2. DINOv2 is a strong IMAGE model: it looks at one frame at a time and
has no notion of motion. Comparing it with V-JEPA 2 (a VIDEO model) tells us
how much the video model's temporal information actually helps.

What it does
------------
1. Reads the video and keeps frames at 16 frames/second, using exactly the
   same sampling rule as the V-JEPA 2 extraction (about 6233 frames).
2. Runs DINOv2 on every kept frame -> one 768-number embedding per frame
   (the [CLS] token after the final layer norm).
3. For each V-JEPA 2 timestamp and each window length M, averages the
   embeddings of the last M frames ending at that timestamp.
   M = 1 means "just the current frame".
4. Saves files with the same layout as the V-JEPA 2 files:
       outputs/embeddings/<video id>_dinov2_M{M}_step4.npz
       (keys: embeddings (1543, 768) for rgb-01-1, timestamps (1543,), config_json)

Run (needs the V-JEPA 2 file <video id>_M64_step4.npz for the timestamps):
    python -I scripts/extract_dino_frame_embeddings.py
    python -I scripts/extract_dino_frame_embeddings.py --video-id rgb-03-2

The first run downloads the model (about 350 MB) into models/huggingface.
"""

import os
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

# Keep downloaded model weights inside the project, in the same place as V-JEPA 2.
# This must be set BEFORE transformers is imported.
os.environ.setdefault("HF_HOME", str(PROJECT_DIRECTORY / "models" / "huggingface"))

import json
import sys
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

# "python -I" does not add the scripts folder to Python's search path,
# so we add it ourselves to be able to import experiment_helpers.py.
SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
import experiment_helpers as experiment


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODEL_ID = "facebook/dinov2-base"     # ViT-B/14, 768 features per image
FEATURE_SET_NAME = "dinov2"
WINDOW_LENGTHS = experiment.FEATURE_SETS[FEATURE_SET_NAME]["window_lengths"]   # [1, 4, 8, 16, 32, 64]

# How many frames go through the model at once. Lower it if you run out of GPU memory.
BATCH_SIZE = 64

experiment.accept_video_id_option_only("Extract DINOv2 embeddings at the V-JEPA 2 timestamps.")
VIDEO_PATH = experiment.video_path()
REFERENCE_EMBEDDING_PATH = experiment.embedding_path("vjepa2", 64)
FRAME_FEATURES_PATH = (
    experiment.EMBEDDING_DIRECTORY / f"{experiment.VIDEO_ID}_dinov2_frames_16fps.npz"
)


# ---------------------------------------------------------------------------
# 1. Timestamps we must match (from the V-JEPA 2 M=64 file)
# ---------------------------------------------------------------------------

reference_embeddings, reference_timestamps = experiment.load_embeddings(REFERENCE_EMBEDDING_PATH)
number_of_timestamps = reference_timestamps.shape[0]                 # 1543
print(f"Matching {number_of_timestamps} V-JEPA 2 timestamps "
      f"({reference_timestamps[0]:.3f}-{reference_timestamps[-1]:.3f} s).")


# ---------------------------------------------------------------------------
# 2. Load DINOv2
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("Warning: no GPU found; running on the CPU will be much slower.")

print(f"Model download cache: {os.environ['HF_HOME']}")
print(f"Loading {MODEL_ID}...", flush=True)
image_processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).to(device)
model.eval()
model.requires_grad_(False)


@torch.inference_mode()
def embed_frames(rgb_frames):
    """
    Turn a list of video frames into DINOv2 embeddings.

    Input:  rgb_frames, a Python list of B frames, each shape (480, 640, 3), uint8, RGB
    Output: NumPy array, shape (B, 768), float32
    """
    # The processor resizes, centre-crops and normalizes each frame.
    processed = image_processor(images=rgb_frames, return_tensors="pt")
    pixel_values = processed["pixel_values"].to(device)          # (B, 3, 224, 224)
    assert pixel_values.ndim == 4 and pixel_values.shape[1] == 3, pixel_values.shape

    # Mixed precision on the GPU saves memory and time.
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        model_output = model(pixel_values=pixel_values)

    # pooler_output = the [CLS] token after the final layer norm: one vector per frame.
    frame_embeddings = model_output.pooler_output.float()         # (B, 768)
    return frame_embeddings.cpu().numpy()


# ---------------------------------------------------------------------------
# 3. Read the video, keep frames at 16 frames/s, embed them in batches
# ---------------------------------------------------------------------------

video_reader = cv2.VideoCapture(str(VIDEO_PATH))
if not video_reader.isOpened():
    raise SystemExit(f"STOP: could not open {VIDEO_PATH}")

source_frames_per_second = video_reader.get(cv2.CAP_PROP_FPS)       # 30.0
reported_frame_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
expected_sampled_frames = int(reported_frame_count * experiment.SAMPLED_FRAMES_PER_SECOND
                              / source_frames_per_second) + 1

embedding_batches = []           # list of arrays, each (batch size, 768)
sampled_frame_indices = []       # list of ints: which decoded frame each embedding came from
pending_frames = []              # frames waiting to be embedded (up to BATCH_SIZE)

decoded_frame_count = 0
sample_count = 0
next_sampled_frame_index = 0     # same sampling rule as the V-JEPA 2 extraction
start_clock = time.perf_counter()
progress_bar = tqdm(total=expected_sampled_frames, unit="frame", desc="DINOv2")

try:
    while True:
        success, frame_bgr = video_reader.read()
        if not success:
            break
        frame_index = decoded_frame_count
        decoded_frame_count += 1

        if frame_index != next_sampled_frame_index:
            continue

        # Keep this frame. OpenCV gives BGR colors; the model expects RGB.
        pending_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))   # (480, 640, 3)
        sampled_frame_indices.append(frame_index)

        # Next frame to keep: the decoded frame closest to (sample_count / 16) seconds.
        sample_count += 1
        next_sampled_frame_index = int(np.rint(
            sample_count * source_frames_per_second / experiment.SAMPLED_FRAMES_PER_SECOND
        ))

        if len(pending_frames) == BATCH_SIZE:
            embedding_batches.append(embed_frames(pending_frames))
            progress_bar.update(len(pending_frames))
            pending_frames = []

    # Embed the last, possibly smaller, batch.
    if len(pending_frames) > 0:
        embedding_batches.append(embed_frames(pending_frames))
        progress_bar.update(len(pending_frames))
finally:
    progress_bar.close()
    video_reader.release()

frame_embeddings = np.concatenate(embedding_batches, axis=0)          # (6233, 768)
sampled_frame_indices = np.array(sampled_frame_indices, dtype=np.int64)  # (6233,)
sampled_frame_times = sampled_frame_indices / source_frames_per_second   # (6233,)

assert frame_embeddings.shape[0] == sampled_frame_indices.shape[0]
assert np.isfinite(frame_embeddings).all(), "DINOv2 produced NaN or infinite values."

print(f"Decoded video frames: {decoded_frame_count}")
print(f"Frame embeddings: {frame_embeddings.shape} "
      f"({(time.perf_counter() - start_clock) / 60:.2f} minutes)")

experiment.EMBEDDING_DIRECTORY.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    FRAME_FEATURES_PATH,
    frame_embeddings=frame_embeddings.astype(np.float32),
    sampled_frame_indices=sampled_frame_indices,
    sampled_frame_times=sampled_frame_times,
    model_id=MODEL_ID,
)
print(f"Saved per-frame embeddings: {FRAME_FEATURES_PATH}")


# ---------------------------------------------------------------------------
# 4. Average the last M frame embeddings at every V-JEPA 2 timestamp
# ---------------------------------------------------------------------------

# Each V-JEPA 2 timestamp is the time of the LAST frame in its clip.
# Convert it back to that frame's index: time x 30 frames/s.
end_frame_indices = np.rint(reference_timestamps * source_frames_per_second).astype(np.int64)  # (1543,)

# Position of each end frame inside our list of sampled frames.
end_positions = np.searchsorted(sampled_frame_indices, end_frame_indices)                   # (1543,)
if end_positions.max() >= len(sampled_frame_indices) or not np.array_equal(
    sampled_frame_indices[end_positions], end_frame_indices
):
    raise SystemExit("STOP: the V-JEPA 2 timestamps do not match our sampled frames; "
                     "the two sampling schedules differ.")
print("PASS: every V-JEPA 2 timestamp matches one of our sampled frames.")

feature_dimension = frame_embeddings.shape[1]

for window_length in WINDOW_LENGTHS:
    if end_positions.min() - window_length + 1 < 0:
        raise SystemExit(f"STOP: not enough frames before the first timestamp for M={window_length}.")

    window_embeddings = np.empty((number_of_timestamps, feature_dimension), dtype=np.float32)  # (1543, 768)
    for timestamp_index in range(number_of_timestamps):
        last_position = end_positions[timestamp_index]
        first_position = last_position - window_length + 1
        frames_in_window = frame_embeddings[first_position:last_position + 1]   # (M, 768)
        window_embeddings[timestamp_index] = frames_in_window.mean(axis=0)      # (768,)

    config = {
        "model_id": MODEL_ID,
        "embedding": "pooler_output ([CLS] token after final layer norm), float32",
        "window_length_sampled_frames": window_length,
        "window_meaning": "mean of the per-frame embeddings of the last M sampled frames",
        "sample_fps": experiment.SAMPLED_FRAMES_PER_SECOND,
        "source_fps": source_frames_per_second,
        "timestamps_copied_from": REFERENCE_EMBEDDING_PATH.name,
        "annotation_alignment_status": "provisional",
    }
    output_path = experiment.embedding_path(FEATURE_SET_NAME, window_length)
    np.savez_compressed(
        output_path,
        embeddings=window_embeddings,
        timestamps=reference_timestamps,
        config_json=json.dumps(config),
    )
    print(f"M={window_length:2d}: embeddings {window_embeddings.shape}; saved {output_path}")

if device == "cuda":
    print(f"Peak PyTorch GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
print("PASS: DINOv2 embeddings extracted at the V-JEPA 2 timestamps.")
print(f"Next: python -I scripts/make_final_results.py{experiment.VIDEO_ID_OPTION} --with-videos")
