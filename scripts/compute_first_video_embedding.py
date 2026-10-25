"""Compute and save one V-JEPA-2 embedding from the 50 Salads video.

Run from the project folder:
    python -I scripts/compute_first_video_embedding.py

The clip contains 64 sampled frames starting at 30 seconds. Sampling at
16 frames/second covers approximately four seconds of the source video.
The pretrained encoder is frozen: this script does not train a model.
Action and coarse labels are not inputs to the encoder.
"""

from pathlib import Path
import json
import math
import os
import sys
import time


# Keep this project's downloads in a folder owned by the current user.
# The default Hugging Face cache may have been created by a different account.
script_path = Path(__file__).resolve()
project_directory = script_path.parent.parent
model_cache_directory = project_directory / "models/huggingface"
model_cache_directory.mkdir(parents=True, exist_ok=True)
hub_cache_directory = model_cache_directory / "hub"

# Set these BEFORE importing Transformers: Hugging Face reads its cache
# settings when its libraries are imported. These settings affect only this
# Python process and any download helpers it launches.
# HF_HOME: base folder; HF_HUB_CACHE: model files; HF_XET_CACHE: transfer cache.
os.environ["HF_HOME"] = str(model_cache_directory)
os.environ["HF_HUB_CACHE"] = str(hub_cache_directory)
os.environ["HF_XET_CACHE"] = str(model_cache_directory / "xet")

import cv2 as opencv
import numpy
import torch
import transformers
from transformers import AutoModel, AutoVideoProcessor


# 1. Define the video clip and the exact pretrained checkpoint.

VIDEO_IDENTIFIER = "rgb-01-1"
MODEL_IDENTIFIER = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"

NUMBER_OF_FRAMES = 64
SAMPLED_FRAMES_PER_SECOND = 16.0
CLIP_START_SECONDS = 30.0

video_path = project_directory / "data/raw" / f"{VIDEO_IDENTIFIER}.avi"
data_information_path = (
    project_directory / "configs" / f"{VIDEO_IDENTIFIER}_data.json"
)
output_directory = project_directory / "outputs/embeddings"
output_directory.mkdir(parents=True, exist_ok=True)
embedding_path = output_directory / f"{VIDEO_IDENTIFIER}_first_clip.npz"

if not video_path.is_file() or not data_information_path.is_file():
    raise SystemExit("STOP: run download_and_inspect_50salads.py first.")

data_information = json.loads(data_information_path.read_text(encoding="utf-8"))


# 2. Check GPU access before loading the model.

if not torch.cuda.is_available():
    raise SystemExit("STOP: PyTorch cannot access the NVIDIA GPU.")

# BFloat16 uses fewer bits than float32 for many inference operations.
# Your RTX 4070 reported support for this format in the environment check.
if not torch.cuda.is_bf16_supported():
    raise SystemExit("STOP: this configuration requires BFloat16 GPU support.")

print("GPU:", torch.cuda.get_device_name(0))
print("Model download cache:", hub_cache_directory)
free_bytes, total_bytes = torch.cuda.mem_get_info()
print(f"Free GPU memory before model loading: {free_bytes / 1024**3:.2f} GiB")
print(f"Total GPU memory: {total_bytes / 1024**3:.2f} GiB")


# 3. Choose 64 source frames and read them in chronological order.

video_reader = opencv.VideoCapture(str(video_path))
if not video_reader.isOpened():
    video_reader.release()
    raise SystemExit("STOP: OpenCV could not open the video.")

try:
    source_frames_per_second = video_reader.get(opencv.CAP_PROP_FPS)
    if not math.isfinite(source_frames_per_second) or source_frames_per_second <= 0:
        raise SystemExit("STOP: invalid video frame rate.")

    if not math.isclose(source_frames_per_second, data_information["source_fps"]):
        raise SystemExit("STOP: frame rate differs from the recorded data information.")

    # sample_positions: NumPy array, shape (64,), float64.
    # Its values are 0, 1, 2, ..., 63: positions within the sampled clip.
    sample_positions = numpy.arange(NUMBER_OF_FRAMES, dtype=numpy.float64)

    # requested_sample_times: shape (64,), float64, measured in seconds.
    # Example: 30.0, 30.0625, 30.125, ... at 16 samples per second.
    requested_sample_times = (
        CLIP_START_SECONDS + sample_positions / SAMPLED_FRAMES_PER_SECOND
    )

    # desired_frame_positions: shape (64,), float64, measured in source frames.
    # Multiplying seconds by frames/second gives a position in the source video.
    desired_frame_positions = requested_sample_times * source_frames_per_second

    # sampled_frame_indices: shape (64,), int64, using zero-based frame indices.
    # rint rounds to the nearest integer; astype converts the values to integers.
    sampled_frame_indices = numpy.rint(desired_frame_positions).astype(numpy.int64)

    if sampled_frame_indices.shape != (NUMBER_OF_FRAMES,):
        raise SystemExit("STOP: unexpected sampled frame-index dimensions.")

    if sampled_frame_indices[0] < 0:
        raise SystemExit("STOP: the clip cannot start before the video.")

    for sample_index in range(1, NUMBER_OF_FRAMES):
        if sampled_frame_indices[sample_index] <= sampled_frame_indices[sample_index - 1]:
            raise SystemExit("STOP: sampled frame indices must be distinct and increasing.")

    # selected_video_frames is a Python list, eventually containing 64 images.
    # Each image will have shape (480, 640, 3), uint8, RGB channel order.
    selected_video_frames = []
    decoded_frame_index = 0
    next_sample_index = 0

    while next_sample_index < NUMBER_OF_FRAMES:
        frame_was_read, video_frame = video_reader.read()
        if not frame_was_read:
            raise SystemExit("STOP: the video ended before the selected clip was read.")

        if decoded_frame_index == int(sampled_frame_indices[next_sample_index]):
            # video_frame: NumPy array, shape (480, 640, 3), uint8, BGR order.
            if video_frame.shape != (480, 640, 3):
                raise SystemExit(f"STOP: unexpected video shape {video_frame.shape}.")
            if video_frame.dtype != numpy.uint8:
                raise SystemExit("STOP: decoded pixels must have data type uint8.")

            # rgb_frame: same shape and data type, now red, green, blue order.
            # V-JEPA-2 preprocessing expects RGB rather than OpenCV's BGR.
            rgb_frame = opencv.cvtColor(video_frame, opencv.COLOR_BGR2RGB)
            selected_video_frames.append(rgb_frame)
            next_sample_index += 1

        decoded_frame_index += 1
finally:
    video_reader.release()

if len(selected_video_frames) != NUMBER_OF_FRAMES:
    raise SystemExit("STOP: the selected clip must contain exactly 64 frames.")

# nominal_frame_times: NumPy array, shape (64,), float64, seconds.
# These use the selected integer frame indices, so they include rounding.
# They are nominal times based on frame rate, not original sensor timestamps.
nominal_frame_times = sampled_frame_indices / source_frames_per_second

# clip_array: NumPy array, shape (64, 480, 640, 3), uint8.
# stack adds the time axis in front of the individual image dimensions.
clip_array = numpy.stack(selected_video_frames, axis=0)
if clip_array.shape != (64, 480, 640, 3):
    raise SystemExit("STOP: unexpected stacked clip dimensions.")

# clip_tensor: PyTorch tensor, initially shape (64, 480, 640, 3), uint8, CPU.
clip_tensor = torch.from_numpy(clip_array)

# Move the color-channel axis from last to second: (time, channels, height, width).
# New shape: (64, 3, 480, 640). contiguous() arranges the data in that memory order.
clip_tensor = clip_tensor.permute(0, 3, 1, 2).contiguous()
if tuple(clip_tensor.shape) != (64, 3, 480, 640):
    raise SystemExit("STOP: unexpected channel-first clip dimensions.")

print("Sampled clip shape:", tuple(clip_tensor.shape))
print(
    f"Nominal sampled interval: {nominal_frame_times[0]:.3f}"
    f"-{nominal_frame_times[-1]:.3f} seconds"
)


# 4. Apply the checkpoint's video preprocessing.

print("\nLoading the video processor...", flush=True)
video_processor = AutoVideoProcessor.from_pretrained(
    MODEL_IDENTIFIER,
    revision=MODEL_REVISION,
    cache_dir=str(hub_cache_directory),
)

# The checkpoint's processor resizes, center-crops to 256 x 256, and normalizes
# the pixels. We already selected the frames, so disable additional sampling.
processed_inputs = video_processor(
    videos=clip_tensor,
    do_sample_frames=False,
    return_tensors="pt",
)

# processed_clip: float32 tensor, shape (1, 64, 3, 256, 256).
# Axes: batch, time, color channels, height, width. Batch size 1 means one clip.
processed_clip = processed_inputs["pixel_values_videos"]
if tuple(processed_clip.shape) != (1, 64, 3, 256, 256):
    raise SystemExit(f"STOP: unexpected processed shape {tuple(processed_clip.shape)}.")
if not torch.isfinite(processed_clip).all().item():
    raise SystemExit("STOP: preprocessing produced NaN or infinite values.")

# Copy the processed clip to the GPU; its shape stays (1, 64, 3, 256, 256).
processed_clip = processed_clip.to(device="cuda", dtype=torch.float32)
print("Processed input shape:", tuple(processed_clip.shape))


# 5. Load the frozen model and define how one embedding is computed.

print("\nLoading V-JEPA-2; the first run downloads weights...", flush=True)
model = AutoModel.from_pretrained(
    MODEL_IDENTIFIER,
    revision=MODEL_REVISION,
    cache_dir=str(hub_cache_directory),
    attn_implementation="sdpa",
    dtype=torch.float32,
)

# SDPA selects PyTorch's scaled dot-product attention implementation.
# Keep model weights in float32, matching our earlier lab configuration.
model = model.to("cuda")
model.eval()  # Use inference behavior rather than training behavior.
model.requires_grad_(False)  # Model parameters will not receive gradients.


def compute_clip_embedding(pretrained_model, input_clip):
    """Return one pooled feature tensor and the encoder's output shape.

    input_clip: tensor (1, 64, 3, 256, 256) on the GPU.
    Returned embedding: float32 tensor (1, 1024) on the GPU.
    """
    # inference_mode disables gradient tracking and reduces inference overhead.
    with torch.inference_mode():
        # autocast uses BFloat16 where appropriate, reducing memory use.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoder_output = pretrained_model(
                pixel_values_videos=input_clip,
                skip_predictor=True,
            )

        # token_features: floating-point tensor, shape (1, 8192, 1024).
        # There are 8192 spatiotemporal tokens, each represented by 1024 numbers.
        # Token count: (64/2 temporal groups) * (256/16 rows) * (256/16 columns).
        token_features = encoder_output.last_hidden_state
        token_shape = tuple(token_features.shape)
        if token_shape != (1, 8192, 1024):
            raise ValueError(f"Unexpected encoder output shape: {token_shape}")

        # token_features_float: same shape (1, 8192, 1024), converted to float32.
        # Use float32 for the averaging operation to improve numerical precision.
        token_features_float = token_features.float()

        # clip_embedding: shape (1, 1024), float32.
        # Averaging axis 1 combines the 8192 token vectors into one clip vector.
        clip_embedding = token_features_float.mean(dim=1)

    return clip_embedding, token_shape


# 6. Run inference twice and check the result.

print("\nRunning V-JEPA-2...", flush=True)
torch.cuda.synchronize()  # Wait for earlier GPU work before starting the timer.
torch.cuda.reset_peak_memory_stats()
inference_start_time = time.perf_counter()

# first_embedding: tensor, shape (1, 1024), float32, GPU.
first_embedding, encoder_output_shape = compute_clip_embedding(model, processed_clip)

torch.cuda.synchronize()  # GPU work must finish before measuring elapsed time.
inference_seconds = time.perf_counter() - inference_start_time

# repeated_embedding: same shape (1, 1024), computed from the identical input.
repeated_embedding, repeated_output_shape = compute_clip_embedding(model, processed_clip)

if tuple(first_embedding.shape) != (1, 1024):
    raise SystemExit("STOP: the clip embedding must have shape (1, 1024).")
if not torch.isfinite(first_embedding).all().item():
    raise SystemExit("STOP: the embedding contains NaN or infinite values.")

# Check that repeating inference produces closely matching results.
# rtol and atol are the allowed relative and absolute numerical differences.
torch.testing.assert_close(
    first_embedding,
    repeated_embedding,
    rtol=1e-3,
    atol=1e-3,
)

# embedding_difference: tensor, shape (1, 1024), one difference per feature.
embedding_difference = torch.abs(first_embedding - repeated_embedding)
maximum_repeat_difference = embedding_difference.max().item()  # One scalar.

# embedding_array: NumPy array, shape (1, 1024), float32, CPU memory.
embedding_array = first_embedding.cpu().numpy()
peak_allocated_bytes = torch.cuda.max_memory_allocated()

print("Encoder output shape:", encoder_output_shape)
print("Clip embedding shape:", embedding_array.shape)
print("First 8 values:", embedding_array[0, :8].tolist())
print(f"First inference time: {inference_seconds:.3f} seconds")
print(f"Maximum repeat difference: {maximum_repeat_difference:.8f}")
print(f"Peak GPU memory allocated by PyTorch: {peak_allocated_bytes / 1024**3:.2f} GiB")


# 7. Save the embedding, its frame indices, and reproducibility information.

configuration = {
    "model_id": MODEL_IDENTIFIER,
    "model_revision": MODEL_REVISION,
    "video": video_path.relative_to(project_directory).as_posix(),
    "num_frames": NUMBER_OF_FRAMES,
    "sample_fps": SAMPLED_FRAMES_PER_SECOND,
    "source_fps": source_frames_per_second,
    "start_seconds": CLIP_START_SECONDS,
    "autocast_dtype": "bfloat16",
    "model_weight_dtype": "float32",
    "pooling": "mean_over_all_encoder_tokens_float32",
    "timestamp_basis": "decoded_frame_index_divided_by_source_fps",
    "annotation_alignment_status": data_information["annotation_alignment_status"],
    "python_version": sys.version.split()[0],
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
}

# NPZ is a NumPy archive containing named arrays; it is not a model checkpoint.
# Arrays: embedding (1, 1024); frame indices (64,); both time arrays (64,).
# config_json is one scalar string containing our settings as JSON text.
numpy.savez_compressed(
    embedding_path,
    embedding=embedding_array,
    decoded_frame_indices=sampled_frame_indices,
    nominal_frame_times=nominal_frame_times,
    requested_sample_times=requested_sample_times,
    config_json=numpy.array(json.dumps(configuration)),
)

print("\nSaved:", embedding_path)
print("PASS: first local V-JEPA-2 embedding computed.")
