"""Extract one V-JEPA-2 embedding every four sampled video frames.

Run from the project folder:
    python -I scripts/extract_video_embeddings.py

Uses the checkpoint and settings saved by compute_first_video_embedding.py.
The model is frozen. Action and coarse labels are not inputs to the encoder.
Partial files are checkpoints for inspection; automatic resume is not implemented.

Shapes below use this video's settings:
    Original frame:                 (480, 640, 3)
    Four newly sampled RGB frames:  (4, 480, 640, 3)
    Model input:                    (1, 64, 3, 256, 256)
    Encoder token features:         (1, 8192, 1024)
    One clip embedding:             (1024,)
    Final embedding matrix:         (1543, 1024), expected

RGB means red, green, blue. OpenCV initially reads blue, green, red.
Times remain nominal: decoded-frame index divided by source frame rate.
"""

from collections import deque
from pathlib import Path
import json
import os
import sys
import time


# Configure the same writable cache as compute_first_video_embedding.py.
# Set these variables BEFORE importing Transformers and Hugging Face libraries.
project_directory = Path(__file__).resolve().parents[1]
model_cache_directory = project_directory / "models/huggingface"
model_cache_directory.mkdir(parents=True, exist_ok=True)
hub_cache_directory = model_cache_directory / "hub"
os.environ["HF_HOME"] = str(model_cache_directory)
os.environ["HF_HUB_CACHE"] = str(hub_cache_directory)
os.environ["HF_XET_CACHE"] = str(model_cache_directory / "xet")

import cv2 as opencv
import numpy
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModel, AutoVideoProcessor


# 1. Locate the video and the successful single-clip result.
video_name = "rgb-01-1"
video_path = project_directory / "data/raw" / f"{video_name}.avi"
data_information_path = project_directory / "configs" / f"{video_name}_data.json"

output_directory = project_directory / "outputs/embeddings"
output_directory.mkdir(parents=True, exist_ok=True)
reference_path = output_directory / f"{video_name}_first_clip.npz"

frames_to_advance = 4
checkpoint_interval = 100  # Save a partial result every 100 embeddings.

if not video_path.is_file() or not data_information_path.is_file():
    raise SystemExit("STOP: run download_and_inspect_50salads.py first.")
if not reference_path.is_file():
    raise SystemExit("STOP: run compute_first_video_embedding.py first.")

data_information = json.loads(data_information_path.read_text(encoding="utf-8"))
expected_decoded_frame_count = int(data_information["decoded_video_frames"])

with numpy.load(reference_path, allow_pickle=False) as reference_file:
    # Shape: (1, 1024), float32. One embedding from the previous script.
    reference_embedding_matrix = reference_file["embedding"].copy()

    # Shape: (1024,). Remove the first dimension by selecting row 0.
    reference_embedding = reference_embedding_matrix[0]

    # Shape: (64,), int64. Decoded-frame indices used for that embedding.
    reference_frame_indices = reference_file["decoded_frame_indices"].copy()

    # A JSON string containing the previous model and sampling settings.
    reference_configuration_text = reference_file["config_json"].item()
    reference_configuration = json.loads(reference_configuration_text)

frames_per_window = int(reference_configuration["num_frames"])  # 64
sampled_frame_rate = float(reference_configuration["sample_fps"])  # 16
model_name = reference_configuration["model_id"]
model_revision = reference_configuration["model_revision"]

# We add four frames at a time; 64 is divisible by four.
assert frames_per_window % frames_to_advance == 0
assert frames_per_window == 64, "This pilot uses 64-frame encoder windows."
assert sampled_frame_rate == 16.0, "This pilot samples 16 frames per second."
assert reference_embedding_matrix.shape == (1, 1024)
assert reference_frame_indices.shape == (64,)
assert numpy.isfinite(reference_embedding_matrix).all()
assert reference_configuration["autocast_dtype"] == "bfloat16"
assert reference_configuration["model_weight_dtype"] == "float32"
assert reference_configuration["pooling"] == "mean_over_all_encoder_tokens_float32"

output_stem = (
    f"{video_name}_M{frames_per_window}_step{frames_to_advance}"
)
completed_output_path = output_directory / f"{output_stem}.npz"
partial_output_path = output_directory / f"{output_stem}_partial.npz"

if completed_output_path.exists():
    raise SystemExit(
        f"A completed output already exists: {completed_output_path}"
    )

if not torch.cuda.is_available():
    raise SystemExit("STOP: CUDA is unavailable.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("STOP: this configuration requires BFloat16 support.")

print("GPU:", torch.cuda.get_device_name(0))
print("Model download cache:", hub_cache_directory)
free_bytes, total_bytes = torch.cuda.mem_get_info()
print(f"Free GPU memory before model loading: {free_bytes / 1024**3:.2f} GiB")


# 2. Load the same pretrained processor and model as before.
print("Loading V-JEPA-2 from the existing cache...", flush=True)

video_processor = AutoVideoProcessor.from_pretrained(
    model_name,
    revision=model_revision,
    cache_dir=str(hub_cache_directory),
    local_files_only=True,  # The first-embedding script already downloaded it.
)
video_encoder = AutoModel.from_pretrained(
    model_name,
    revision=model_revision,
    cache_dir=str(hub_cache_directory),
    local_files_only=True,
    attn_implementation="sdpa",
    dtype=torch.float32,
)

video_encoder = video_encoder.to("cuda")
video_encoder.eval()  # Use inference behavior for layers such as dropout.
video_encoder.requires_grad_(False)  # Freeze every model parameter.
torch.cuda.reset_peak_memory_stats()


# 3. Open the video and estimate the number of embeddings.
video_reader = opencv.VideoCapture(str(video_path))
if not video_reader.isOpened():
    raise SystemExit("STOP: could not open the video.")

source_frame_rate = video_reader.get(opencv.CAP_PROP_FPS)  # 30 frames/second.
assert numpy.isfinite(source_frame_rate)
assert source_frame_rate >= sampled_frame_rate
assert numpy.isclose(
    source_frame_rate,
    reference_configuration["source_fps"],
)

# Convert the last expected source-frame position to the sampling grid.
last_expected_frame_index = expected_decoded_frame_count - 1
last_expected_sample_position = (
    last_expected_frame_index * sampled_frame_rate / source_frame_rate
)
estimated_sample_count = int(numpy.floor(last_expected_sample_position)) + 1

# Each window needs 64 samples. Each additional window advances four.
estimated_window_count = (
    (estimated_sample_count - frames_per_window) // frames_to_advance
) + 1
estimated_window_count = max(0, estimated_window_count)


# 4. Prepare small rolling buffers and lists for the saved results.
# A deque removes its oldest entry when adding an entry beyond maxlen.
# This buffer holds at most 64 tensors, each with shape (3, 256, 256).
processed_frame_buffer = deque(maxlen=frames_per_window)

# At most 64 integer frame indices, in the same order as the tensors.
frame_index_buffer = deque(maxlen=frames_per_window)

# These lists collect four new samples before preprocessing.
# Each RGB frame is a uint8 array with shape (480, 640, 3).
pending_rgb_frames = []
pending_frame_indices = []

# Each entry will be a float32 vector with shape (1024,).
embedding_vectors = []

# Each entry will be an integer array with shape (64,).
embedding_frame_indices = []

decoded_frame_count = 0
sampled_frame_count = 0
next_sample_frame_index = 0
reference_clip_checked = False


# 5. Define how to save the current results.
def save_results(destination_path, complete):
    """Save the current result lists and the current extraction status."""

    # No matrix can be stacked before the first embedding exists.
    if len(embedding_vectors) == 0:
        return

    # Shape: (number_of_embeddings, 1024), float32. One embedding per row.
    embedding_matrix = numpy.asarray(
        embedding_vectors,
        dtype=numpy.float32,
    )

    # Shape: (number_of_embeddings, 64), int64.
    # Row k lists the 64 video-frame indices used for embedding k.
    frame_index_matrix = numpy.asarray(
        embedding_frame_indices,
        dtype=numpy.int64,
    )

    # Shape: (number_of_embeddings,). Last frame index of each window.
    last_frame_indices = frame_index_matrix[:, -1]

    # Shape: (number_of_embeddings,). First frame index of each window.
    first_frame_indices = frame_index_matrix[:, 0]

    # Shapes: (number_of_embeddings,), float64. Nominal times in seconds.
    embedding_end_times = last_frame_indices / source_frame_rate
    embedding_start_times = first_frame_indices / source_frame_rate

    # Copy the original settings, then describe this full-video run.
    configuration = reference_configuration.copy()
    configuration["start_seconds"] = 0.0
    configuration["window_step_sampled_frames"] = frames_to_advance
    configuration["nominal_embedding_interval_seconds"] = (
        frames_to_advance / sampled_frame_rate
    )
    configuration["decoded_frames_seen"] = decoded_frame_count
    configuration["expected_decoded_frames"] = expected_decoded_frame_count
    configuration["number_of_embeddings"] = len(embedding_vectors)
    configuration["sampled_frames_seen"] = sampled_frame_count
    configuration["reference_clip_check_passed"] = reference_clip_checked
    configuration["complete"] = complete
    configuration["annotation_alignment_status"] = data_information[
        "annotation_alignment_status"
    ]
    configuration["video_sha256"] = data_information["video_sha256"]
    configuration["python_version"] = sys.version.split()[0]
    configuration["torch_version"] = torch.__version__
    configuration["transformers_version"] = transformers.__version__
    configuration["sampling_rule"] = "round_sample_index_times_source_fps_over_sample_fps"

    temporary_path = destination_path.with_name(
        destination_path.stem + ".writing.npz"
    )

    # Keep the original field names so later project scripts can read them.
    numpy.savez_compressed(
        temporary_path,
        embeddings=embedding_matrix,
        timestamps=embedding_end_times,
        clip_start_times=embedding_start_times,
        decoded_frame_indices=frame_index_matrix,
        config_json=json.dumps(configuration),
    )

    # Replace the destination only after the new file has finished writing.
    temporary_path.replace(destination_path)


def compute_window_embedding(model_input):
    """Encode one clip and return its pooled vector in CPU memory.

    model_input: float32 GPU tensor, shape (1, 64, 3, 256, 256).
    Return value: float32 NumPy vector, shape (1024,).
    The enclosing extraction loop disables gradient tracking.
    """
    assert tuple(model_input.shape) == (1, 64, 3, 256, 256)

    # BFloat16 mixed precision reduces inference memory use.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        encoder_output = video_encoder(
            pixel_values_videos=model_input,
            skip_predictor=True,
        )

    # Shape: (1, 8192, 1024), floating-point tensor, GPU.
    # 8192 = 32 temporal groups * 16 spatial rows * 16 spatial columns.
    token_features = encoder_output.last_hidden_state
    assert tuple(token_features.shape) == (1, 8192, 1024)

    # Shape: (1, 8192, 1024), float32. Average using higher precision.
    token_features_float = token_features.float()

    # Shape: (1, 1024), float32. Average over the 8192 tokens (axis 1).
    pooled_embedding = token_features_float.mean(dim=1)

    # Shape: (1024,), float32 NumPy array, CPU.
    # Select the only clip, then copy its feature vector off the GPU.
    embedding_vector = pooled_embedding[0].cpu().numpy()
    assert embedding_vector.shape == (1024,)
    assert numpy.isfinite(embedding_vector).all()
    return embedding_vector


# 6. Read, sample, preprocess, and encode the video.
print(
    f"Extracting approximately {estimated_window_count} embeddings...",
    flush=True,
)
print("One clip at a time; nominal embedding interval: 0.25 seconds.")
print("Partial results are saved every 100 clips; rerunning starts from the beginning.")
progress_bar = tqdm(total=estimated_window_count, unit="clip")
extraction_start_time = time.perf_counter()

try:
    # No gradients are needed anywhere in this extraction loop.
    with torch.inference_mode():
        while True:
            # decoded_frame_blue_first: shape (480, 640, 3), uint8, CPU.
            # OpenCV stores channels as blue, green, red (BGR).
            success, decoded_frame_blue_first = video_reader.read()
            if not success:
                break

            current_frame_index = decoded_frame_count
            decoded_frame_count += 1

            # Read every frame, but retain only the selected samples.
            if current_frame_index != next_sample_frame_index:
                continue

            assert decoded_frame_blue_first.shape == (480, 640, 3)
            assert decoded_frame_blue_first.dtype == numpy.uint8

            # Shape: (480, 640, 3). Change BGR channel order to RGB.
            sampled_frame_rgb = opencv.cvtColor(
                decoded_frame_blue_first,
                opencv.COLOR_BGR2RGB,
            )
            pending_rgb_frames.append(sampled_frame_rgb)
            pending_frame_indices.append(current_frame_index)

            # Choose the next source-frame index on the 16-FPS grid.
            sampled_frame_count += 1
            next_sample_position = (
                sampled_frame_count * source_frame_rate / sampled_frame_rate
            )
            next_sample_frame_index = int(numpy.rint(next_sample_position))

            # Wait until four newly sampled frames are available.
            if len(pending_rgb_frames) < frames_to_advance:
                continue

            # Shape: (4, 480, 640, 3), uint8. Stack four images.
            new_frame_array = numpy.stack(pending_rgb_frames)

            # Shape: (4, 480, 640, 3), uint8. Convert NumPy to PyTorch.
            new_frame_tensor = torch.from_numpy(new_frame_array)

            # Shape: (4, 3, 480, 640), uint8.
            # Move the colour axis before the height and width axes.
            new_frame_tensor = new_frame_tensor.permute(0, 3, 1, 2)
            new_frame_tensor = new_frame_tensor.contiguous()

            # Resize, centre-crop, rescale, and normalize these four frames.
            processor_output = video_processor(
                videos=new_frame_tensor,
                do_sample_frames=False,  # Sampling already happened above.
                return_tensors="pt",
            )

            # Shape: (1, 4, 3, 256, 256), float32, on the CPU.
            processed_batch = processor_output["pixel_values_videos"]
            assert tuple(processed_batch.shape) == (
                1, frames_to_advance, 3, 256, 256
            )
            assert torch.isfinite(processed_batch).all().item()

            # Shape: (4, 3, 256, 256), float32. Remove the batch dimension.
            new_processed_frames = processed_batch[0]
            new_processed_frames = new_processed_frames.to(
                device="cuda", dtype=torch.float32
            )

            # Add the four new processed frames and their matching indices.
            for new_frame_position in range(frames_to_advance):
                # Shape: (3, 256, 256), float32, on the GPU.
                processed_frame = new_processed_frames[new_frame_position]
                processed_frame_buffer.append(processed_frame)

                original_frame_index = pending_frame_indices[new_frame_position]
                frame_index_buffer.append(original_frame_index)

            pending_rgb_frames.clear()
            pending_frame_indices.clear()

            # The first embedding requires a full 64-frame window.
            if len(processed_frame_buffer) < frames_per_window:
                continue

            # A list of 64 tensors, each with shape (3, 256, 256).
            frames_in_window = list(processed_frame_buffer)

            # Shape: (64, 3, 256, 256), float32, on the GPU.
            window_tensor = torch.stack(frames_in_window)

            # Shape: (1, 64, 3, 256, 256), float32, GPU.
            # The leading 1 tells the model we are processing one clip.
            model_input = window_tensor.unsqueeze(0)

            # Shape: (1024,), float32 NumPy array, on the CPU.
            embedding_vector = compute_window_embedding(model_input)

            # Shape: (64,), int64. Frame indices for this particular window.
            current_window_indices = numpy.asarray(
                list(frame_index_buffer),
                dtype=numpy.int64,
            )

            # 7. Compare with the saved result from compute_first_video_embedding.py.
            # This also checks that processing four frames at a time agrees
            # with processing all 64 frames together in the earlier script.
            same_reference_frames = numpy.array_equal(
                current_window_indices,
                reference_frame_indices,
            )

            if same_reference_frames:
                numpy.testing.assert_allclose(
                    embedding_vector,
                    reference_embedding,
                    rtol=1e-3,
                    atol=1e-3,
                )

                # Shape: (1024,), float32. Difference for each feature.
                feature_differences = (
                    embedding_vector - reference_embedding
                )

                # Shape: (1024,), float32. Make each difference non-negative.
                absolute_differences = numpy.abs(feature_differences)

                # Scalar: the largest of the 1024 absolute differences.
                maximum_difference = numpy.max(absolute_differences)

                reference_clip_checked = True
                progress_bar.write(
                    "PASS: reference clip reproduced; "
                    f"maximum difference = {maximum_difference:.8f}"
                )

            embedding_vectors.append(embedding_vector)
            embedding_frame_indices.append(current_window_indices)
            progress_bar.update(1)

            # Save a partial result after every 100 embeddings.
            number_of_embeddings = len(embedding_vectors)
            if number_of_embeddings % checkpoint_interval == 0:
                save_results(partial_output_path, complete=False)

except (Exception, KeyboardInterrupt):
    # These lists live in CPU memory, so we can save completed clips even if
    # GPU inference fails or you stop with Ctrl+C. A hard shutdown may prevent
    # this handler from running; the most recent periodic checkpoint remains.
    if len(embedding_vectors) > 0:
        save_results(partial_output_path, complete=False)
        print("\nSaved partial results:", partial_output_path)
    raise

finally:
    # Release these resources even if inference raises an exception.
    video_reader.release()
    progress_bar.close()


# 8. Validate completion, save the final result, and report its dimensions.
correct_frame_count = decoded_frame_count == expected_decoded_frame_count
correct_window_count = len(embedding_vectors) == estimated_window_count

if not correct_frame_count or not correct_window_count or not reference_clip_checked:
    save_results(partial_output_path, complete=False)
    raise SystemExit(
        "STOP: extraction checks failed. "
        f"Decoded frames={decoded_frame_count}; "
        f"embeddings={len(embedding_vectors)}; "
        f"reference checked={reference_clip_checked}. "
        "Any available features were saved as a partial result."
    )

# Shape: (1543, 1024), float32, expected for this video and these settings.
final_embedding_matrix = numpy.asarray(
    embedding_vectors,
    dtype=numpy.float32,
)
assert final_embedding_matrix.shape == (estimated_window_count, 1024)
assert numpy.isfinite(final_embedding_matrix).all()

# The last one to three sampled frames may not complete the next four-frame
# advance. They cannot form another window on our fixed sampling schedule.
save_results(completed_output_path, complete=True)
partial_output_path.unlink(missing_ok=True)

# Each selected row has shape (64,); selecting its last item gives a scalar.
first_embedding_last_frame = embedding_frame_indices[0][-1]
last_embedding_last_frame = embedding_frame_indices[-1][-1]

first_embedding_time = first_embedding_last_frame / source_frame_rate
last_embedding_time = last_embedding_last_frame / source_frame_rate
elapsed_seconds = time.perf_counter() - extraction_start_time

print("\nDecoded video frames:", decoded_frame_count)
print("Embedding array shape:", final_embedding_matrix.shape)
print(
    f"Nominal embedding times: "
    f"{first_embedding_time:.3f}-{last_embedding_time:.3f} s"
)
print(f"Elapsed time: {elapsed_seconds / 60:.2f} minutes")
peak_allocated_bytes = torch.cuda.max_memory_allocated()
print(f"Peak GPU memory allocated by PyTorch: {peak_allocated_bytes / 1024**3:.2f} GiB")
print("Saved:", completed_output_path)
print("PASS: full-video embeddings extracted.")
print("Video-to-label timing alignment remains provisional.")

