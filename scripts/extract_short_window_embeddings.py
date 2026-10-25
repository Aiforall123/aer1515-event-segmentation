"""Extract V-JEPA-2 embeddings from 4, 8, 16, and 32 sampled frames.

Run from the project folder:
    python -I scripts/extract_short_window_embeddings.py

This experiment varies the encoder window, called M. It uses the same model,
preprocessing, 16-frames/second sampling, and end timestamps as our saved M=64
run. A short clip contains the LAST M frames of the corresponding 64-frame clip.
We reuse the saved M=64 embeddings; only three M=64 clips are recomputed as checks.

This script does not compute surprise. In the next comparison, we will use
W=64 previous embeddings (about 16 seconds) for every encoder window length.
Action and coarse labels are never supplied to the encoder.

Dimensions for this video:
    Original image:             (480, 640, 3), uint8
    Model input:                (1, M, 3, 256, 256), float32
    Encoder token features:     (1, 128 * M, 1024), floating point
    Pooled clip embedding:      (1024,), float32
    Saved embeddings for one M: (1543, 1024), float32

Partial files are saved every 100 timestamps. Rerunning starts from the
beginning; these partial files do not implement automatic resume.
"""

from collections import deque
from pathlib import Path
import hashlib
import json
import os
import sys
import time

import numpy


VIDEO_IDENTIFIER = "rgb-01-1"
ENCODER_WINDOW_LENGTHS = [4, 8, 16, 32]  # A list of four input-frame counts.
BASELINE_WINDOW_LENGTH = 64
FRAMES_TO_ADVANCE = 4
CHECKPOINT_INTERVAL = 100


def file_fingerprint(file_path):
    """Return a SHA-256 fingerprint without reading the whole file into memory."""
    fingerprint = hashlib.sha256()
    with file_path.open("rb") as input_file:
        while True:
            next_block = input_file.read(1024 * 1024)
            if not next_block:
                break
            fingerprint.update(next_block)
    return fingerprint.hexdigest()


def recover_sample_indices(baseline_frame_indices):
    """Recover the exact sampling schedule used by the existing M=64 run.

    Input:  (1543, 64), int64. Each row contains one clip's frame indices.
    Output: (6232,), int64. Each sampled frame appears once, in time order.
    """
    assert baseline_frame_indices.ndim == 2
    assert baseline_frame_indices.shape[1] == BASELINE_WINDOW_LENGTH
    assert baseline_frame_indices.shape[0] > 0
    assert numpy.issubdtype(baseline_frame_indices.dtype, numpy.integer)
    assert (baseline_frame_indices >= 0).all()
    assert (numpy.diff(baseline_frame_indices, axis=1) > 0).all()

    # Two adjacent 64-frame clips overlap by 60 frames at an advance of 4.
    for row_index in range(1, len(baseline_frame_indices)):
        # Both shapes: (60,), int64.
        previous_overlap = baseline_frame_indices[row_index - 1, FRAMES_TO_ADVANCE:]
        current_overlap = baseline_frame_indices[row_index, :-FRAMES_TO_ADVANCE]
        numpy.testing.assert_array_equal(previous_overlap, current_overlap)

    # Start with all 64 frame indices from the first clip.
    sample_indices = baseline_frame_indices[0].tolist()  # List of 64 integers.
    for row_index in range(1, len(baseline_frame_indices)):
        new_indices = baseline_frame_indices[row_index, -FRAMES_TO_ADVANCE:]
        sample_indices.extend(new_indices.tolist())

    # Shape: (6232,), int64, for the complete video.
    sample_index_array = numpy.asarray(sample_indices, dtype=numpy.int64)
    assert (numpy.diff(sample_index_array) > 0).all()
    return sample_index_array


def compute_embedding(video_encoder, model_input):
    """Convert a clip of shape (1, M, 3, 256, 256) to a vector (1024,)."""
    import torch

    window_length = model_input.shape[1]
    assert tuple(model_input.shape) == (1, window_length, 3, 256, 256)
    assert window_length in [4, 8, 16, 32, 64]
    assert model_input.dtype == torch.float32

    # Autocast uses BFloat16 where appropriate; the weights remain float32.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        encoder_output = video_encoder(
            pixel_values_videos=model_input,
            skip_predictor=True,
        )

    # Two frames form one temporal group. Each group contains 16*16 patches.
    number_of_tokens = (window_length // 2) * 16 * 16
    # Shape: (1, number_of_tokens, 1024), floating point, on the GPU.
    token_features = encoder_output.last_hidden_state
    assert tuple(token_features.shape) == (1, number_of_tokens, 1024)

    # Shape: (1, 1024), float32. Average all spatial and temporal tokens.
    pooled_embedding = token_features.float().mean(dim=1)
    # Shape: (1024,), float32. Move the only clip's vector to CPU memory.
    embedding_vector = pooled_embedding[0].cpu().numpy().copy()
    assert embedding_vector.shape == (1024,)
    assert numpy.isfinite(embedding_vector).all()
    return embedding_vector


def save_embeddings(destination_path, embedding_vectors, window_length,
                    baseline_frame_indices, baseline_times, configuration):
    """Save one window length with its actual frame indices and settings."""
    number_of_embeddings = len(embedding_vectors)
    if number_of_embeddings == 0:
        return

    # Shape: (number_of_embeddings, 1024), float32.
    embedding_matrix = numpy.asarray(embedding_vectors, dtype=numpy.float32)
    assert embedding_matrix.shape == (number_of_embeddings, 1024)
    assert numpy.isfinite(embedding_matrix).all()

    # Shape: (number_of_embeddings, M), int64.
    # Keep the LAST M frames of each baseline clip, preserving its end time.
    frame_index_matrix = baseline_frame_indices[:number_of_embeddings, -window_length:]
    # Shape: (number_of_embeddings,), float64. Copy baseline end timestamps.
    embedding_times = baseline_times[:number_of_embeddings]
    # Shape: (number_of_embeddings,), float64. Each short clip starts later.
    clip_start_times = frame_index_matrix[:, 0] / configuration["source_fps"]
    numpy.testing.assert_allclose(
        embedding_times,
        frame_index_matrix[:, -1] / configuration["source_fps"],
        rtol=0,
        atol=1e-9,
    )

    saved_configuration = configuration.copy()
    saved_configuration["num_frames"] = window_length
    saved_configuration["number_of_embeddings"] = number_of_embeddings
    saved_configuration["first_sample_index"] = BASELINE_WINDOW_LENGTH - window_length

    # Finish writing a temporary file before replacing this script's output.
    temporary_path = destination_path.with_suffix(".writing.npz")
    numpy.savez_compressed(
        temporary_path,
        embeddings=embedding_matrix,
        timestamps=embedding_times,
        clip_start_times=clip_start_times,
        decoded_frame_indices=frame_index_matrix,
        config_json=json.dumps(saved_configuration, indent=2),
    )
    temporary_path.replace(destination_path)


def main():
    # 1. Configure the writable model cache BEFORE importing Transformers.
    project_directory = Path(__file__).resolve().parents[1]
    model_cache_directory = project_directory / "models/huggingface"
    hub_cache_directory = model_cache_directory / "hub"
    hub_cache_directory.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(model_cache_directory)
    os.environ["HF_HUB_CACHE"] = str(hub_cache_directory)
    os.environ["HF_XET_CACHE"] = str(model_cache_directory / "xet")

    import cv2 as opencv
    import torch
    import transformers
    from tqdm import tqdm
    from transformers import AutoModel, AutoVideoProcessor

    video_path = project_directory / "data/raw" / f"{VIDEO_IDENTIFIER}.avi"
    data_path = project_directory / "configs" / f"{VIDEO_IDENTIFIER}_data.json"
    output_directory = project_directory / "outputs/embeddings"
    baseline_path = output_directory / f"{VIDEO_IDENTIFIER}_M64_step4.npz"
    for input_path in [video_path, data_path, baseline_path]:
        if not input_path.is_file():
            raise SystemExit(f"STOP: missing input: {input_path}")

    # Dictionaries associate a window length with its output filename.
    completed_paths = {}
    partial_paths = {}
    for window_length in ENCODER_WINDOW_LENGTHS:
        output_stem = f"{VIDEO_IDENTIFIER}_M{window_length}_step4"
        completed_paths[window_length] = output_directory / f"{output_stem}.npz"
        partial_paths[window_length] = output_directory / f"{output_stem}_partial.npz"
        if completed_paths[window_length].exists():
            raise SystemExit(f"STOP: completed result already exists: {completed_paths[window_length]}")

    # 2. Load the existing M=64 result. It defines our common timestamps.
    with numpy.load(baseline_path, allow_pickle=False) as baseline_file:
        # Shape: (1543, 1024), float32. Reused baseline features.
        baseline_embeddings = baseline_file["embeddings"].copy()
        # Shape: (1543, 64), int64. Exact source frames previously used.
        baseline_frame_indices = baseline_file["decoded_frame_indices"].copy()
        # Shape: (1543,), float64. Time of the last frame of each clip.
        baseline_times = baseline_file["timestamps"].copy()
        baseline_configuration = json.loads(baseline_file["config_json"].item())

    assert baseline_configuration["complete"] is True
    assert baseline_configuration["reference_clip_check_passed"] is True
    assert baseline_configuration["num_frames"] == 64
    assert baseline_configuration["sample_fps"] == 16.0
    assert baseline_configuration["window_step_sampled_frames"] == 4
    assert baseline_configuration["autocast_dtype"] == "bfloat16"
    assert baseline_configuration["model_weight_dtype"] == "float32"
    assert baseline_configuration["pooling"] == "mean_over_all_encoder_tokens_float32"
    assert baseline_embeddings.ndim == 2 and baseline_embeddings.shape[1] == 1024
    assert baseline_embeddings.dtype == numpy.float32
    assert numpy.isfinite(baseline_embeddings).all()
    number_of_timestamps = baseline_embeddings.shape[0]
    assert baseline_frame_indices.shape == (number_of_timestamps, 64)
    assert baseline_times.shape == (number_of_timestamps,)
    assert numpy.isfinite(baseline_times).all()
    assert (numpy.diff(baseline_times) > 0).all()

    source_frame_rate = float(baseline_configuration["source_fps"])
    sampled_frame_rate = float(baseline_configuration["sample_fps"])
    assert source_frame_rate == 30.0
    numpy.testing.assert_allclose(
        baseline_times, baseline_frame_indices[:, -1] / source_frame_rate,
        rtol=0, atol=1e-9,
    )
    sample_indices = recover_sample_indices(baseline_frame_indices)  # (6232,), int64.
    # Shape: (6232,), int64. Confirm the original 16-FPS sampling rule.
    expected_sample_indices = numpy.rint(
        numpy.arange(len(sample_indices)) * source_frame_rate / sampled_frame_rate
    ).astype(numpy.int64)
    numpy.testing.assert_array_equal(sample_indices, expected_sample_indices)

    data_information = json.loads(data_path.read_text(encoding="utf-8"))
    expected_decoded_frames = int(data_information["decoded_video_frames"])
    assert baseline_frame_indices[-1, -1] < expected_decoded_frames
    actual_video_fingerprint = file_fingerprint(video_path)
    assert actual_video_fingerprint == data_information["video_sha256"]
    assert actual_video_fingerprint == baseline_configuration["video_sha256"]
    baseline_fingerprint = file_fingerprint(baseline_path)
    print("PASS: video fingerprint and baseline sampling schedule checked.")

    # 3. Load the same frozen encoder and processor as the M=64 run.
    if not torch.cuda.is_available():
        raise SystemExit("STOP: PyTorch cannot access CUDA.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("STOP: this experiment requires BFloat16 support.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model download cache:", hub_cache_directory)
    print("Loading the existing V-JEPA-2 checkpoint...", flush=True)
    video_processor = AutoVideoProcessor.from_pretrained(
        baseline_configuration["model_id"],
        revision=baseline_configuration["model_revision"],
        cache_dir=str(hub_cache_directory),
        local_files_only=True,
    )
    video_encoder = AutoModel.from_pretrained(
        baseline_configuration["model_id"],
        revision=baseline_configuration["model_revision"],
        cache_dir=str(hub_cache_directory),
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    video_encoder = video_encoder.to("cuda")
    video_encoder.eval()
    video_encoder.requires_grad_(False)
    assert video_encoder.config.tubelet_size == 2
    assert video_encoder.config.hidden_size == 1024
    assert video_encoder.config.patch_size == 16
    torch.cuda.reset_peak_memory_stats()

    # 4. Allocate small rolling buffers. Full-video images are never kept in RAM.
    # A deque of at most 64 tensors, each shape (3, 256, 256), float32, GPU.
    processed_frame_buffer = deque(maxlen=BASELINE_WINDOW_LENGTH)
    frame_index_buffer = deque(maxlen=BASELINE_WINDOW_LENGTH)  # At most 64 integers.
    pending_rgb_frames = []  # At most 4 arrays, each (480, 640, 3), uint8.
    pending_frame_indices = []  # At most 4 integers.
    embedding_vectors_by_length = {}
    for window_length in ENCODER_WINDOW_LENGTHS:
        # Each list entry will be one (1024,) float32 NumPy vector.
        embedding_vectors_by_length[window_length] = []

    # Recompute M=64 only at the first, middle, and last common endpoints.
    reference_rows = {0, number_of_timestamps // 2, number_of_timestamps - 1}
    reference_diagnostics = []  # List of dictionaries, one per baseline check.
    decoded_frame_count = 0
    selected_sample_count = 0
    completed_timestamps = 0

    configuration = baseline_configuration.copy()
    # The original first-clip test applies to the baseline, not to shorter clips.
    configuration.pop("reference_clip_check_passed", None)
    configuration["experiment"] = "encoder_window_length_only"
    configuration["baseline_embedding_file"] = baseline_path.name
    configuration["baseline_embedding_file_sha256"] = baseline_fingerprint
    configuration["endpoint_schedule"] = "identical_to_saved_M64_step4"
    configuration["short_window_rule"] = "last_M_samples_of_corresponding_M64_clip"
    configuration["planned_comparison_history_length"] = 64
    configuration["planned_comparison_history_seconds"] = 16.0
    configuration["annotation_alignment_status"] = "unverified"
    configuration["python_version"] = sys.version.split()[0]
    configuration["torch_version"] = torch.__version__
    configuration["transformers_version"] = transformers.__version__

    def save_current_results(complete):
        """Write all four feature sets, including whether this run finished."""
        configuration["complete"] = complete
        configuration["decoded_frames_seen"] = decoded_frame_count
        configuration["sampled_frames_seen"] = selected_sample_count
        configuration["baseline_reproduction_checks"] = reference_diagnostics
        configuration["baseline_reproduction_checks_passed"] = (
            len(reference_diagnostics) == len(reference_rows)
        )
        for length in ENCODER_WINDOW_LENGTHS:
            vectors = embedding_vectors_by_length[length]
            assert len(vectors) == completed_timestamps
            if complete:
                destination = completed_paths[length]
            else:
                destination = partial_paths[length]
            save_embeddings(destination, vectors, length, baseline_frame_indices,
                            baseline_times, configuration)

    video_reader = opencv.VideoCapture(str(video_path))
    if not video_reader.isOpened():
        raise SystemExit("STOP: could not open the video.")
    assert numpy.isclose(video_reader.get(opencv.CAP_PROP_FPS), source_frame_rate)
    print(f"Extracting 4 window lengths at {number_of_timestamps} shared timestamps.")
    print("Sample rate: 16 frames/s; advance: 4 samples; nominal interval: 0.25 s.")
    print("M=64 is reused. New embeddings: M=4, 8, 16, 32.")
    print("Partial files saved every 100 timestamps; reruns start from the beginning.")
    progress_bar = tqdm(total=number_of_timestamps, unit="timestamp")
    extraction_start_time = time.perf_counter()

    # 5. Read the video sequentially so decoded-frame indices stay consistent.
    try:
        with torch.inference_mode():
            while True:
                # Shape: (480, 640, 3), uint8. OpenCV channel order is BGR.
                success, decoded_frame = video_reader.read()
                if not success:
                    break
                current_frame_index = decoded_frame_count
                decoded_frame_count += 1
                if selected_sample_count == len(sample_indices):
                    continue  # Still count the remaining decoded frames.
                if current_frame_index != sample_indices[selected_sample_count]:
                    continue
                assert decoded_frame.shape == (480, 640, 3)
                assert decoded_frame.dtype == numpy.uint8

                # Shape: (480, 640, 3), uint8. Convert blue-first to red-first.
                rgb_frame = opencv.cvtColor(decoded_frame, opencv.COLOR_BGR2RGB)
                pending_rgb_frames.append(rgb_frame)
                pending_frame_indices.append(current_frame_index)
                selected_sample_count += 1
                if len(pending_rgb_frames) < FRAMES_TO_ADVANCE:
                    continue

                # Shape: (4, 480, 640, 3), uint8, CPU.
                new_frame_array = numpy.stack(pending_rgb_frames)
                # Shape: (4, 3, 480, 640), uint8, CPU.
                new_frame_tensor = torch.from_numpy(new_frame_array)
                new_frame_tensor = new_frame_tensor.permute(0, 3, 1, 2).contiguous()
                processor_output = video_processor(
                    videos=new_frame_tensor,
                    do_sample_frames=False,
                    return_tensors="pt",
                )
                # Shape: (1, 4, 3, 256, 256), float32, CPU.
                processed_batch = processor_output["pixel_values_videos"]
                assert tuple(processed_batch.shape) == (1, 4, 3, 256, 256)
                assert torch.isfinite(processed_batch).all().item()
                # Shape: (4, 3, 256, 256), float32, GPU.
                new_processed_frames = processed_batch[0].to("cuda", dtype=torch.float32)
                for frame_position in range(FRAMES_TO_ADVANCE):
                    processed_frame_buffer.append(new_processed_frames[frame_position])
                    frame_index_buffer.append(pending_frame_indices[frame_position])
                pending_rgb_frames.clear()
                pending_frame_indices.clear()
                if len(processed_frame_buffer) < BASELINE_WINDOW_LENGTH:
                    continue

                # Shape: (64,), int64. Check every endpoint, not just its time.
                current_frame_indices = numpy.asarray(frame_index_buffer, dtype=numpy.int64)
                numpy.testing.assert_array_equal(
                    current_frame_indices, baseline_frame_indices[completed_timestamps]
                )
                # Shape: (64, 3, 256, 256), float32, GPU.
                full_window = torch.stack(list(processed_frame_buffer))

                if completed_timestamps in reference_rows:
                    # Shapes: input (1, 64, 3, 256, 256); result (1024,).
                    reproduced_embedding = compute_embedding(video_encoder, full_window.unsqueeze(0))
                    expected_embedding = baseline_embeddings[completed_timestamps]
                    numpy.testing.assert_allclose(
                        reproduced_embedding, expected_embedding, rtol=1e-3, atol=1e-3
                    )
                    maximum_difference = float(numpy.max(numpy.abs(
                        reproduced_embedding - expected_embedding
                    )))
                    reference_diagnostics.append({
                        "embedding_row": completed_timestamps,
                        "timestamp": float(baseline_times[completed_timestamps]),
                        "maximum_absolute_difference": maximum_difference,
                        "relative_tolerance": 1e-3,
                        "absolute_tolerance": 1e-3,
                    })
                    progress_bar.write(
                        f"PASS: M=64 baseline row {completed_timestamps} reproduced; "
                        f"maximum difference={maximum_difference:.8f}"
                    )

                # Keep temporary results until ALL four lengths finish this timestamp.
                # This prevents a failed GPU call from leaving unequal list lengths.
                current_embeddings = {}
                for window_length in ENCODER_WINDOW_LENGTHS:
                    # Shape: (M, 3, 256, 256), float32, GPU. Same last frame for every M.
                    short_window = full_window[-window_length:]
                    # Shape: (1, M, 3, 256, 256), float32, GPU.
                    model_input = short_window.unsqueeze(0)
                    current_embeddings[window_length] = compute_embedding(video_encoder, model_input)
                    if completed_timestamps == 0:
                        token_count = (window_length // 2) * 16 * 16
                        progress_bar.write(
                            f"PASS: M={window_length}: input {tuple(model_input.shape)}; "
                            f"tokens (1, {token_count}, 1024); embedding (1024,)"
                        )
                for window_length in ENCODER_WINDOW_LENGTHS:
                    embedding_vectors_by_length[window_length].append(current_embeddings[window_length])
                completed_timestamps += 1
                progress_bar.update(1)
                if completed_timestamps % CHECKPOINT_INTERVAL == 0:
                    save_current_results(complete=False)

        # 6. A shortened decode is an error, not a successful full-video run.
        assert decoded_frame_count == expected_decoded_frames
        assert selected_sample_count == len(sample_indices)
        assert completed_timestamps == number_of_timestamps
        assert len(reference_diagnostics) == len(reference_rows)
        save_current_results(complete=True)
    except (Exception, KeyboardInterrupt):
        save_current_results(complete=False)
        print("\nStopped. Completed timestamps were saved to partial files.")
        raise
    finally:
        video_reader.release()
        progress_bar.close()

    for window_length in ENCODER_WINDOW_LENGTHS:
        partial_paths[window_length].unlink(missing_ok=True)
        print(f"M={window_length}: embeddings ({completed_timestamps}, 1024); saved {completed_paths[window_length]}")
    elapsed_seconds = time.perf_counter() - extraction_start_time
    print(f"Decoded video frames: {decoded_frame_count}")
    print(f"Shared embedding times: {baseline_times[0]:.3f}-{baseline_times[-1]:.3f} seconds")
    print(f"Elapsed time: {elapsed_seconds / 60:.2f} minutes")
    print(f"Peak PyTorch GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    print("PASS: shorter encoder windows extracted at the baseline's exact timestamps.")
    print("Next: compare surprise with W=64 held fixed for all five encoder lengths.")
    print("Video-to-label timing alignment remains provisional.")


if __name__ == "__main__":
    main()
