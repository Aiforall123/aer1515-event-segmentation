"""Compare recent-history lengths while keeping video embeddings fixed.

Run from the project folder:
    python -I scripts/compare_surprise_histories.py

Fixed: encoder window = 64 sampled frames; embedding advance = 4 samples.
Varied: previous embedding count = 16, 32, 64, 128, or 256.
At one embedding every 0.25 seconds, these histories are nominally 4-64 seconds.
No model loading, training, or GPU is needed.

All plotted curves use the same active-task timestamps after the longest
history has warmed up. Labels select the inspection interval and mark reference
boundaries; they do not enter the surprise calculation. These plots do not
produce detected boundaries or boundary precision/recall scores.
"""

from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from matplotlib.lines import Line2D
import numpy


VIDEO_IDENTIFIER = "rgb-01-1"
HISTORY_LENGTHS = [16, 32, 64, 128, 256]  # List of 5 previous-embedding counts.
MINIMUM_STANDARD_DEVIATION = 0.001
COARSE_CLOSEUP_HALF_WIDTH_SECONDS = 20.0
CURVE_COLORS = ["#176eab", "#c56a19", "#268348", "#ba3d3d", "#8359ad"]


def compute_surprise(embedding_matrix, history_length):
    """Return score and safeguard-fraction arrays, each shape (number_of_embeddings,).

    Input: matrix (number_of_embeddings, 1024). Computation uses float64.
    The first history_length entries stay NaN because their history is incomplete.
    """
    assert embedding_matrix.ndim == 2 and embedding_matrix.shape[1] > 0
    assert numpy.isfinite(embedding_matrix).all()
    number_of_embeddings, number_of_features = embedding_matrix.shape
    assert 2 <= history_length < number_of_embeddings
    feature_values = embedding_matrix.astype(numpy.float64)

    # Both shapes: (1543,), float64, for this video.
    surprise_scores = numpy.full(number_of_embeddings, numpy.nan)
    safeguard_fractions = numpy.full(number_of_embeddings, numpy.nan)
    for current_index in range(history_length, number_of_embeddings):
        history_start_index = current_index - history_length
        # Shape: (history_length, 1024), float64. Slice excludes current_index.
        previous_embeddings = feature_values[history_start_index:current_index]
        assert previous_embeddings.shape == (history_length, number_of_features)
        # Both shapes: (1024,), float64. Compute statistics down the history rows.
        history_mean = previous_embeddings.mean(axis=0)
        history_standard_deviation = previous_embeddings.std(axis=0, ddof=0)
        # Shape: (1024,), float64. Keep division numerically stable.
        safe_standard_deviation = numpy.maximum(
            history_standard_deviation, MINIMUM_STANDARD_DEVIATION
        )
        # Shape: (1024,), float64. Current clip's departure in each feature.
        absolute_deviation = numpy.abs(feature_values[current_index] - history_mean)
        # Shape: (1024,), float64. Departure relative to historical variation.
        standardized_deviation = absolute_deviation / safe_standard_deviation
        surprise_scores[current_index] = standardized_deviation.mean()  # One scalar.
        # Shape: (1024,), bool. Track how often the numerical floor is applied.
        safeguarded_features = history_standard_deviation < MINIMUM_STANDARD_DEVIATION
        safeguard_fractions[current_index] = safeguarded_features.mean()
    return surprise_scores, safeguard_fractions


def collect_segments(labels):
    """Return a list of (start_row, end_row, label) tuples; end_row is excluded."""
    assert len(labels) > 0
    segments = []
    start_row = 0
    for row_index in range(1, len(labels)):
        if labels[row_index] != labels[row_index - 1]:
            segments.append((start_row, row_index, labels[row_index - 1]))
            start_row = row_index
    segments.append((start_row, len(labels), labels[-1]))
    return segments


def draw_coarse_timeline(axis, segments, group_names, source_frame_rate, left_time, right_time):
    """Draw only the parts of coarse intervals visible in this plot."""
    colors = {0: "#dddddd", 1: "#99d5b5", 2: "#f2bf80", 3: "#b9a2df", 4: "#dddddd"}
    for start_row, end_row, group_identifier in segments:
        visible_start = max(left_time, start_row / source_frame_rate)
        visible_end = min(right_time, end_row / source_frame_rate)
        if visible_end <= visible_start:
            continue
        axis.broken_barh([(visible_start, visible_end - visible_start)], (0, 1),
                        facecolors=colors[group_identifier], edgecolors="white")
        display_name = group_names[str(group_identifier)].replace("_", " ")
        axis.text((visible_start + visible_end) / 2, 0.5, display_name,
                  ha="center", va="center", fontsize=10)
    axis.set_ylim(0, 1)
    axis.set_yticks([])
    axis.set_xlim(left_time, right_time)
    axis.set_ylabel("Coarse", rotation=0, ha="right", va="center", labelpad=15)


def mark_boundaries(axis, action_times, coarse_times):
    """Mark label boundaries; these lines are references, not detections."""
    for boundary_time in action_times:
        axis.axvline(boundary_time, color="#999999", linestyle=":", linewidth=0.8, alpha=0.7)
    for boundary_time in coarse_times:
        axis.axvline(boundary_time, color="#ad245c", linestyle="--", linewidth=1.3)


def main():
    # 1. Read features and the existing W=64 result for a consistency check.
    project = Path(__file__).resolve().parents[1]
    input_stem = f"{VIDEO_IDENTIFIER}_M64_step4"
    embedding_path = project / "outputs/embeddings" / f"{input_stem}.npz"
    reference_path = project / "outputs/metrics" / f"{input_stem}_surprise_W64.npz"
    action_path = project / "data/annotations/avt" / f"{VIDEO_IDENTIFIER}.txt"
    coarse_path = project / "data/annotations/coarse" / f"{VIDEO_IDENTIFIER}.txt"
    data_path = project / "configs" / f"{VIDEO_IDENTIFIER}_data.json"
    group_path = project / "configs/coarse_labels.json"
    for path in [embedding_path, reference_path, action_path, coarse_path, data_path, group_path]:
        if not path.is_file():
            raise SystemExit(f"STOP: missing input: {path}")
    with numpy.load(embedding_path, allow_pickle=False) as saved:
        # Shape: (1543, 1024), float32. Rows are clips; columns are features.
        embedding_matrix = saved["embeddings"].copy()
        # Shape: (1543,), float64. Time of the last input frame of each clip.
        embedding_times = saved["timestamps"].copy()
        # Shape: (1543, 64), int64. Source frame indices for each encoded clip.
        frame_indices = saved["decoded_frame_indices"].copy()
        extraction_configuration = json.loads(saved["config_json"].item())
    with numpy.load(reference_path, allow_pickle=False) as saved:
        # Both shapes: (1543,), float64. Previously computed W=64 values.
        reference_scores = saved["surprise_scores"].copy()
        reference_times = saved["timestamps"].copy()
        reference_configuration = json.loads(saved["config_json"].item())

    assert extraction_configuration["complete"] is True
    assert extraction_configuration["reference_clip_check_passed"] is True
    assert extraction_configuration["num_frames"] == 64
    assert extraction_configuration["window_step_sampled_frames"] == 4
    assert embedding_matrix.ndim == 2 and embedding_matrix.shape[1] == 1024
    number_of_embeddings = embedding_matrix.shape[0]
    assert frame_indices.shape == (number_of_embeddings, 64)
    assert embedding_times.shape == (number_of_embeddings,)
    assert numpy.issubdtype(frame_indices.dtype, numpy.integer)
    assert numpy.isfinite(embedding_times).all() and (numpy.diff(embedding_times) > 0).all()
    numpy.testing.assert_array_equal(embedding_times, reference_times)
    assert reference_configuration["history_length"] == 64
    assert reference_configuration["minimum_standard_deviation"] == MINIMUM_STANDARD_DEVIATION
    assert reference_configuration["standard_deviation_ddof"] == 0
    assert reference_configuration["current_embedding_in_history"] is False

    embedding_fingerprint = hashlib.sha256(embedding_path.read_bytes()).hexdigest()
    assert embedding_fingerprint == reference_configuration["embedding_file_sha256"]
    assert hashlib.sha256(action_path.read_bytes()).hexdigest() == reference_configuration["action_labels_sha256"]
    assert hashlib.sha256(coarse_path.read_bytes()).hexdigest() == reference_configuration["coarse_labels_sha256"]
    source_frame_rate = float(extraction_configuration["source_fps"])
    embedding_interval = float(extraction_configuration["nominal_embedding_interval_seconds"])
    assert numpy.isfinite(source_frame_rate) and source_frame_rate > 0
    assert numpy.isclose(embedding_interval, 0.25)
    numpy.testing.assert_allclose(embedding_times, frame_indices[:, -1] / source_frame_rate,
                                 rtol=0, atol=1e-9)

    # 2. Load labels and identify active-task timestamps.
    data_information = json.loads(data_path.read_text(encoding="utf-8"))
    group_configuration = json.loads(group_path.read_text(encoding="utf-8"))
    action_labels = action_path.read_text(encoding="utf-8").splitlines()  # List of 11679 strings.
    coarse_labels = []  # List of 11679 integer group IDs.
    for text in coarse_path.read_text(encoding="utf-8").splitlines():
        coarse_labels.append(int(text))
    assert len(action_labels) == len(coarse_labels) == data_information["annotation_rows"]
    assert all(action_labels)
    non_activity_groups = group_configuration["non_activity_group_ids"]
    group_names = group_configuration["group_display_names"]
    action_segments = collect_segments(action_labels)
    coarse_segments = collect_segments(coarse_labels)

    # Shape: (1543,), bool. Exclude action_start, action_end, and unlabeled tail.
    active_times = numpy.zeros(number_of_embeddings, dtype=bool)
    for embedding_index in range(number_of_embeddings):
        label_row = int(frame_indices[embedding_index, -1])
        if 0 <= label_row < len(coarse_labels):
            active_times[embedding_index] = coarse_labels[label_row] not in non_activity_groups

    action_boundary_times = []
    coarse_boundary_times = []
    coarse_boundary_rows = []
    for row_index in range(1, len(action_labels)):
        previous_group = coarse_labels[row_index - 1]
        current_group = coarse_labels[row_index]
        if previous_group in non_activity_groups or current_group in non_activity_groups:
            continue
        if action_labels[row_index] != action_labels[row_index - 1]:
            action_boundary_times.append(row_index / source_frame_rate)
        if current_group != previous_group:
            coarse_boundary_times.append(row_index / source_frame_rate)
            coarse_boundary_rows.append(row_index)

    # 3. Compute one row of scores per history length, using identical features.
    number_of_histories = len(HISTORY_LENGTHS)
    # Both shapes: (5, 1543), float64. Row j uses HISTORY_LENGTHS[j].
    score_matrix = numpy.full((number_of_histories, number_of_embeddings), numpy.nan)
    safeguard_matrix = numpy.full_like(score_matrix, numpy.nan)
    for history_position, history_length in enumerate(HISTORY_LENGTHS):
        print(f"Computing history {history_length} embeddings "
              f"(~{history_length * embedding_interval:g} seconds)...", flush=True)
        # Both shapes: (1543,), float64.
        scores, safeguards = compute_surprise(embedding_matrix, history_length)
        score_matrix[history_position] = scores
        safeguard_matrix[history_position] = safeguards

    reference_row = HISTORY_LENGTHS.index(64)
    numpy.testing.assert_allclose(score_matrix[reference_row], reference_scores,
                                 rtol=1e-12, atol=1e-12, equal_nan=True)
    print("PASS: W=64 reproduces the previous surprise scores.")

    # Shape: (1543,), bool. Every history must have a defined score at each
    # compared timestamp. This prevents an unfair comparison of different periods.
    all_histories_ready = numpy.isfinite(score_matrix).all(axis=0)
    common_comparison = active_times & all_histories_ready
    assert common_comparison.any()
    common_times = embedding_times[common_comparison]  # Shape: (number_of_common_times,).
    left_time = float(common_times[0])
    right_time = float(common_times[-1])
    assert right_time > left_time

    # 4. Full comparison: coarse groups, action rows, then five surprise curves.
    # All five curves share one vertical scale. No smoothing or rescaling is used.
    shared_vertical_maximum = float(score_matrix[:, common_comparison].max()) * 1.08
    shared_vertical_maximum = max(0.1, shared_vertical_maximum)
    figure, axes = pyplot.subplots(
        number_of_histories + 2, 1, figsize=(17, 15), sharex=True,
        gridspec_kw={"height_ratios": [0.55, 2.3] + [1.25] * number_of_histories},
    )
    draw_coarse_timeline(axes[0], coarse_segments, group_names, source_frame_rate, left_time, right_time)

    visible_action_names = []
    for start_row, end_row, action_name in action_segments:
        if end_row / source_frame_rate <= left_time or start_row / source_frame_rate >= right_time:
            continue
        if action_name not in visible_action_names:
            visible_action_names.append(action_name)
    action_colors = pyplot.get_cmap("tab20")
    for start_row, end_row, action_name in action_segments:
        if action_name not in visible_action_names:
            continue
        action_position = visible_action_names.index(action_name)
        start_time = start_row / source_frame_rate
        duration = (end_row - start_row) / source_frame_rate
        axes[1].broken_barh([(start_time, duration)], (action_position - 0.35, 0.7),
                            facecolors=action_colors(action_position % 20))
    display_action_names = []
    for name in visible_action_names:
        display_action_names.append(name.replace("_", " "))
    axes[1].set_yticks(range(len(display_action_names)), labels=display_action_names)
    axes[1].set_ylim(len(display_action_names) - 0.4, -0.6)
    axes[1].tick_params(axis="y", labelsize=9)

    for history_position, history_length in enumerate(HISTORY_LENGTHS):
        axis = axes[history_position + 2]
        # Shape: (1543,), float64. NaNs break the plotted line outside comparison times.
        displayed_scores = numpy.where(common_comparison, score_matrix[history_position], numpy.nan)
        axis.plot(embedding_times, displayed_scores, color=CURVE_COLORS[history_position], linewidth=1.15)
        axis.set_ylim(0, shared_vertical_maximum)
        axis.set_ylabel(f"W={history_length}\n{history_length * embedding_interval:g} s", rotation=0,
                        ha="right", va="center", labelpad=20)
        axis.grid(axis="y", alpha=0.18)
        mark_boundaries(axis, action_boundary_times, coarse_boundary_times)
    axes[-1].set_xlim(left_time, right_time)
    axes[-1].set_xlabel("Nominal video time (seconds)")
    legend_items = [
        Line2D([0], [0], color="#999999", linestyle=":", label="Internal action boundary"),
        Line2D([0], [0], color="#ad245c", linestyle="--", label="Internal coarse boundary"),
    ]
    figure.legend(handles=legend_items, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.57, 0.012))
    figure.suptitle(
        f"{VIDEO_IDENTIFIER} | Vary history length; encoder M=64 and advance=4 stay fixed\n"
        f"Common active interval: {left_time:.2f}-{right_time:.2f} s | "
        "raw surprise, shared y-scale | annotation timing provisional",
        fontsize=13,
    )
    figure.subplots_adjust(left=0.18, right=0.985, top=0.925, bottom=0.065, hspace=0.27)

    figure_directory = project / "outputs/figures"
    metric_directory = project / "outputs/metrics"
    figure_directory.mkdir(parents=True, exist_ok=True)
    metric_directory.mkdir(parents=True, exist_ok=True)
    result_stem = f"{input_stem}_history_comparison"
    overview_path = figure_directory / f"{result_stem}.png"
    figure.savefig(overview_path, dpi=160)
    pyplot.close(figure)

    # 5. A separate close-up for each internal coarse boundary. This video has one.
    # All histories again share a y-scale; the close-up uses its own local range.
    closeup_paths = []
    for boundary_row, boundary_time in zip(coarse_boundary_rows, coarse_boundary_times):
        closeup_start = max(left_time, boundary_time - COARSE_CLOSEUP_HALF_WIDTH_SECONDS)
        closeup_end = min(right_time, boundary_time + COARSE_CLOSEUP_HALF_WIDTH_SECONDS)
        if closeup_end <= closeup_start:
            continue
        # Shape: (1543,), bool. Same selected timestamps for every history.
        closeup_selection = common_comparison & (embedding_times >= closeup_start) & (embedding_times <= closeup_end)
        if not closeup_selection.any():
            continue
        closeup_maximum = max(0.1, float(score_matrix[:, closeup_selection].max()) * 1.08)
        closeup_figure, closeup_axes = pyplot.subplots(
            number_of_histories + 1, 1, figsize=(15, 10), sharex=True,
            gridspec_kw={"height_ratios": [0.5] + [1.0] * number_of_histories},
        )
        draw_coarse_timeline(closeup_axes[0], coarse_segments, group_names,
                            source_frame_rate, closeup_start, closeup_end)
        for history_position, history_length in enumerate(HISTORY_LENGTHS):
            axis = closeup_axes[history_position + 1]
            displayed_scores = numpy.where(common_comparison, score_matrix[history_position], numpy.nan)
            axis.plot(embedding_times, displayed_scores, color=CURVE_COLORS[history_position], linewidth=1.5)
            axis.set_ylim(0, closeup_maximum)
            axis.set_ylabel(f"W={history_length}\n{history_length * embedding_interval:g} s", rotation=0,
                            ha="right", va="center", labelpad=18)
            axis.grid(axis="y", alpha=0.18)
            mark_boundaries(axis, action_boundary_times, coarse_boundary_times)
        closeup_axes[-1].set_xlim(closeup_start, closeup_end)
        closeup_axes[-1].set_xlabel("Nominal video time (seconds)")
        closeup_figure.suptitle(
            f"History comparison around coarse boundary {boundary_time:.2f} s\n"
            "Same raw scores; shared local y-scale | annotation timing provisional",
            fontsize=13,
        )
        closeup_figure.legend(handles=legend_items, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.56, 0.01))
        closeup_figure.subplots_adjust(left=0.12, right=0.985, top=0.90, bottom=0.09, hspace=0.26)
        closeup_path = figure_directory / f"{result_stem}_coarse_boundary_{boundary_row}.png"
        closeup_figure.savefig(closeup_path, dpi=160)
        pyplot.close(closeup_figure)
        closeup_paths.append(closeup_path)

    # 6. Save all scores and an explicit description of this controlled comparison.
    diagnostics = []  # List of 5 dictionaries, one per history length.
    print(f"\nCommon active comparison interval: {left_time:.3f}-{right_time:.3f} seconds")
    print("Compared timestamps per history:", int(common_comparison.sum()))
    for history_position, history_length in enumerate(HISTORY_LENGTHS):
        # Shape: (number_of_common_times,), float64.
        common_scores = score_matrix[history_position, common_comparison]
        maximum_position = int(numpy.argmax(common_scores))
        maximum_score = float(common_scores[maximum_position])
        maximum_time = float(common_times[maximum_position])
        maximum_floor_percentage = float(safeguard_matrix[history_position, common_comparison].max() * 100)
        diagnostics.append({
            "history_embeddings": history_length,
            "nominal_history_seconds": history_length * embedding_interval,
            "maximum_surprise_in_common_interval": maximum_score,
            "maximum_time_seconds": maximum_time,
            "maximum_safeguard_usage_percent": maximum_floor_percentage,
        })
        print(f"W={history_length:3d} ({history_length * embedding_interval:2g} s): "
              f"maximum={maximum_score:.4f} at {maximum_time:.3f} s; "
              f"maximum safeguard usage={maximum_floor_percentage:.2f}%")

    configuration = {
        "experiment": "history_length_only",
        "extraction": extraction_configuration,
        "embedding_file_sha256": embedding_fingerprint,
        "action_labels_sha256": reference_configuration["action_labels_sha256"],
        "coarse_labels_sha256": reference_configuration["coarse_labels_sha256"],
        "history_lengths": HISTORY_LENGTHS,
        "minimum_standard_deviation": MINIMUM_STANDARD_DEVIATION,
        "standard_deviation_ddof": 0,
        "current_embedding_in_history": False,
        "common_interval_seconds": [left_time, right_time],
        "comparison_rule": "all histories finite, annotated active tasks only",
        "score_matrix_axes": ["history_setting", "embedding_index"],
        "plot_y_scales": "shared across histories within each figure; no score normalization",
        "coarse_boundary_rows": coarse_boundary_rows,
        "annotation_alignment_status": data_information["annotation_alignment_status"],
        "diagnostics": diagnostics,
    }
    score_path = metric_directory / f"{result_stem}.npz"
    # scores and safeguard_fractions: (5, 1543); times and mask: (1543,).
    # history_lengths: (5,), int64; config_json: one scalar string.
    numpy.savez_compressed(
        score_path, scores=score_matrix, safeguard_fractions=safeguard_matrix,
        timestamps=embedding_times, common_comparison=common_comparison,
        history_lengths=numpy.asarray(HISTORY_LENGTHS, dtype=numpy.int64),
        config_json=json.dumps(configuration),
    )
    summary_path = metric_directory / f"{result_stem}.json"
    summary_path.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    print("\nSaved overview:", overview_path)
    for path in closeup_paths:
        print("Saved coarse-boundary close-up:", path)
    print("Saved score arrays:", score_path)
    print("Saved settings and diagnostics:", summary_path)
    print("PASS: history lengths compared using the same features and timestamps.")
    print("There is only one internal coarse boundary here; this is a development example.")


if __name__ == "__main__":
    main()
