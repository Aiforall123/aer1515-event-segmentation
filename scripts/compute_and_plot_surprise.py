"""Compute a first surprise curve from saved 50 Salads embeddings.

Run from the project folder:
    python -I scripts/compute_and_plot_surprise.py

No GPU, model loading, or training is needed. The encoder window stays fixed
at 64 sampled frames. HISTORY_LENGTH counts PREVIOUS EMBEDDINGS, not frames.
Labels are used only to draw reference annotations and identify valid times.
They never enter the surprise calculation.

This implements Equation 1's standardized absolute-deviation surrogate from
https://arxiv.org/html/2606.03787v3, with an explicit standard-deviation floor.
It is not an exact KL divergence or a probability of an action boundary.
"""

from pathlib import Path
import hashlib
import json

import matplotlib

# Save figures directly to disk; no Linux desktop window is required in WSL.
matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from matplotlib.lines import Line2D
import numpy


VIDEO_IDENTIFIER = "rgb-01-1"
HISTORY_LENGTH = 64  # Previous embedding vectors: about 16 seconds here.
MINIMUM_STANDARD_DEVIATION = 0.001  # Our numerical safeguard, not a paper constant.


def compute_surprise(embedding_matrix, history_length, minimum_standard_deviation):
    """Return one surprise score and safeguard fraction per embedding.

    Input: floating-point matrix (number_of_embeddings, number_of_features).
    Each returned array: float64, shape (number_of_embeddings,).
    The first history_length entries are NaN: there is not enough history yet.
    """
    if embedding_matrix.ndim != 2 or embedding_matrix.shape[1] == 0:
        raise ValueError("Embeddings must be a nonempty two-dimensional matrix.")
    if not numpy.isfinite(embedding_matrix).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    number_of_embeddings, number_of_features = embedding_matrix.shape
    if not 2 <= history_length < number_of_embeddings:
        raise ValueError("History length must be at least 2 and smaller than the row count.")
    if not numpy.isfinite(minimum_standard_deviation) or minimum_standard_deviation <= 0:
        raise ValueError("The standard-deviation floor must be finite and positive.")

    # Shape: (1543, 1024) for this video. Use float64 for stable statistics.
    feature_values = embedding_matrix.astype(numpy.float64)

    # Both shapes: (1543,), float64. NaN means 'not computed', not zero surprise.
    surprise_scores = numpy.full(number_of_embeddings, numpy.nan)
    safeguard_fractions = numpy.full(number_of_embeddings, numpy.nan)

    for current_index in range(history_length, number_of_embeddings):
        history_start_index = current_index - history_length

        # Shape: (64, 1024), float64, when HISTORY_LENGTH = 64.
        # Python excludes the slice endpoint: the current embedding is NOT included.
        previous_embeddings = feature_values[history_start_index:current_index]
        assert previous_embeddings.shape == (history_length, number_of_features)

        # Shape: (1024,), float64. Average each feature down the history rows.
        history_mean = previous_embeddings.mean(axis=0)

        # Shape: (1024,), float64. Typical variation of each feature in history.
        # ddof=0 divides variance by history_length, the population convention.
        history_standard_deviation = previous_embeddings.std(axis=0, ddof=0)

        # Shape: (1024,), float64. Prevent division by zero or very small values.
        safe_standard_deviation = numpy.maximum(
            history_standard_deviation, minimum_standard_deviation
        )

        # Shape: (1024,), float64. The current clip's feature vector.
        current_embedding = feature_values[current_index]

        # Shape: (1024,), float64. Absolute departure from the recent mean.
        absolute_deviation = numpy.abs(current_embedding - history_mean)

        # Shape: (1024,), float64. Express each departure relative to its variation.
        standardized_deviation = absolute_deviation / safe_standard_deviation

        # One scalar: average the 1024 standardized departures for this clip.
        surprise_scores[current_index] = standardized_deviation.mean()

        # Shape: (1024,), bool. True where the numerical floor changed the divisor.
        safeguarded_features = history_standard_deviation < minimum_standard_deviation
        safeguard_fractions[current_index] = safeguarded_features.mean()

    return surprise_scores, safeguard_fractions


def collect_segments(labels):
    """Turn a nonempty list of labels into (start_row, end_row, label) tuples.

    end_row is excluded. Example: ['a', 'a', 'b'] gives [(0, 2, 'a'), (2, 3, 'b')].
    Lists have lengths, not matrix dimensions.
    """
    if len(labels) == 0:
        raise ValueError("The label list is empty.")
    segments = []
    start_row = 0
    for row_index in range(1, len(labels)):
        if labels[row_index] != labels[row_index - 1]:
            segments.append((start_row, row_index, labels[row_index - 1]))
            start_row = row_index
    segments.append((start_row, len(labels), labels[-1]))
    return segments


def main():
    # 1. Locate the existing features, annotations, and configuration.
    project_directory = Path(__file__).resolve().parents[1]
    embedding_stem = f"{VIDEO_IDENTIFIER}_M64_step4"
    embedding_path = project_directory / "outputs/embeddings" / f"{embedding_stem}.npz"
    action_path = project_directory / "data/annotations/avt" / f"{VIDEO_IDENTIFIER}.txt"
    coarse_path = project_directory / "data/annotations/coarse" / f"{VIDEO_IDENTIFIER}.txt"
    coarse_configuration_path = project_directory / "configs/coarse_labels.json"
    data_information_path = project_directory / "configs" / f"{VIDEO_IDENTIFIER}_data.json"

    for required_path in [embedding_path, action_path, coarse_path,
                          coarse_configuration_path, data_information_path]:
        if not required_path.is_file():
            raise SystemExit(f"STOP: missing input file: {required_path}")

    with numpy.load(embedding_path, allow_pickle=False) as saved_features:
        # Shape: (1543, 1024), float32. One clip per row, one feature per column.
        embedding_matrix = saved_features["embeddings"].copy()
        # Shape: (1543,), float64. Time of the LAST frame in each encoded clip.
        embedding_times = saved_features["timestamps"].copy()
        # Shape: (1543, 64), int64. Original decoded-frame indices for each clip.
        frame_index_matrix = saved_features["decoded_frame_indices"].copy()
        extraction_configuration = json.loads(saved_features["config_json"].item())

    if extraction_configuration.get("complete") is not True:
        raise SystemExit("STOP: use a completed extraction, not a partial file.")
    if extraction_configuration.get("reference_clip_check_passed") is not True:
        raise SystemExit("STOP: the extraction did not pass its reference check.")
    assert embedding_matrix.ndim == 2 and embedding_matrix.shape[1] == 1024
    number_of_embeddings = embedding_matrix.shape[0]
    assert embedding_times.shape == (number_of_embeddings,)
    assert frame_index_matrix.shape == (number_of_embeddings, 64)
    assert numpy.issubdtype(frame_index_matrix.dtype, numpy.integer)
    assert numpy.isfinite(embedding_times).all()
    assert (numpy.diff(embedding_times) > 0).all()

    source_frame_rate = float(extraction_configuration["source_fps"])
    assert numpy.isfinite(source_frame_rate) and source_frame_rate > 0
    assert extraction_configuration["num_frames"] == 64
    assert extraction_configuration["window_step_sampled_frames"] == 4
    numpy.testing.assert_allclose(
        embedding_times, frame_index_matrix[:, -1] / source_frame_rate,
        rtol=0.0, atol=1e-9,
    )

    # 2. Read annotations without changing their row-to-frame relationship.
    # action_labels: list of 11679 strings; coarse_labels: list of 11679 integers.
    action_labels = action_path.read_text(encoding="utf-8").splitlines()
    coarse_rows = coarse_path.read_text(encoding="utf-8").splitlines()
    assert len(action_labels) > 0 and len(coarse_rows) == len(action_labels)
    assert all(action_labels), "Blank action labels would shift alignment."
    coarse_labels = []
    for row_text in coarse_rows:
        coarse_labels.append(int(row_text))

    coarse_configuration = json.loads(coarse_configuration_path.read_text(encoding="utf-8"))
    data_information = json.loads(data_information_path.read_text(encoding="utf-8"))
    assert len(action_labels) == data_information["annotation_rows"]
    assert numpy.isclose(source_frame_rate, data_information["source_fps"])
    assert hashlib.sha256(action_path.read_bytes()).hexdigest() == data_information["action_labels_sha256"]
    group_display_names = coarse_configuration["group_display_names"]
    non_activity_groups = coarse_configuration["non_activity_group_ids"]
    for group_identifier in coarse_labels:
        assert str(group_identifier) in group_display_names

    action_segments = collect_segments(action_labels)  # List of 15 tuples.
    coarse_segments = collect_segments(coarse_labels)  # List of 4 tuples.

    # Internal boundaries exclude transitions to/from action_start and action_end.
    internal_action_boundary_rows = []
    internal_coarse_boundary_rows = []
    for row_index in range(1, len(action_labels)):
        previous_group = coarse_labels[row_index - 1]
        current_group = coarse_labels[row_index]
        if previous_group in non_activity_groups or current_group in non_activity_groups:
            continue
        if action_labels[row_index] != action_labels[row_index - 1]:
            internal_action_boundary_rows.append(row_index)
        if current_group != previous_group:
            internal_coarse_boundary_rows.append(row_index)

    # 3. Compute the scores using features alone. No labels are passed in.
    surprise_scores, safeguard_fractions = compute_surprise(
        embedding_matrix, HISTORY_LENGTH, MINIMUM_STANDARD_DEVIATION
    )
    assert numpy.isnan(surprise_scores[:HISTORY_LENGTH]).all()
    assert numpy.isfinite(surprise_scores[HISTORY_LENGTH:]).all()
    assert (surprise_scores[HISTORY_LENGTH:] >= 0).all()

    # Shape: (1543,), bool. The few video frames beyond the labels are excluded
    # from annotation comparisons. We neither stretch labels nor shift indices.
    has_annotation = frame_index_matrix[:, -1] < len(action_labels)
    valid_comparison = has_annotation & numpy.isfinite(surprise_scores)
    assert valid_comparison.any()
    annotation_end_time = len(action_labels) / source_frame_rate
    nominal_interval = float(extraction_configuration["nominal_embedding_interval_seconds"])
    nominal_history_seconds = HISTORY_LENGTH * nominal_interval

    # Shape: (1543,), bool. True only inside an annotated activity, after warm-up.
    active_comparison = numpy.zeros(number_of_embeddings, dtype=bool)
    for embedding_index in range(number_of_embeddings):
        if valid_comparison[embedding_index]:
            label_row = int(frame_index_matrix[embedding_index, -1])
            active_comparison[embedding_index] = coarse_labels[label_row] not in non_activity_groups
    assert active_comparison.any()

    # 4. Plot coarse groups, action intervals, and the unthresholded score.
    # Each action gets its own row so even short intervals remain readable.
    figure, axes = pyplot.subplots(
        3, 1, figsize=(17, 10), sharex=True,
        gridspec_kw={"height_ratios": [0.9, 3.3, 2.7]},
    )
    coarse_axis, action_axis, surprise_axis = axes
    coarse_colors = {0: "#dddddd", 1: "#99d5b5", 2: "#f2bf80", 3: "#b9a2df", 4: "#dddddd"}
    for start_row, end_row, group_identifier in coarse_segments:
        start_time = start_row / source_frame_rate
        duration = (end_row - start_row) / source_frame_rate
        coarse_axis.broken_barh(
            [(start_time, duration)], (0, 1), facecolors=coarse_colors[group_identifier],
            edgecolors="white",
        )
        display_name = group_display_names[str(group_identifier)].replace("_", "\n")
        coarse_axis.text(start_time + duration / 2, 0.5, display_name,
                         ha="center", va="center", fontsize=9)
    coarse_axis.set_ylim(0, 1)
    coarse_axis.set_yticks([])
    coarse_axis.set_ylabel("Coarse\ngroups", rotation=0, ha="right", va="center", labelpad=16)

    action_names = []  # List of distinct strings in order of first occurrence.
    for action_name in action_labels:
        if action_name not in action_names:
            action_names.append(action_name)
    action_colors = pyplot.get_cmap("tab20")
    for start_row, end_row, action_name in action_segments:
        action_position = action_names.index(action_name)
        start_time = start_row / source_frame_rate
        duration = (end_row - start_row) / source_frame_rate
        action_axis.broken_barh(
            [(start_time, duration)], (action_position - 0.35, 0.7),
            facecolors=action_colors(action_position % 20),
        )
    readable_action_names = []
    for action_name in action_names:
        readable_action_names.append(action_name.replace("_", " "))
    action_axis.set_yticks(range(len(action_names)), labels=readable_action_names)
    action_axis.set_ylim(len(action_names) - 0.4, -0.6)
    action_axis.tick_params(axis="y", labelsize=9)
    action_axis.set_title("Action annotations (one row per action)", loc="left", fontsize=11)

    # Both plotted arrays have shape (number_of_valid_comparisons,).
    surprise_axis.plot(embedding_times[valid_comparison], surprise_scores[valid_comparison],
                       color="#176eab", linewidth=1.2)
    surprise_axis.axvspan(0, embedding_times[HISTORY_LENGTH], color="#eeeeee")
    surprise_axis.text(0.015, 0.96, "Shaded start: insufficient embedding history",
                       transform=surprise_axis.transAxes, va="top", fontsize=9)
    for boundary_row in internal_action_boundary_rows:
        surprise_axis.axvline(boundary_row / source_frame_rate, color="#888888",
                             linestyle=":", linewidth=0.8, alpha=0.65)
    for boundary_row in internal_coarse_boundary_rows:
        boundary_time = boundary_row / source_frame_rate
        for axis in axes:
            axis.axvline(boundary_time, color="#ad245c", linestyle="--", linewidth=1.5)

    legend_items = [
        Line2D([0], [0], color="#176eab", label=f"Surprise, history = {HISTORY_LENGTH} embeddings"),
        Line2D([0], [0], color="#888888", linestyle=":", label="Internal action boundary"),
        Line2D([0], [0], color="#ad245c", linestyle="--", label="Internal coarse boundary"),
    ]
    surprise_axis.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(0, -0.27),
                         ncol=3, frameon=False, fontsize=10)
    surprise_axis.set_ylim(bottom=0)
    surprise_axis.set_ylabel("Surprise (dimensionless)")
    surprise_axis.set_xlabel("Nominal video time (seconds)")
    surprise_axis.grid(axis="y", alpha=0.2)
    surprise_axis.set_xlim(0, annotation_end_time)
    figure.suptitle(
        f"{VIDEO_IDENTIFIER}: encoder = 64 frames at 16 fps; "
        f"history = {HISTORY_LENGTH} embeddings (about {nominal_history_seconds:g} s)\n"
        "Annotation timing is provisional; lines show reference labels, not detected boundaries.",
        fontsize=13,
    )
    figure.subplots_adjust(left=0.17, right=0.985, top=0.89, bottom=0.15, hspace=0.24)

    # 5. Save scores and a figure for inspection; no boundary metrics yet.
    result_stem = f"{embedding_stem}_surprise_W{HISTORY_LENGTH}"
    figure_directory = project_directory / "outputs/figures"
    score_directory = project_directory / "outputs/metrics"
    figure_directory.mkdir(parents=True, exist_ok=True)
    score_directory.mkdir(parents=True, exist_ok=True)
    figure_path = figure_directory / f"{result_stem}.png"
    score_path = score_directory / f"{result_stem}.npz"

    # Keep the source settings and clearly record the additional scoring choices.
    score_configuration = {
        "extraction": extraction_configuration,
        "embedding_file": embedding_path.relative_to(project_directory).as_posix(),
        "embedding_file_sha256": hashlib.sha256(embedding_path.read_bytes()).hexdigest(),
        "history_length": HISTORY_LENGTH,
        "nominal_history_seconds": nominal_history_seconds,
        "minimum_standard_deviation": MINIMUM_STANDARD_DEVIATION,
        "standard_deviation_ddof": 0,
        "current_embedding_in_history": False,
        "formula": "mean(abs(current - history_mean) / maximum(history_std, epsilon))",
        "score_dtype": "float64",
        "annotation_alignment_status": data_information["annotation_alignment_status"],
        "annotation_assumption": "label row equals decoded frame index; no offset applied",
        "internal_coarse_boundary_rows": internal_coarse_boundary_rows,
        "action_labels_sha256": hashlib.sha256(action_path.read_bytes()).hexdigest(),
        "coarse_labels_sha256": hashlib.sha256(coarse_path.read_bytes()).hexdigest(),
    }
    # Each data array below has shape (1543,); config_json is one scalar string.
    numpy.savez_compressed(
        score_path, timestamps=embedding_times, surprise_scores=surprise_scores,
        safeguard_fractions=safeguard_fractions, valid_comparison=valid_comparison,
        active_comparison=active_comparison, config_json=json.dumps(score_configuration),
    )
    figure.savefig(figure_path, dpi=180)
    pyplot.close(figure)

    # Report diagnostics for the annotated interval and for active tasks separately.
    print("Embedding matrix shape:", embedding_matrix.shape)
    print(f"History: {HISTORY_LENGTH} previous embeddings, about {nominal_history_seconds:.2f} seconds")
    print(f"First defined score: {embedding_times[HISTORY_LENGTH]:.3f} seconds")
    print("Unscored warm-up embeddings:", HISTORY_LENGTH)
    print("Finite scores:", numpy.isfinite(surprise_scores).sum())
    print("Scores inside annotation coverage:", valid_comparison.sum())
    print("Internal coarse boundaries:", len(internal_coarse_boundary_rows))
    for boundary_row in internal_coarse_boundary_rows:
        print(f"  Row {boundary_row}, nominal time {boundary_row / source_frame_rate:.3f} seconds")

    for description, comparison_mask in [
        ("All annotated times after warm-up", valid_comparison),
        ("Active tasks only, excluding start/end", active_comparison),
    ]:
        # Shape: (number_of_selected_scores,), float64.
        selected_scores = surprise_scores[comparison_mask]
        selected_times = embedding_times[comparison_mask]
        maximum_position = int(numpy.argmax(selected_scores))
        print(f"{description}: maximum = {selected_scores[maximum_position]:.4f} "
              f"at {selected_times[maximum_position]:.3f} seconds")
    maximum_safeguard_fraction = safeguard_fractions[valid_comparison].max()
    print(f"Maximum safeguard usage in annotated interval: {100 * maximum_safeguard_fraction:.2f}%")
    print("Saved scores:", score_path)
    print("Saved figure:", figure_path)
    print("PASS: first surprise curve computed and plotted.")
    print("Inspect the curve before interpreting peaks as event boundaries.")


if __name__ == "__main__":
    main()
