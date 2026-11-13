"""
Shared settings and calculations for the event-boundary experiments.

Used by every extraction, analysis and video script in this folder.

Keeping these in ONE file guarantees every experiment uses exactly the same
surprise formula, the same labels, the same evaluation interval and the same
boundary-matching rule.

Choosing the video
------------------
Every script works on ONE video. Without any option that is the first video,
rgb-01-1. To work on another video, add  --video-id  to the command:

    python -I scripts/compare_encoder_windows.py --video-id rgb-03-2

This file is not run directly. The scripts import it.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Which video?
# ---------------------------------------------------------------------------

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

# The first video we analyzed. It is used when no --video-id is given.
DEFAULT_VIDEO_ID = "rgb-01-1"


def read_video_id_from_command_line():
    """
    Look for  --video-id NAME  (or  --video-id=NAME)  in the command that
    started the script. Returns DEFAULT_VIDEO_ID if it is not there.

    We read it here, once, so that every file name built from VIDEO_ID in
    every script automatically belongs to the chosen video.
    """
    command_line_words = sys.argv[1:]        # for example ["--features", "dinov2", "--video-id", "rgb-03-2"]
    for position, word in enumerate(command_line_words):
        if word == "--video-id" and position + 1 < len(command_line_words):
            return command_line_words[position + 1]
        if word.startswith("--video-id="):
            return word.split("=", 1)[1]
    return DEFAULT_VIDEO_ID


VIDEO_ID = read_video_id_from_command_line()


def add_video_id_argument(argument_parser):
    """
    Tell a script's argument parser that --video-id exists, so that it is
    accepted and shown by --help. (The value itself is read above.)
    """
    argument_parser.add_argument(
        "--video-id", default=DEFAULT_VIDEO_ID,
        help=f"which video to work on, for example rgb-03-2 (default: {DEFAULT_VIDEO_ID})",
    )


def accept_video_id_option_only(description):
    """For scripts whose ONLY command-line option is --video-id."""
    argument_parser = argparse.ArgumentParser(description=description)
    add_video_id_argument(argument_parser)
    argument_parser.parse_args()


def video_path(video_id=VIDEO_ID):
    """Where the video file of one video is stored."""
    return PROJECT_DIRECTORY / "data" / "raw" / f"{video_id}.avi"


# Text added to the "Next: python -I scripts/..." hints that the scripts print,
# so the suggested command is for the same video: "" or " --video-id rgb-03-2".
if VIDEO_ID == DEFAULT_VIDEO_ID:
    VIDEO_ID_OPTION = ""
else:
    VIDEO_ID_OPTION = f" --video-id {VIDEO_ID}"


# ---------------------------------------------------------------------------
# Shared settings
# ---------------------------------------------------------------------------

# Frames are sampled from the 30 frames/s video at 16 frames/s,
# and a new embedding is made every 4 sampled frames (0.25 seconds).
SAMPLED_FRAMES_PER_SECOND = 16.0
STEP_IN_SAMPLED_FRAMES = 4

# The label files contain one label per original video frame (30 frames/s).
# Label row number / 30 = time in seconds. (Exact alignment is still provisional.)
ANNOTATION_ROWS_PER_SECOND = 30.0

# Smallest standard deviation allowed in the surprise denominator.
MINIMUM_STANDARD_DEVIATION = 1e-3

# Labels that mean "no activity is happening" (before the start / after the end).
NON_ACTIVITY_LABELS = {"action_start", "action_end"}

# Readable names for the published coarse group numbers.
COARSE_GROUP_NAMES = {
    "0": "action_start",
    "1": "ingredient_preparation",
    "2": "dressing_preparation",
    "3": "finishing_and_serving",
    "4": "action_end",
}

# The feature extractors we compare. "window_lengths" is M, measured in
# sampled frames (16 per second):
#   V-JEPA 2: the video encoder SEES M frames at once and returns one embedding.
#   DINOv2:   an image model; each frame gets its own embedding, and we AVERAGE
#             the embeddings of the last M frames (M = 1 means a single frame).
FEATURE_SETS = {
    "vjepa2": {
        "display_name": "V-JEPA 2 (ViT-L video encoder)",
        "window_lengths": [4, 8, 16, 32, 64],
        "file_name_pattern": "{video_id}_M{window_length}_step4.npz",
        "window_meaning": "frames seen by the video encoder",
    },
    "dinov2": {
        "display_name": "DINOv2 (ViT-B image encoder, per frame)",
        "window_lengths": [1, 4, 8, 16, 32, 64],
        "file_name_pattern": "{video_id}_dinov2_M{window_length}_step4.npz",
        "window_meaning": "frames whose image embeddings are averaged",
    },
}

EMBEDDING_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "embeddings"
METRICS_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "metrics"
FIGURE_DIRECTORY = PROJECT_DIRECTORY / "outputs" / "figures"


# ---------------------------------------------------------------------------
# File names
# ---------------------------------------------------------------------------

def embedding_path(feature_set_name, window_length, video_id=VIDEO_ID):
    """Where the embeddings for one feature set and one window length are saved."""
    pattern = FEATURE_SETS[feature_set_name]["file_name_pattern"]
    file_name = pattern.format(video_id=video_id, window_length=window_length)
    return EMBEDDING_DIRECTORY / file_name


def comparison_result_name(feature_set_name, history_length, video_id=VIDEO_ID):
    """Base name for the files written by compare_encoder_windows.py."""
    return f"{video_id}_{feature_set_name}_window_comparison_W{history_length}"


# ---------------------------------------------------------------------------
# Embeddings and scores
# ---------------------------------------------------------------------------

def load_embeddings(path):
    """
    Read one saved embedding file.

    Returns:
        embeddings: shape (number_of_timestamps, feature_dimension),
                    for example (1543, 1024) for V-JEPA 2 or (1543, 768) for DINOv2
        timestamps: shape (number_of_timestamps,), seconds; time of the LAST
                    video frame that contributed to each embedding
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"STOP: missing embedding file: {path}")

    with np.load(path, allow_pickle=False) as saved_file:
        names_in_file = list(saved_file.keys())
        if "embeddings" not in names_in_file or "timestamps" not in names_in_file:
            raise SystemExit(
                f"STOP: {path.name} does not contain 'embeddings' and 'timestamps'. "
                f"It contains: {names_in_file}"
            )
        # float64 gives extra precision for the statistics.
        embeddings = saved_file["embeddings"].astype(np.float64)
        timestamps = saved_file["timestamps"].astype(np.float64)

    if embeddings.ndim != 2 or embeddings.shape[0] != timestamps.shape[0]:
        raise SystemExit(f"STOP: unexpected shapes in {path.name}: "
                         f"embeddings {embeddings.shape}, timestamps {timestamps.shape}")
    if not np.isfinite(embeddings).all():
        raise SystemExit(f"STOP: {path.name} contains NaN or infinite values.")

    return embeddings, timestamps


def compute_surprise_scores(embeddings, history_length,
                            minimum_standard_deviation=MINIMUM_STANDARD_DEVIATION):
    """
    Surprise score from the paper (standardized absolute deviation).

    For each timestamp k (after the warm-up):
        previous_embeddings = embeddings[k - W : k]           shape (W, D)
        history_mean        = average of each feature        shape (D,)
        history_std         = standard deviation per feature  shape (D,)
        score[k] = average over the D features of
                   |embeddings[k] - history_mean| / max(history_std, minimum)

    Input:
        embeddings: shape (number_of_timestamps, D)
    Returns:
        surprise_scores:    shape (number_of_timestamps,); first W values are NaN
        safeguard_fraction: shape (number_of_timestamps,); share of features where
                            the minimum standard deviation was used
    """
    number_of_timestamps = embeddings.shape[0]
    surprise_scores = np.full(number_of_timestamps, np.nan)
    safeguard_fraction = np.full(number_of_timestamps, np.nan)

    for current_index in range(history_length, number_of_timestamps):
        # The current embedding is NOT part of its own history.
        previous_embeddings = embeddings[current_index - history_length:current_index]  # (W, D)
        current_embedding = embeddings[current_index]                                    # (D,)

        history_mean = previous_embeddings.mean(axis=0)                     # (D,)
        history_standard_deviation = previous_embeddings.std(axis=0, ddof=0)  # (D,)
        safe_standard_deviation = np.maximum(history_standard_deviation, minimum_standard_deviation)

        absolute_deviation = np.abs(current_embedding - history_mean)       # (D,)
        surprise_scores[current_index] = (absolute_deviation / safe_standard_deviation).mean()
        safeguard_fraction[current_index] = np.mean(
            history_standard_deviation < minimum_standard_deviation
        )

    return surprise_scores, safeguard_fraction


def compute_consecutive_cosine_distance(embeddings):
    """
    Simple baseline: how much does the embedding change from one timestamp
    to the next?

        change[k] = 1 - cosine_similarity(embeddings[k - 1], embeddings[k])

    0 means "pointing in exactly the same direction"; larger means more change.
    No history window is involved.

    Input:  embeddings shape (number_of_timestamps, D)
    Returns: shape (number_of_timestamps,); the first value is NaN
    """
    vector_lengths = np.linalg.norm(embeddings, axis=1, keepdims=True)     # (T, 1)
    unit_embeddings = embeddings / np.maximum(vector_lengths, 1e-12)        # (T, D), each row length 1

    # Dot product of each row with the previous row = cosine similarity.
    cosine_similarity = np.sum(unit_embeddings[1:] * unit_embeddings[:-1], axis=1)  # (T - 1,)

    change_scores = np.full(embeddings.shape[0], np.nan)                    # (T,)
    change_scores[1:] = 1.0 - cosine_similarity
    return change_scores


# ---------------------------------------------------------------------------
# Labels, segments and boundaries
# ---------------------------------------------------------------------------

def read_label_rows(label_path):
    """Read one label per line. Returns a Python list of strings."""
    label_path = Path(label_path)
    if not label_path.exists():
        raise SystemExit(f"STOP: missing label file: {label_path}")

    label_rows = [label.strip() for label in label_path.read_text(encoding="utf-8").splitlines()]
    if len(label_rows) == 0 or "" in label_rows:
        raise SystemExit(f"STOP: {label_path.name} is empty or has blank rows.")
    return label_rows


def find_segments(label_rows, rows_per_second=ANNOTATION_ROWS_PER_SECOND):
    """
    Group consecutive identical labels into segments.

    Example: ["a", "a", "b"] -> [(0.0, 2/30, "a"), (2/30, 3/30, "b")]

    Returns a list of dictionaries:
        {"start_seconds": ..., "end_seconds": ..., "label": ...}
    """
    segments = []
    segment_start_row = 0

    for row_index in range(1, len(label_rows) + 1):
        reached_end_of_file = row_index == len(label_rows)
        label_changed = (not reached_end_of_file) and (
            label_rows[row_index] != label_rows[segment_start_row]
        )
        if reached_end_of_file or label_changed:
            segments.append({
                "start_seconds": segment_start_row / rows_per_second,
                "end_seconds": row_index / rows_per_second,
                "label": label_rows[segment_start_row],
            })
            segment_start_row = row_index

    return segments


def find_internal_boundary_times(segments):
    """
    Times (seconds) where one REAL activity changes into another REAL activity.
    Changes into or out of action_start / action_end are not counted.
    """
    boundary_times = []
    for segment_index in range(1, len(segments)):
        previous_label = segments[segment_index - 1]["label"]
        next_label = segments[segment_index]["label"]
        if previous_label in NON_ACTIVITY_LABELS or next_label in NON_ACTIVITY_LABELS:
            continue
        boundary_times.append(segments[segment_index]["start_seconds"])
    return boundary_times


def load_annotations(video_id=VIDEO_ID):
    """
    Load action and coarse labels and turn them into segments and boundaries.

    Returns a dictionary with:
        action_segments, coarse_segments: lists of segment dictionaries
        action_boundary_times, coarse_boundary_times: lists of seconds (internal only)
        activity_start_seconds, activity_end_seconds: first and last real activity
    """
    action_label_path = PROJECT_DIRECTORY / "data" / "annotations" / "avt" / f"{video_id}.txt"
    coarse_label_path = PROJECT_DIRECTORY / "data" / "annotations" / "coarse" / f"{video_id}.txt"

    if not action_label_path.exists() or not coarse_label_path.exists():
        raise SystemExit(
            f"STOP: no label files for {video_id} in data/annotations/.\n"
            f"Run first: python -I scripts/prepare_video_and_labels.py --video-id {video_id}"
        )

    action_label_rows = read_label_rows(action_label_path)
    coarse_label_rows = read_label_rows(coarse_label_path)
    if len(action_label_rows) != len(coarse_label_rows):
        raise SystemExit("STOP: action and coarse label files have different lengths.")

    # The coarse file may store group numbers ("1") instead of names; convert them.
    coarse_label_names = []
    for coarse_label in coarse_label_rows:
        coarse_label_names.append(COARSE_GROUP_NAMES.get(coarse_label, coarse_label))

    action_segments = find_segments(action_label_rows)
    coarse_segments = find_segments(coarse_label_names)

    activity_segments = [
        segment for segment in action_segments if segment["label"] not in NON_ACTIVITY_LABELS
    ]

    return {
        "action_segments": action_segments,
        "coarse_segments": coarse_segments,
        "action_boundary_times": find_internal_boundary_times(action_segments),
        "coarse_boundary_times": find_internal_boundary_times(coarse_segments),
        "activity_start_seconds": activity_segments[0]["start_seconds"],
        "activity_end_seconds": activity_segments[-1]["end_seconds"],
    }


def evaluation_interval(annotations, first_scored_time):
    """
    The time interval used for every evaluation: from the first real activity
    (or the first scored timestamp, if later) to the end of the last real activity.
    """
    start = max(annotations["activity_start_seconds"], first_scored_time)
    end = annotations["activity_end_seconds"]
    return start, end


# ---------------------------------------------------------------------------
# Matching predicted peaks to annotated boundaries
# ---------------------------------------------------------------------------

def match_peaks_to_boundaries(peak_times, boundary_times, tolerance_seconds):
    """
    One-to-one matching between predicted peaks and annotated boundaries.

    A pair (peak, boundary) is allowed if they are at most `tolerance_seconds`
    apart. The closest pairs are matched first, and each peak and each boundary
    can be used only once.

    Returns a dictionary:
        precision = matches / number of peaks       (share of peaks that were correct)
        recall    = matches / number of boundaries  (share of boundaries that were found)
        f1        = 2 * precision * recall / (precision + recall)
        matches   = number of matched pairs
    """
    candidate_pairs = []
    for peak_index, peak_time in enumerate(peak_times):
        for boundary_index, boundary_time in enumerate(boundary_times):
            distance = abs(peak_time - boundary_time)
            if distance <= tolerance_seconds:
                candidate_pairs.append((distance, peak_index, boundary_index))
    candidate_pairs.sort()          # closest pairs first

    used_peaks = set()
    used_boundaries = set()
    number_of_matches = 0
    for distance, peak_index, boundary_index in candidate_pairs:
        if peak_index in used_peaks or boundary_index in used_boundaries:
            continue
        used_peaks.add(peak_index)
        used_boundaries.add(boundary_index)
        number_of_matches += 1

    precision = number_of_matches / len(peak_times) if len(peak_times) > 0 else 0.0
    recall = number_of_matches / len(boundary_times) if len(boundary_times) > 0 else 0.0
    if precision + recall > 0:
        f1_score = 2 * precision * recall / (precision + recall)
    else:
        f1_score = 0.0

    return {"precision": precision, "recall": recall, "f1": f1_score, "matches": number_of_matches}


# ---------------------------------------------------------------------------
# Threshold-free evaluation (precision-recall)
# ---------------------------------------------------------------------------

def z_score_curve(scores, inside_interval):
    """
    Express a score curve in units of its own standard deviation:
        z = (score - mean) / standard deviation,
    where the mean and standard deviation are measured inside the evaluation interval.

    Inputs:  scores, inside_interval: shape (number_of_timestamps,)
    Returns: shape (number_of_timestamps,); NaN stays NaN
    """
    values_inside = scores[inside_interval & np.isfinite(scores)]
    return (scores - np.mean(values_inside)) / np.std(values_inside)


def ranked_candidate_peaks(scores, timestamps, inside_interval, minimum_distance_in_embeddings):
    """
    All local maxima of a score curve (no height threshold), highest first.

    Inputs:
        scores, timestamps, inside_interval: shape (number_of_timestamps,)
        minimum_distance_in_embeddings: two peaks must be at least this many steps apart
    Returns:
        peak_times:   shape (number_of_candidates,), seconds, highest peak first
        peak_heights: shape (number_of_candidates,)
    """
    # find_peaks cannot handle NaN, so NaN values become -infinity (never peaks).
    scores_for_search = np.where(np.isfinite(scores), scores, -np.inf)
    peak_indices, _ = find_peaks(scores_for_search, distance=minimum_distance_in_embeddings)

    keep = inside_interval[peak_indices] & np.isfinite(scores[peak_indices])
    peak_indices = peak_indices[keep]

    # argsort sorts from low to high; [::-1] reverses it to high to low.
    order_highest_first = np.argsort(scores[peak_indices])[::-1]
    peak_indices = peak_indices[order_highest_first]
    return timestamps[peak_indices], scores[peak_indices]


def precision_recall_curve(ranked_peak_times, boundary_times, tolerance_seconds):
    """
    Add peaks one at a time, highest first. Each new peak claims the nearest
    annotated boundary that is within the tolerance and not claimed yet
    (the same rule used for object-detection average precision).

    Returns:
        precisions, recalls: shape (number_of_peaks,);
        element k describes the top (k + 1) peaks.
    """
    boundary_times = np.asarray(boundary_times)                       # (B,)
    boundary_claimed = np.zeros(len(boundary_times), dtype=bool)      # (B,)
    number_of_matches = 0

    precisions = np.zeros(len(ranked_peak_times))
    recalls = np.zeros(len(ranked_peak_times))

    for rank, peak_time in enumerate(ranked_peak_times):
        distances = np.abs(boundary_times - peak_time)                # (B,)
        available = (~boundary_claimed) & (distances <= tolerance_seconds)
        if np.any(available):
            distances_of_available = np.where(available, distances, np.inf)
            nearest_boundary = int(np.argmin(distances_of_available))
            boundary_claimed[nearest_boundary] = True
            number_of_matches += 1

        precisions[rank] = number_of_matches / (rank + 1)
        recalls[rank] = number_of_matches / len(boundary_times)

    return precisions, recalls


def average_precision(precisions, recalls):
    """
    Area under the precision-recall curve:
        AP = sum over steps of  precision x (increase in recall at that step).
    """
    total = 0.0
    previous_recall = 0.0
    for precision, recall in zip(precisions, recalls):
        total += precision * (recall - previous_recall)
        previous_recall = recall
    return float(total)


# ---------------------------------------------------------------------------
# Patch-level (region) surprise
# ---------------------------------------------------------------------------

# V-JEPA 2 splits each 256 x 256 frame into a 16 x 16 grid of patches.
# We average 2 x 2 neighbouring patches, giving an 8 x 8 grid of REGIONS
# (each region = 32 x 32 pixels of the model's view, 64 regions in total).
REGION_GRID_SIZE = 8


def region_embedding_path(window_length, video_id=VIDEO_ID):
    """Where the V-JEPA 2 region embeddings for one window length M are saved."""
    return EMBEDDING_DIRECTORY / f"{video_id}_vjepa2_regions{REGION_GRID_SIZE}x{REGION_GRID_SIZE}_M{window_length}_step4.npz"


def compute_region_surprise_scores(region_embeddings, history_length,
                                   minimum_standard_deviation=MINIMUM_STANDARD_DEVIATION):
    """
    The paper's surprise score, computed SEPARATELY for every region.

    For region r at timestamp k, the history is the same region's embeddings
    at the previous W timestamps, so each region is compared with itself.

    Input:
        region_embeddings: shape (number_of_timestamps, number_of_regions, D),
                           for example (1543, 64, 1024)
    Returns:
        region_surprise: shape (number_of_timestamps, number_of_regions);
                         the first W rows are NaN (not enough history)
    """
    number_of_timestamps, number_of_regions, _ = region_embeddings.shape
    region_surprise = np.full((number_of_timestamps, number_of_regions), np.nan)

    for current_index in range(history_length, number_of_timestamps):
        previous = region_embeddings[current_index - history_length:current_index]   # (W, regions, D)
        current = region_embeddings[current_index]                                   # (regions, D)

        history_mean = previous.mean(axis=0)                                         # (regions, D)
        history_standard_deviation = previous.std(axis=0, ddof=0)                    # (regions, D)
        safe_standard_deviation = np.maximum(history_standard_deviation, minimum_standard_deviation)

        standardized_deviation = np.abs(current - history_mean) / safe_standard_deviation   # (regions, D)
        region_surprise[current_index] = standardized_deviation.mean(axis=1)         # (regions,)

    return region_surprise
