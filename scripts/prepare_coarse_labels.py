"""Prepare coarse activity labels for the downloaded 50 Salads sequence.

Run from the project folder:
    python -I scripts/prepare_coarse_labels.py

Each existing action label is assigned to a broader activity group using a
published mapping. These are reference labels for evaluation, not predictions.
This script does not load the video or run V-JEPA-2.
"""

from pathlib import Path
from urllib.request import urlopen
import hashlib
import io
import json
import tarfile


# 1. Define the input files and the published annotation source.

script_path = Path(__file__).resolve()
project_directory = script_path.parent.parent
VIDEO_IDENTIFIER = "rgb-01-1"

SOURCE_REPOSITORY_URL = (
    "https://github.com/Annusha/unsup_temp_embed/blob/master/HOWTO_master.md"
)
ANNOTATION_ARCHIVE_URL = (
    "https://drive.google.com/uc?export=download&"
    "id=1mzcN9pz1tKygklQOiWI7iEvcJ1vJfU3R"
)

# SHA-256 is a file fingerprint. Checking it ensures we use the exact archive
# previously inspected, even if the download link's contents later change.
EXPECTED_ARCHIVE_FINGERPRINT = (
    "fec936dd4aaa81727ed65b969df6b4019"
    "b484d37c70ce2e2e8118e1187d78e64"
)

# The group numbers come from the published mapping.
# The descriptive names below are our display names for those groups.
# They make the output and later plots easier to understand.
GROUP_DISPLAY_NAMES = {
    0: "action_start",
    1: "ingredient_preparation",
    2: "dressing_preparation",
    3: "finishing_and_serving",
    4: "action_end",
}

# Exclude the start and end groups when counting internal activity changes.
NON_ACTIVITY_GROUP_IDENTIFIERS = [0, 4]

action_label_path = (
    project_directory / "data/annotations/avt" / f"{VIDEO_IDENTIFIER}.txt"
)

if not action_label_path.is_file():
    raise SystemExit(
        "STOP: action labels are missing. "
        "Run download_and_inspect_50salads.py first."
    )

coarse_label_directory = project_directory / "data/annotations/coarse"
coarse_label_directory.mkdir(parents=True, exist_ok=True)
archive_path = coarse_label_directory / "fs_gt_mapping.tar.gz"


# 2. Download and verify the archive containing the coarse mapping.

if archive_path.exists():
    print("Annotation archive already exists; checking its fingerprint.")
    archive_bytes = archive_path.read_bytes()
else:
    print("Downloading the coarse annotation mapping...", flush=True)
    with urlopen(ANNOTATION_ARCHIVE_URL, timeout=60) as download_response:
        archive_bytes = download_response.read()

archive_fingerprint = hashlib.sha256(archive_bytes).hexdigest()

if archive_fingerprint != EXPECTED_ARCHIVE_FINGERPRINT:
    raise SystemExit("STOP: annotation archive fingerprint does not match.")

# Save only verified bytes. Future runs can reuse this small local archive.
if not archive_path.exists():
    archive_path.write_bytes(archive_bytes)

# BytesIO lets the archive reader access the downloaded bytes like a file.
# Read only the named files; do not extract the archive into the filesystem.
archive_file = io.BytesIO(archive_bytes)

with tarfile.open(fileobj=archive_file, mode="r:gz") as annotation_archive:
    mapping_file = annotation_archive.extractfile("mapping/mappinghigh.txt")
    reference_label_file = annotation_archive.extractfile(
        f"groundTruth/{VIDEO_IDENTIFIER}"
    )

    if mapping_file is None or reference_label_file is None:
        raise SystemExit("STOP: the expected annotation files are missing.")

    with mapping_file:
        coarse_mapping_bytes = mapping_file.read()

    with reference_label_file:
        reference_label_text = reference_label_file.read().decode("utf-8")


# 3. Check that the action labels agree across the two annotation sources.

# Both variables below are Python lists of strings, not numerical matrices.
# Expected length for this sequence: 11,679 entries in each list.
# Entry i must describe the same action in both annotation sources.
action_labels = []
reference_action_labels = []

local_label_text = action_label_path.read_text(encoding="utf-8")

for row_index, line_text in enumerate(local_label_text.splitlines()):
    action_name = line_text.strip()
    if action_name == "":
        raise SystemExit(f"STOP: blank local action label at row {row_index}.")
    action_labels.append(action_name)

for row_index, line_text in enumerate(reference_label_text.splitlines()):
    action_name = line_text.strip()
    if action_name == "":
        raise SystemExit(f"STOP: blank source action label at row {row_index}.")
    reference_action_labels.append(action_name)

if len(action_labels) != len(reference_action_labels):
    raise SystemExit("STOP: the annotation sources have different row counts.")

if len(action_labels) == 0:
    raise SystemExit("STOP: the action label files are empty.")

for row_index in range(len(action_labels)):
    if action_labels[row_index] != reference_action_labels[row_index]:
        raise SystemExit(f"STOP: annotation sources differ at row {row_index}.")

print("PASS: action labels match exactly across both sources.")


# 4. Read the mapping from action names to coarse activity groups.

# action_to_group is a dictionary, not a matrix.
# Example: action_to_group["cut_tomato"] gives the integer 1.
action_to_group = {}
coarse_mapping_text = coarse_mapping_bytes.decode("utf-8")

for line_text in coarse_mapping_text.splitlines():
    # Each published row contains: group_number action_name.
    # For example, splitting "1 cut_tomato" produces two strings.
    mapping_fields = line_text.split()

    if len(mapping_fields) != 2:
        raise SystemExit("STOP: expected two fields in every mapping row.")

    group_identifier = int(mapping_fields[0])
    action_name = mapping_fields[1]

    if group_identifier not in GROUP_DISPLAY_NAMES:
        raise SystemExit(f"STOP: unknown activity group {group_identifier}.")

    if action_name in action_to_group:
        raise SystemExit(f"STOP: repeated mapping for action {action_name}.")

    action_to_group[action_name] = group_identifier


# 5. Assign one coarse label to every action-label row.

# coarse_group_identifiers: Python list of integers; expected length = 11,679.
# Its entry at index i corresponds to action_labels[i], preserving row order.
# Converting this list to a NumPy array later would give shape (11679,).
coarse_group_identifiers = []

for action_name in action_labels:
    if action_name not in action_to_group:
        raise SystemExit(f"STOP: no coarse mapping for action {action_name}.")

    group_identifier = action_to_group[action_name]
    coarse_group_identifiers.append(group_identifier)

if len(coarse_group_identifiers) != len(action_labels):
    raise SystemExit("STOP: coarse and action label counts must match.")


# 6. Group repeated coarse labels into intervals and identify boundaries.

# coarse_segments is a list of tuples: (start_row, end_row, group_identifier).
# End rows are excluded: [604, 7358) means rows 604 through 7357.
coarse_segments = []
internal_boundary_rows = []  # List of integers, one row index per boundary.
segment_start_row = 0

for row_index in range(1, len(coarse_group_identifiers)):
    previous_group = coarse_group_identifiers[row_index - 1]
    current_group = coarse_group_identifiers[row_index]

    if current_group != previous_group:
        completed_segment = (segment_start_row, row_index, previous_group)
        coarse_segments.append(completed_segment)
        segment_start_row = row_index

        # Count a boundary only when both sides are activity groups.
        previous_is_activity = previous_group not in NON_ACTIVITY_GROUP_IDENTIFIERS
        current_is_activity = current_group not in NON_ACTIVITY_GROUP_IDENTIFIERS

        if previous_is_activity and current_is_activity:
            internal_boundary_rows.append(row_index)

last_group = coarse_group_identifiers[-1]
last_segment = (segment_start_row, len(coarse_group_identifiers), last_group)
coarse_segments.append(last_segment)

print("\nCoarse segments: [start row, end row), activity")
for start_row, end_row, group_identifier in coarse_segments:
    activity_name = GROUP_DISPLAY_NAMES[group_identifier]
    print(f"[{start_row}, {end_row})  {activity_name}")


# 7. Save the coarse labels, published mapping, and source information.

coarse_label_path = coarse_label_directory / f"{VIDEO_IDENTIFIER}.txt"

# Store one group number per line. This is the format used by later scripts.
with coarse_label_path.open("w", encoding="utf-8") as output_file:
    for group_identifier in coarse_group_identifiers:
        output_file.write(str(group_identifier) + "\n")

mapping_path = coarse_label_directory / "mappinghigh.txt"
mapping_path.write_bytes(coarse_mapping_bytes)

configuration = {
    "source_url": ANNOTATION_ARCHIVE_URL,
    "source_repository_url": SOURCE_REPOSITORY_URL,
    "archive_sha256": archive_fingerprint,
    "group_display_names": GROUP_DISPLAY_NAMES,
    "non_activity_group_ids": NON_ACTIVITY_GROUP_IDENTIFIERS,
    "video_alignment_status": "unverified",
}

configuration_directory = project_directory / "configs"
configuration_directory.mkdir(parents=True, exist_ok=True)
configuration_path = configuration_directory / "coarse_labels.json"
configuration_text = json.dumps(configuration, indent=2)
configuration_path.write_text(configuration_text + "\n", encoding="utf-8")

print("\nAction label rows:", len(action_labels))
print("Coarse label rows:", len(coarse_group_identifiers))
print("Internal coarse boundary rows:", internal_boundary_rows)
print("Saved coarse labels:", coarse_label_path)
print("PASS: coarse labels prepared.")
print("Video-to-label timing alignment still needs visual inspection.")
