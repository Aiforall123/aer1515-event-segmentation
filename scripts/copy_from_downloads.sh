#!/usr/bin/env bash
# Copy the newest download of each named file from your Windows Downloads
# folder into this project.
#
# Windows renames repeated downloads ("plotting_helpers (1).py"), so for each
# name we take the most recently downloaded match and save it under the clean name.
#   .py files go into scripts/
#   all other files (README.md, ...) go into the project folder
#
# Usage, from the project folder:
#   bash scripts/copy_from_downloads.sh analyze_peak_timing.py README.md

set -euo pipefail

PROJECT_DIRECTORY="$(cd "$(dirname "$0")/.." && pwd)"

# Your Windows home folder (for example C:\Users\moham), as a Linux path.
WINDOWS_HOME=$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")
DOWNLOADS_DIRECTORY="$WINDOWS_HOME/Downloads"

if [ "$#" -eq 0 ]; then
    echo "Usage: bash scripts/copy_from_downloads.sh file_name.py [more files ...]"
    exit 1
fi

missing_files=0

for file_name in "$@"; do
    name_without_extension="${file_name%.*}"     # analyze_peak_timing
    extension="${file_name##*.}"                 # py

    # Newest file called "name.py" or "name (1).py", "name (2).py", ...
    newest_download=$(
        find "$DOWNLOADS_DIRECTORY" -maxdepth 1 -type f \
            \( -name "$name_without_extension.$extension" \
               -o -name "$name_without_extension (*).$extension" \) \
            -printf '%T@ %p\n' \
        | sort -nr | head -n 1 | cut -d' ' -f2-
    )

    if [ -z "$newest_download" ]; then
        echo "NOT FOUND in Downloads: $file_name"
        missing_files=$((missing_files + 1))
        continue
    fi

    if [ "$extension" = "py" ]; then
        destination="$PROJECT_DIRECTORY/scripts/$file_name"
    else
        destination="$PROJECT_DIRECTORY/$file_name"
    fi

    cp "$newest_download" "$destination"
    echo "copied $(basename "$newest_download")  ->  ${destination#$PROJECT_DIRECTORY/}"
done

if [ "$missing_files" -gt 0 ]; then
    exit 1
fi
