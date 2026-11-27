#!/usr/bin/env bash
# P01.15 · Back up a folder into a compressed archive (reference, bugs fixed).
#
# Usage:   bash backup.sh SOURCE_DIR DEST_DIR
# Result:  DEST_DIR/<name of SOURCE_DIR>.tar.gz, which contains SOURCE_DIR itself.

# -e: stop at the first failing command; -u: an unset variable is an error;
# -o pipefail: a pipeline fails if any of its commands fails.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: bash backup.sh SOURCE_DIR DEST_DIR" >&2
    exit 1
fi

SRC=$1
DEST=$2

if [[ ! -d "$SRC" ]]; then
    echo "error: '$SRC' is not an existing folder" >&2
    exit 1
fi

mkdir -p "$DEST"

# Double quotes everywhere: a path with spaces stays ONE argument.
NAME=$(basename "$SRC")
tar -czf "$DEST/$NAME.tar.gz" -C "$(dirname "$SRC")" "$NAME"
echo "Backup written to $DEST/$NAME.tar.gz"
