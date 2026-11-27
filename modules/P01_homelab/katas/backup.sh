#!/usr/bin/env bash
# P01.15 · Back up a folder into a compressed archive (this script has bugs: find and fix them).
#
# Usage:   bash backup.sh SOURCE_DIR DEST_DIR
# Result:  DEST_DIR/<name of SOURCE_DIR>.tar.gz, which contains SOURCE_DIR itself
#          (extracting it recreates the folder <name of SOURCE_DIR>/ and its content).
# Contract:
#   - works when SOURCE_DIR or DEST_DIR contain spaces;
#   - creates DEST_DIR (and its parents) if it does not exist;
#   - if SOURCE_DIR is not an existing folder: prints an error on stderr and exits with code 1,
#     without creating any archive;
#   - stops at the first failing command, with a non-zero exit code.

SRC=$1
DEST=$2

NAME=$(basename $SRC)
tar -czf $DEST/$NAME.tar.gz -C $(dirname $SRC) $NAME
echo "Backup written to $DEST/$NAME.tar.gz"
