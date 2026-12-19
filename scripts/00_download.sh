#!/usr/bin/env bash
# Download PTB-XL v1.0.3: 100 Hz records + CSVs only (no records500/).
# Source: PhysioNet open-data mirror on AWS (no credentials needed).
set -euo pipefail
DEST="${1:-data/raw/ptb-xl/1.0.3}"
SRC="s3://physionet-open/ptb-xl/1.0.3"
mkdir -p "$DEST"
for f in ptbxl_database.csv scp_statements.csv SHA256SUMS.txt LICENSE.txt RECORDS example_physionet.py ptbxl_v103_changelog.txt; do
  aws s3 cp --no-sign-request --only-show-errors "$SRC/$f" "$DEST/$f"
done
aws s3 sync --no-sign-request --only-show-errors "$SRC/records100/" "$DEST/records100/"
echo "Download complete: $(du -sh "$DEST" | cut -f1)"
