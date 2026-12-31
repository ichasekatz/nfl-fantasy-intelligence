#!/usr/bin/env bash
# Upload local parquet files to Render persistent disk via SSH.
# Usage: ./scripts/upload_data_to_render.sh <render-ssh-host>
# Example: ./scripts/upload_data_to_render.sh srv-abc123.ssh.render.com
#
# Prerequisites:
#   - Add your SSH public key in Render dashboard > Service > SSH
#   - Render "starter" plan or above (free plan has no persistent disk SSH)

set -euo pipefail

RENDER_HOST="${1:-}"
if [[ -z "$RENDER_HOST" ]]; then
  echo "Usage: $0 <render-ssh-host>"
  echo "Find it in Render dashboard under your service > SSH"
  exit 1
fi

LOCAL_DATA="$(dirname "$0")/../data/processed"
REMOTE_PATH="/app/data/processed"

echo "Uploading $LOCAL_DATA → $RENDER_HOST:$REMOTE_PATH"
rsync -avz --progress \
  --include="*.parquet" \
  --include="*.csv" \
  --exclude="*" \
  "$LOCAL_DATA/" \
  "render@$RENDER_HOST:$REMOTE_PATH/"

echo "Done."
