#!/usr/bin/env bash
# Upload the demo to a Hugging Face Space. Needs: pip install huggingface_hub, then `hf auth login` (once, yourself).
# Usage: scripts/deploy_space.sh <hf-username>/researchgraph
set -euo pipefail
SPACE="${1:?usage: scripts/deploy_space.sh <user>/<space>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$ROOT/app.py" "$ROOT/requirements.txt" "$ROOT/researchgraph" "$ROOT/evals" "$ROOT/web" "$STAGE/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
# Spaces read their config from YAML front matter in README.md; the GitHub README stays clean.
{ cat <<'YAML'
---
title: ResearchGraph
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Live tour of a supervisor/subagent research assistant
---
YAML
cat "$ROOT/README.md"; } > "$STAGE/README.md"
# upload_folder never tries to create the Space (creating one defaults to paid hardware)
python3 - "$SPACE" "$STAGE" "Deploy from GitHub $(git -C "$ROOT" rev-parse --short HEAD)" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id=sys.argv[1], folder_path=sys.argv[2], repo_type="space", commit_message=sys.argv[3])
print("uploaded")
PY
