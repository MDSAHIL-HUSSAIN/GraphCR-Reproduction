#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/0.9.18/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.10.11
uv venv --python 3.10.11 .venv-cloud
uv pip install --python .venv-cloud/bin/python -r requirements-local-original.txt
.venv-cloud/bin/python scripts/verify_environment.py --output environment/cloud_original_environment.json

echo "Cloud environment ready: $ROOT/.venv-cloud"
