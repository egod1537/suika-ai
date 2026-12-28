#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test "$(uname -sm)" = "Darwin arm64"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
uv sync --frozen --python "${PYTHON:-python3.12}"
.venv/bin/python -m perception.cli doctor
