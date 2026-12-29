#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test "$(uname -sm)" = "Darwin arm64"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1
nice -n 10 uv sync --frozen --python "${PYTHON:-python3.12}"
.venv/bin/python -m perception.cli doctor
