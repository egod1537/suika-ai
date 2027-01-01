#!/bin/sh
# CLI and service share an explicit private data root, independent of the checkout.
set -eu
cd "$(dirname "$0")/.."
umask 077
export SUIKA_RUNTIME="${SUIKA_RUNTIME:-$HOME/proj/suika-ai/runtime}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
exec .venv/bin/python -m experiment_runtime "$@"
