#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh scripts/doctor_mac.sh
if test "$#" -gt 0; then sh scripts/run_train_native.sh status "$1"; fi
