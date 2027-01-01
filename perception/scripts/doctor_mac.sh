#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
uname -msr
sw_vers
sysctl hw.model hw.memsize hw.logicalcpu kern.memorystatus_vm_pressure_level vm.swapusage
df -h .
vm_stat
ps -A -o pcpu=,rss=,comm= | sort -nr | head -8
git status --short --branch
git rev-parse HEAD
if command -v docker >/dev/null; then
    docker info --format '{{.OperatingSystem}} {{.Architecture}} CPU={{.NCPU}} RAM={{.MemTotal}}' || echo "Docker unavailable"
fi
if test -x .venv/bin/python; then .venv/bin/python -m perception.cli doctor; fi
