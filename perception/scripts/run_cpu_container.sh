#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p runtime
RUN_UID=$(id -u); RUN_GID=$(id -g); GIT_REVISION=$(git rev-parse HEAD)
export RUN_UID RUN_GID GIT_REVISION
test "$RUN_UID" -ne 0
docker compose build perception-cpu
name="perception-cpu-$$"
# Keep the stopped container long enough to inspect OOMKilled and the exit status.
id=$(docker compose run -d --name "$name" perception-cpu "$@")
trap 'docker stop -t 30 "$id" >/dev/null 2>&1 || true; docker rm "$id" >/dev/null 2>&1 || true' EXIT
actual=$(docker inspect --format '{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}} {{.HostConfig.MemorySwap}} {{.HostConfig.PidsLimit}}' "$id")
test "$actual" = '3000000000 4294967296 4294967296 256'
docker stats --no-stream "$id"
code=$(docker wait "$id")
docker logs "$id"
docker inspect --format 'OOMKilled={{.State.OOMKilled}} exit={{.State.ExitCode}}' "$id"
exit "$code"
