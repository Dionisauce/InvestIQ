#!/usr/bin/env bash
# Build the Lambda engine image: investiq-engine:<tag> (default tag: short git sha). Run from anywhere.
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
tag="${1:-$(git -C "$root" rev-parse --short HEAD)}"

cd "$root"
docker build --platform linux/amd64 -f infra/lambda/Dockerfile -t "investiq-engine:${tag}" .
echo "built investiq-engine:${tag}"
