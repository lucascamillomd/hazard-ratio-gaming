#!/usr/bin/env bash
# Build the versioned R runtime from the repository root.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-hrgaming-r:latest}"
docker build -f "${SCRIPT_DIR}/Dockerfile.r" -t "${IMAGE_TAG}" "${REPO_ROOT}"
