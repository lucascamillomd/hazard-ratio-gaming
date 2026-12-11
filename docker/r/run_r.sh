#!/usr/bin/env bash
# Run one of the repo's R scripts inside the pinned hrgaming-r container. The repo
# is mounted at /work and its physical data roots are mounted over /work/data, so
# scripts see the same relative paths in ordinary checkouts and in worktrees.
#
# Usage: docker/r/run_r.sh scripts/01_data/name.R [args...]
#        docker/r/run_r.sh tests/r/run_tests.R
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 scripts/01_data/name.R [args...]" >&2
  exit 2
fi

script=$1
case "$script" in
  scripts/01_data/*.R) basename=${script#scripts/01_data/} ;;
  tests/r/run_tests.R) basename=run_tests.R ;;
  *) echo "R script must be in scripts/01_data, or be tests/r/run_tests.R" >&2; exit 2 ;;
esac
case "$basename" in
  ""|*/*|*..*)
    echo "R script must be a top-level .R file with no '..' path component" >&2
    exit 2
    ;;
esac
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

IMAGE_TAG="${IMAGE_TAG:-hrgaming-r:latest}"

if [[ "${REPO_ROOT}" == *[[:cntrl:]]* ]]; then
  echo "error: repository mount source contains control characters" >&2
  exit 1
fi
if [[ "${REPO_ROOT}" == *,* ]]; then
  echo "error: repository mount source cannot contain ','" >&2
  exit 1
fi

if [[ ! -f "${REPO_ROOT}/${script}" ]]; then
  echo "error: ${script} not found under ${REPO_ROOT}" >&2
  exit 1
fi

if ! HRGAMING_GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --verify "HEAD^{commit}" 2>/dev/null)"; then
  echo "error: host Git could not resolve HEAD for R provenance" >&2
  exit 1
fi
if [[ ! "${HRGAMING_GIT_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "error: R provenance requires an exact 40-character lowercase hexadecimal Git commit" >&2
  exit 1
fi

data_children=(raw external interim processed)
data_roots=()
for child in "${data_children[@]}"; do
  canonical_path="${REPO_ROOT}/data/${child}"
  if [[ ! -d "${canonical_path}" ]]; then
    echo "error: data/${child} must resolve to an existing directory" >&2
    exit 1
  fi
  if ! IFS= read -r -d '' resolved_path < <(
    cd -P -- "${canonical_path}" 2>/dev/null && printf '%s\0' "${PWD}"
  ); then
    echo "error: data/${child} must resolve to an existing directory" >&2
    exit 1
  fi
  if [[ "${resolved_path}" == *[[:cntrl:]]* ]]; then
    echo "error: data/${child} resolved mount path contains control characters" >&2
    exit 1
  fi
  if [[ "${resolved_path}" == *,* ]]; then
    echo "error: data/${child} resolved mount source cannot contain ','" >&2
    exit 1
  fi
  data_roots+=( "${resolved_path}" )
done

path_contains() {
  local ancestor=$1
  local descendant=$2
  if [[ "${ancestor}" == "${descendant}" ]]; then
    return 0
  fi
  if [[ "${ancestor}" == "/" ]]; then
    [[ "${descendant}" == /* ]]
  else
    [[ "${descendant}" == "${ancestor}"/* ]]
  fi
}

paths_overlap() {
  path_contains "$1" "$2" || path_contains "$2" "$1"
}

for writable_index in 2 3; do
  for readonly_index in 0 1; do
    if paths_overlap "${data_roots[${writable_index}]}" "${data_roots[${readonly_index}]}"; then
      echo "error: data/${data_children[${writable_index}]} must not overlap data/${data_children[${readonly_index}]}" >&2
      exit 1
    fi
  done
done
if paths_overlap "${data_roots[2]}" "${data_roots[3]}"; then
  echo "error: data/interim must not overlap data/processed" >&2
  exit 1
fi

repo_mount="type=bind,source=${REPO_ROOT},target=/work"
if [[ "${script}" == "tests/r/run_tests.R" ]]; then
  repo_mount+=",readonly,bind-recursive=readonly,bind-propagation=rprivate"
fi

data_mounts=()
for index in "${!data_children[@]}"; do
  child=${data_children[${index}]}
  mount_spec="type=bind,source=${data_roots[${index}]},target=/work/data/${child}"
  if [[ "${script}" == "tests/r/run_tests.R" || ${index} -lt 2 ]]; then
    mount_spec+=",readonly,bind-recursive=readonly,bind-propagation=rprivate"
  fi
  data_mounts+=( --mount "${mount_spec}" )
done

if ! DOCKER_SERVER_API="$(docker version --format '{{.Server.APIVersion}}' 2>/dev/null)"; then
  echo "error: could not query Docker Server API; require 1.44 or later" >&2
  exit 1
fi
if [[ ! "${DOCKER_SERVER_API}" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
  echo "error: Docker Server API must be canonical major.minor decimal text" >&2
  exit 1
fi
api_major=${BASH_REMATCH[1]}
api_minor=${BASH_REMATCH[2]}
server_api_supported=false
case "${api_major}" in
  0) ;;
  1)
    # Minor versions below 44, written without leading zeros, are 0-9, 10-39 or 40-43.
    case "${api_minor}" in
      [0-9]|[1-3][0-9]|4[0-3]) ;;
      *) server_api_supported=true ;;
    esac
    ;;
  *) server_api_supported=true ;;
esac
if [[ "${server_api_supported}" != true ]]; then
  echo "error: Docker Server API ${DOCKER_SERVER_API} is older than required 1.44" >&2
  exit 1
fi

# Keep the sesameData and ExperimentHub caches in mounted host directories so they
# persist across --rm runs.
mkdir -p "${REPO_ROOT}/.cache/ExperimentHub" "${REPO_ROOT}/.cache/AnnotationHub"

docker_args=(run --rm --mount "${repo_mount}")
docker_args+=( "${data_mounts[@]}" )
docker_args+=(
  -w /work
  -e "HRGAMING_GIT_COMMIT=${HRGAMING_GIT_COMMIT}"
  "${IMAGE_TAG}"
  Rscript "${script}" "$@"
)
exec docker "${docker_args[@]}"
