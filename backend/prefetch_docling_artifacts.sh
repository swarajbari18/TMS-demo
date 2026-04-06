#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_DIR="${SCRIPT_DIR}/docling_artifacts"
VENV_DIR="${SCRIPT_DIR}/.docling-prefetch-venv"

mkdir -p "${ARTIFACTS_DIR}"

download_with_local_docling() {
  docling-tools models download -o "${ARTIFACTS_DIR}"
}

download_with_docker() {
  docker run --rm \
    -v "${SCRIPT_DIR}:/workspace" \
    -w /workspace \
    python:3.12-slim \
    bash -lc 'pip install --no-cache-dir -r requirements.txt && docling-tools models download -o /workspace/docling_artifacts'
}

download_with_python_venv() {
  python3 -m venv "${VENV_DIR}"
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  pip install --no-cache-dir --upgrade pip
  pip install --no-cache-dir -r "${SCRIPT_DIR}/requirements.txt"
  docling-tools models download -o "${ARTIFACTS_DIR}"
}

if command -v docling-tools >/dev/null 2>&1; then
  download_with_local_docling
elif command -v docker >/dev/null 2>&1; then
  download_with_docker
elif command -v python3 >/dev/null 2>&1; then
  download_with_python_venv
else
  echo "docling-tools, docker, and python3 are all unavailable." >&2
  echo "Install one of them, then rerun ./prefetch_docling_artifacts.sh" >&2
  exit 1
fi

touch "${ARTIFACTS_DIR}/.docling-artifacts-ready"
echo "Docling artifacts are ready in ${ARTIFACTS_DIR}"
