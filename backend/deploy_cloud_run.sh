#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${PROJECT_ROOT}/.cloud.env" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.cloud.env"
fi

: "${PROJECT_ID:?PROJECT_ID is required. Put it in .cloud.env or export it.}"
: "${REGION:?REGION is required. Put it in .cloud.env or export it.}"
: "${SERVICE:?SERVICE is required. Put it in .cloud.env or export it.}"

ENV_FILE="${SCRIPT_DIR}/cloud-run.env.yaml"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing ${ENV_FILE}"
  echo "Copy backend/cloud-run.env.yaml.example to backend/cloud-run.env.yaml and fill in real values."
  exit 1
fi

gcloud config set project "${PROJECT_ID}"

gcloud run deploy "${SERVICE}" \
  --source "${SCRIPT_DIR}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3 \
  --cpu 2 \
  --memory 2Gi \
  --timeout 900 \
  --env-vars-file "${ENV_FILE}"
