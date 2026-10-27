#!/usr/bin/env bash
# Submit from a site/server controller after creating a fresh attempt directory.
# Required: FEDERATION_CONFIG, ATTEMPT_ROOT. Evaluation additionally requires
# the server evaluation arguments documented in README.md.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${FEDERATION_CONFIG:?set FEDERATION_CONFIG to the validated federation YAML}"
: "${ATTEMPT_ROOT:?set ATTEMPT_ROOT to a unique site/round/attempt directory}"
[[ -d "${ATTEMPT_ROOT}" ]] || { echo "ATTEMPT_ROOT must already exist" >&2; exit 2; }

ACTION="${ACTION:-train}"
WORK_ROOT="${ATTEMPT_ROOT}/nextflow/work"
mkdir -p "${WORK_ROOT}" "${ATTEMPT_ROOT}/nextflow/logs"

ARGS=(run "${SCRIPT_DIR}/dv_federated_pipeline.nf"
  -c "${SCRIPT_DIR}/nextflow.config"
  -work-dir "${WORK_ROOT}"
  --action "${ACTION}"
  --federation_config "${FEDERATION_CONFIG}"
  --output_root "${OUTPUT_ROOT:-${ATTEMPT_ROOT}}"
)
if [[ "${PROFILE:-slurm}" == "slurm" ]]; then
  ARGS+=(-profile slurm)
elif [[ "${PROFILE:-slurm}" != "local" ]]; then
  echo "PROFILE must be slurm or local" >&2
  exit 2
fi

if [[ "${ACTION}" == "train" ]]; then
  : "${ROUND_START_BUNDLE:?set ROUND_START_BUNDLE to the validated global bundle}"
  : "${SHARED_CHECKPOINT_ROOT:?set SHARED_CHECKPOINT_ROOT allowlist}"
  STATUS_OUTPUT="${ATTEMPT_ROOT}/status.json"
  ARGS+=(--attempt_root "${ATTEMPT_ROOT}" --status_output "${STATUS_OUTPUT}"
    --round_start_bundle "${ROUND_START_BUNDLE}" --shared_checkpoint_root "${SHARED_CHECKPOINT_ROOT}")
elif [[ "${ACTION}" == "evaluate" ]]; then
  : "${SERVER_EVAL_MANIFEST:?set SERVER_EVAL_MANIFEST}"
  : "${MODEL_VCFS:?set MODEL_VCFS to model/sample/region query VCF rows}"
  : "${REFERENCE:?set REFERENCE}"
  : "${REFERENCE_FAI:?set REFERENCE_FAI}"
  : "${REFERENCE_BUILD:?set REFERENCE_BUILD}"
  : "${SDF:?set SDF to the matching reference SDF}"
  : "${SERVER_ARTIFACT_ALLOWLIST_ROOT:?set server artifact allowlist}"
  : "${BENCHMARK_INPUT_ALLOWLIST_ROOT:?set server benchmark input allowlist}"
  : "${CONFIG_HASH:?set validated federation config hash}"
  : "${SILO_ASSIGNMENTS:?set audited population silo assignments}"
  : "${RELATEDNESS_AUDIT:?set relatedness audit TSV}"
  : "${SILO_DIAGNOSTICS:?set population silo diagnostics JSON}"
  ARGS+=(--server_eval_manifest "${SERVER_EVAL_MANIFEST}" --model_vcfs "${MODEL_VCFS}"
    --reference "${REFERENCE}" --reference_fai "${REFERENCE_FAI}" --reference_build "${REFERENCE_BUILD}" --sdf "${SDF}"
    --server_artifact_allowlist_root "${SERVER_ARTIFACT_ALLOWLIST_ROOT}"
    --benchmark_input_allowlist_root "${BENCHMARK_INPUT_ALLOWLIST_ROOT}"
    --config_hash "${CONFIG_HASH}" --split "${SPLIT:-server_eval_test}"
    --silo_assignments "${SILO_ASSIGNMENTS}" --relatedness_audit "${RELATEDNESS_AUDIT}"
    --silo_diagnostics "${SILO_DIAGNOSTICS}")
fi

"${ARGS[@]}" >"${ATTEMPT_ROOT}/nextflow/logs/controller.stdout.log" \
  2>"${ATTEMPT_ROOT}/nextflow/logs/controller.stderr.log"
