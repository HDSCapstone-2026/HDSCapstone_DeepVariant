#!/usr/bin/env bash
# Submit from a site/server controller after creating a fresh attempt directory.
# Required: FEDERATION_CONFIG, ATTEMPT_ROOT. ACTION may be
# central_baseline_train, train, or evaluate.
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

if [[ "${ACTION}" == "central_baseline_train" ]]; then
  : "${CENTRAL_OUTPUT_ROOT:?set CENTRAL_OUTPUT_ROOT beneath ATTEMPT_ROOT}"
  : "${TRAIN_MANIFEST:?set TRAIN_MANIFEST to the pooled centralized_train.csv}"
  : "${VALIDATION_MANIFEST:?set VALIDATION_MANIFEST to the pooled centralized_validation.csv}"
  : "${INPUT_ALLOWLIST_ROOT:?set central input allowlist}"
  : "${RUNTIME_ALLOWLIST_ROOT:?set central runtime allowlist}"
  : "${STORAGE_INPUT_ROOTS_FILE:?set the JSON map of central and five disjoint client input roots}"
  : "${SILO_ASSIGNMENTS:?set audited cohort assignments}"
  : "${RELATEDNESS_AUDIT:?set relatedness audit TSV}"
  : "${SILO_DIAGNOSTICS:?set cohort diagnostics JSON}"
  : "${REFERENCE:?set full GRCh38 reference}"
  : "${PARABRICKS_REFERENCE:?set matching Parabricks reference}"
  : "${REFERENCE_FAI:?set reference FAI}"
  : "${EXAMPLE_INFO:?set DeepVariant example_info.json}"
  : "${DV_CONFIG:?set DeepVariant dv_config.py}"
  : "${BASE_CHECKPOINT_INDEX:?set official WES checkpoint index}"
  : "${BASE_CHECKPOINT_DATA:?set official WES checkpoint data shard}"
  : "${MAKE_EXAMPLES_IMAGE:?set pinned Parabricks training image}"
  : "${TRAINING_IMAGE:?set pinned DeepVariant GPU image}"
  : "${SAMTOOLS:?set samtools executable}"
  : "${SINGULARITY:?set approved Singularity wrapper}"
  : "${SHUFFLE_PYTHON:?set pinned dv_shuffle Python}"
  : "${SHUFFLE_SCRIPT:?set pinned DeepVariant shuffle script}"
  : "${REFERENCE_BUILD:?set reference build}"
  ARGS+=(--central_attempt_root "${ATTEMPT_ROOT}" --central_output_root "${CENTRAL_OUTPUT_ROOT}"
    --attempt_id "${ATTEMPT_ID:-${ACTION}}"
    --storage_input_roots_file "${STORAGE_INPUT_ROOTS_FILE}"
    --train_manifest "${TRAIN_MANIFEST}" --validation_manifest "${VALIDATION_MANIFEST}"
    --input_allowlist_root "${INPUT_ALLOWLIST_ROOT}" --runtime_allowlist_root "${RUNTIME_ALLOWLIST_ROOT}"
    --silo_assignments "${SILO_ASSIGNMENTS}" --relatedness_audit "${RELATEDNESS_AUDIT}"
    --silo_diagnostics "${SILO_DIAGNOSTICS}" --reference "${REFERENCE}"
    --parabricks_reference "${PARABRICKS_REFERENCE}" --reference_fai "${REFERENCE_FAI}"
    --example_info "${EXAMPLE_INFO}" --dv_config "${DV_CONFIG}"
    --base_checkpoint_index "${BASE_CHECKPOINT_INDEX}" --base_checkpoint_data "${BASE_CHECKPOINT_DATA}"
    --make_examples_image "${MAKE_EXAMPLES_IMAGE}" --training_image "${TRAINING_IMAGE}"
    --samtools_executable "${SAMTOOLS}" --singularity_executable "${SINGULARITY}"
    --shuffle_python "${SHUFFLE_PYTHON}" --shuffle_script "${SHUFFLE_SCRIPT}"
    --reference_build "${REFERENCE_BUILD}" --learning_rate "${LEARNING_RATE:-0.0001}"
    --batch_size "${BATCH_SIZE:-1024}" --local_epochs "${LOCAL_EPOCHS:-2}"
    --optimizer "${OPTIMIZER:-sgd}" --momentum "${MOMENTUM:-0.9}"
    --use_ema "${USE_EMA:-true}" --ema_momentum "${EMA_MOMENTUM:-0.99}")
elif [[ "${ACTION}" == "train" ]]; then
  : "${ROUND_START_BUNDLE:?set ROUND_START_BUNDLE to the validated global bundle}"
  : "${SHARED_CHECKPOINT_ROOT:?set SHARED_CHECKPOINT_ROOT allowlist}"
  : "${LOCAL_EPOCHS:=1}"
  STATUS_OUTPUT="${ATTEMPT_ROOT}/status.json"
  ARGS+=(--attempt_root "${ATTEMPT_ROOT}" --status_output "${STATUS_OUTPUT}"
    --round_start_bundle "${ROUND_START_BUNDLE}" --shared_checkpoint_root "${SHARED_CHECKPOINT_ROOT}"
    --local_epochs "${LOCAL_EPOCHS:-1}" --batch_size "${BATCH_SIZE:-1024}"
    --learning_rate "${LEARNING_RATE:-0.0001}" --mu "${MU:-0.01}"
    --optimizer "${OPTIMIZER:-sgd}" --momentum "${MOMENTUM:-0.9}"
    --use_ema "${USE_EMA:-true}" --ema_momentum "${EMA_MOMENTUM:-0.99}")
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
