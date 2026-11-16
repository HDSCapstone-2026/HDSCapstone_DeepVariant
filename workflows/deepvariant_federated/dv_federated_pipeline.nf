nextflow.enable.dsl=2

process ValidateFederatedConfig {
    tag 'validate-federated-config'
    input:
    path config
    output:
    path 'config.validated'
    script:
    """
    python3 ${projectDir}/scripts/validate_config.py ${config}
    printf '%s\\n' 'federation config validated' > config.validated
    """
}

process TrainingCompatibilityGate {
    tag 'training-compatibility-gate'
    input:
    path config_marker
    path config
    path checkpoint_schema
    val attempt_root
    val round_start_bundle
    val shared_checkpoint_root
    output:
    path 'compatibility_gate.validated'
    script:
    """
    test -s ${config_marker}
    python3 ${projectDir}/scripts/preflight_train.py --config ${config} \
      --attempt-root ${attempt_root} --checkpoint-schema ${checkpoint_schema} \
      --round-start-bundle ${round_start_bundle} --shared-checkpoint-root ${shared_checkpoint_root}
    touch compatibility_gate.validated
    """
}

process PrepareTrainingDatasets {
    tag "wes-examples-${site_id}"
    cpus { params.prep_threads }
    input:
    path config_marker
    path federation_config
    path train_manifest
    path validation_manifest
    path reference
    path parabricks_reference
    path reference_fai
    path example_info
    path silo_assignments
    path relatedness_audit
    path silo_diagnostics
    val site_id
    val manifest_purpose
    val reference_build
    val input_allowlist_root
    val make_examples_image
    val samtools_executable
    val singularity_executable
    val shuffle_python
    val shuffle_script
    val runtime_allowlist_root

    output:
    path 'site_datasets/train'
    path 'site_datasets/tune'

    script:
    def reuseTrainArg = params.reuse_train_examples_dir ? "--reuse-train-examples-dir ${params.reuse_train_examples_dir}" : ''
    def reuseValidationArg = params.reuse_validation_examples_dir ? "--reuse-validation-examples-dir ${params.reuse_validation_examples_dir}" : ''
    def skipShuffleArg = params.skip_tfrecord_shuffle?.toString()?.toBoolean() ? '--skip-shuffle' : ''
    def cachedReadArg = (params.reuse_train_examples_dir && params.reuse_validation_examples_dir) ? '--allow-cached-examples-without-reads' : ''
    def countCacheArgs = params.cached_counts_cache ?
      "--assignment-id ${params.assignment_id} --reuse-train-examples-digest ${params.reuse_train_examples_digest} --reuse-validation-examples-digest ${params.reuse_validation_examples_digest} --cached-counts-cache ${params.cached_counts_cache}" : ''
    def manifestValidator = params.run1050_cached_examples_only?.toString()?.toBoolean() ?
      "${projectDir}/scripts/validate_run1050_cached_manifest.py" : "${projectDir}/scripts/validate_manifest.py"
    """
    test -e ${config_marker}
    python3 ${manifestValidator} ${train_manifest} --purpose ${manifest_purpose} \\
      --fai ${reference_fai} --reference-build ${reference_build} --expected-site-id ${site_id} \\
      --silo-assignments ${silo_assignments} --relatedness-audit ${relatedness_audit} \\
      --silo-diagnostics ${silo_diagnostics} --input-allowlist-root ${input_allowlist_root} \\
      --config ${federation_config} ${cachedReadArg}
    python3 ${manifestValidator} ${validation_manifest} --purpose ${manifest_purpose} \\
      --fai ${reference_fai} --reference-build ${reference_build} --expected-site-id ${site_id} \\
      --silo-assignments ${silo_assignments} --relatedness-audit ${relatedness_audit} \\
      --silo-diagnostics ${silo_diagnostics} --input-allowlist-root ${input_allowlist_root} \\
      --config ${federation_config} ${cachedReadArg}
    python3 ${projectDir}/scripts/build_site_datasets.py \\
      --train-manifest ${train_manifest} --validation-manifest ${validation_manifest} \\
      --reference ${reference} --parabricks-reference ${parabricks_reference} \\
      --reference-fai ${reference_fai} --example-info ${example_info} \\
      --site-id ${site_id} --expected-build ${reference_build} \\
      --input-allowlist-root ${input_allowlist_root} --output-dir site_datasets \\
      --make-examples-image ${make_examples_image} --samtools ${samtools_executable} \\
      --singularity ${singularity_executable} --shuffle-python ${shuffle_python} \\
      --shuffle-script ${shuffle_script} --runtime-allowlist-root ${runtime_allowlist_root} \\
      --threads ${task.cpus} ${reuseTrainArg} ${reuseValidationArg} ${skipShuffleArg} ${countCacheArgs}
    """
}

process DeepVariantCentralWesTrain {
    tag "central-wes-${central_model_role}-${attempt_id}"
    cpus { params.train_threads }
    input:
    path config_marker
    path train_datasets
    path tune_datasets
    path base_checkpoint_index
    path base_checkpoint_data
    path dv_config
    val storage_input_roots_file
    val central_site_id
    val attempt_id
    val central_attempt_root
    val central_output_root
    val training_image
    val singularity_executable
    val learning_rate
    val batch_size
    val local_epochs
    val optimizer
    val momentum
    val use_ema
    val ema_momentum
    val central_model_role

    output:
    path 'central_training_outputs'

    script:
    """
    set -euo pipefail
    test -s ${config_marker}
    test -d "${central_attempt_root}"
    ATTEMPT_ROOT=\$(realpath -m "${central_attempt_root}")
    OUTPUT_ROOT=\$(realpath -m "${central_output_root}")
    case "\${OUTPUT_ROOT}" in "\${ATTEMPT_ROOT}"/*) ;; *)
      echo 'central output root must be beneath the immutable central attempt root' >&2; exit 2 ;;
    esac
    if [[ -e "\${OUTPUT_ROOT}" ]] && find "\${OUTPUT_ROOT}" -mindepth 1 -print -quit | grep -q .; then
      echo 'central output root is not empty; refusing to train into an existing attempt' >&2; exit 2
    fi
    python3 ${projectDir}/scripts/validate_central_training_paths.py \\
      --input-root ${params.input_allowlist_root} --runtime-root ${params.runtime_allowlist_root} \\
      --storage-input-roots-file "${storage_input_roots_file}" \\
      --attempt-root ${central_attempt_root} --output-root ${central_output_root} \\
      --dv-config ${dv_config} --checkpoint-index ${base_checkpoint_index} \\
      --checkpoint-data ${base_checkpoint_data} --make-examples-image ${params.make_examples_image} \\
      --training-image ${training_image} --samtools ${params.samtools_executable} \\
      --singularity ${singularity_executable} --shuffle-python ${params.shuffle_python} \\
      --shuffle-script ${params.shuffle_script}
    mkdir -p central_training_outputs
    CHECKPOINT_PREFIX=\$(basename "${base_checkpoint_index}" .index)
    if [[ ! "${base_checkpoint_index}" -ef "./\${CHECKPOINT_PREFIX}.index" ]]; then
      cp "${base_checkpoint_index}" "./\${CHECKPOINT_PREFIX}.index"
    fi
    if [[ ! "${base_checkpoint_data}" -ef "./\${CHECKPOINT_PREFIX}.data-00000-of-00001" ]]; then
      cp "${base_checkpoint_data}" "./\${CHECKPOINT_PREFIX}.data-00000-of-00001"
    fi
    python3 ${projectDir}/scripts/rewrite_dataset_config.py \\
      --input ${train_datasets}/train.dataset_config.pbtxt --output train_local.dataset_config.pbtxt \\
      --name CENTRAL_train --tfrecord-pattern "\$(pwd)/${train_datasets}/train.shuffled*.tfrecord.gz"
    python3 ${projectDir}/scripts/rewrite_dataset_config.py \\
      --input ${tune_datasets}/tune.dataset_config.pbtxt --output tune_local.dataset_config.pbtxt \\
      --name CENTRAL_validation --tfrecord-pattern "\$(pwd)/${tune_datasets}/tune.shuffled*.tfrecord.gz"
    ${singularity_executable} exec --nv --bind \$(pwd):\$(pwd),${projectDir}:${projectDir} ${training_image} \\
      /opt/deepvariant/bin/train \\
        --config=${dv_config}:exome \\
        --config.init_checkpoint=\$(pwd)/\${CHECKPOINT_PREFIX} \\
        --config.train_dataset_pbtxt=\$(pwd)/train_local.dataset_config.pbtxt \\
        --config.tune_dataset_pbtxt=\$(pwd)/tune_local.dataset_config.pbtxt \\
        --config.learning_rate=${learning_rate} --config.batch_size=${batch_size} \\
        --config.optimizer=${optimizer} --config.momentum=${momentum} \\
        --config.use_ema=${use_ema} --config.ema_momentum=${ema_momentum} \\
        --config.num_epochs=${local_epochs} --experiment_dir=\$(pwd)
    cp -R checkpoints/. central_training_outputs/
    cp train_local.dataset_config.pbtxt central_training_outputs/train.dataset_config.pbtxt
    cp tune_local.dataset_config.pbtxt central_training_outputs/tune.dataset_config.pbtxt
    mkdir -p "\${OUTPUT_ROOT}"
    cp -R central_training_outputs/. "\${OUTPUT_ROOT}/"
    printf '%s\\n' '{"model_role":"${central_model_role}","evaluation_used_for_training":false}' \\
      > "\${OUTPUT_ROOT}/training_provenance.json"
    """
}

process DeepVariantFedProxTrain {
    tag "${objective_method}-${site_id}-round-${round_id}"
    cpus { params.train_threads }
    input:
    path config_marker
    path train_datasets
    path tune_datasets
    path round_start_bundle
    path base_checkpoint_index
    path base_checkpoint_data
    path dv_config
    val site_id
    val round_id
    val attempt_id
    val attempt_root
    val experiment_id
    val config_hash
    val round_start_checkpoint_id
    val resume_fingerprint
    val federated_seed
    val assignment_id
    val training_sample_count
    val mu
    val objective_method
    val local_epochs
    val tune_every_steps
    val batch_size
    val learning_rate
    val optimizer
    val momentum
    val use_ema
    val ema_momentum
    val freeze_through
    val training_image
    val singularity_executable

    output:
    path 'client_training_outputs'

    script:
    def directTfrecords = params.skip_tfrecord_shuffle?.toString()?.toBoolean()
    def trainGlob = directTfrecords ? 'train*.tfrecord-*-of-*.gz' : 'train.shuffled*.tfrecord.gz'
    def tuneGlob = directTfrecords ? 'tune*.tfrecord-*-of-*.gz' : 'tune.shuffled*.tfrecord.gz'
    def proximalArgs = objective_method == 'fedprox' ? "--fedprox_mu=${mu}" : ''
    """
    set -euo pipefail
    test -e ${config_marker}
    test -s ${base_checkpoint_index}
    test -s ${base_checkpoint_data}
    ROUND_START_BUNDLE_PATH=\$(readlink -f "${round_start_bundle}")
    TRAIN_DATASETS_PATH=\$(readlink -f "${train_datasets}")
    TUNE_DATASETS_PATH=\$(readlink -f "${tune_datasets}")
    DV_CONFIG_PATH=\$(readlink -f "${dv_config}")
    CHECKPOINT_INDEX_PATH=\$(readlink -f "${base_checkpoint_index}")
    CHECKPOINT_DATA_PATH=\$(readlink -f "${base_checkpoint_data}")
    BASE_CHECKPOINT_PREFIX="\$(pwd)/deepvariant.wes.ckpt"
    ATTEMPT_ROOT_PATH=\$(readlink -f "${attempt_root}")
    FEDERATED_EXPERIMENT_DIR="\${ATTEMPT_ROOT_PATH}/local_checkpoint/training"
    mkdir -p "\${FEDERATED_EXPERIMENT_DIR}"
    test -s "\${ROUND_START_BUNDLE_PATH}/manifest.json"
    mkdir -p deepvariant_source client_training_outputs
    ${singularity_executable} exec --containall --no-home --cleanenv --pwd \$(pwd) --bind \$(pwd):\$(pwd) ${training_image} \\
      cat /opt/deepvariant/bin/train.zip > deepvariant_source/train.zip
    python3 ${projectDir}/scripts/patch_deepvariant_fedprox.py \\
      --train-zip deepvariant_source/train.zip --source-root deepvariant_source/source \\
      --metadata deepvariant_source/fedprox_hook.json
    PATCHED_TRAIN_PY=\$(python3 -c 'import json,pathlib; print(pathlib.Path(json.load(open("deepvariant_source/fedprox_hook.json"))["source"]).resolve())')
    test -s "\${PATCHED_TRAIN_PY}"
    DEEPVARIANT_IMPORT_ROOT=\$(dirname "\$(dirname "\${PATCHED_TRAIN_PY}")")
    test -s "\${DEEPVARIANT_IMPORT_ROOT}/deepvariant/train.py"
    ${singularity_executable} exec --nv --containall --no-home --cleanenv --pwd \$(pwd) --bind \$(pwd):\$(pwd),${projectDir}/scripts:${projectDir}/scripts:ro,\${ROUND_START_BUNDLE_PATH}:\${ROUND_START_BUNDLE_PATH}:ro ${training_image} \\
      python3 ${projectDir}/scripts/prepare_fedprox_inputs.py \\
        --bundle \${ROUND_START_BUNDLE_PATH} --output-npz round_start.npz --output-schema round_start.schema.json \\
        --expected-schema-hash ${params.schema_hash} \\
        --expected-source-model-id ${round_start_checkpoint_id}

    python3 ${projectDir}/scripts/rewrite_dataset_config.py \\
      --input ${train_datasets}/train.dataset_config.pbtxt --output train_local.dataset_config.pbtxt \\
      --name ${site_id}_train --tfrecord-pattern "\$(pwd)/${train_datasets}/${trainGlob}"
    python3 ${projectDir}/scripts/rewrite_dataset_config.py \\
      --input ${tune_datasets}/tune.dataset_config.pbtxt --output tune_local.dataset_config.pbtxt \\
      --name ${site_id}_tune --tfrecord-pattern "\$(pwd)/${tune_datasets}/${tuneGlob}"

    export PYTHONPATH=\${DEEPVARIANT_IMPORT_ROOT}:\${PYTHONPATH:-}
    export TF_CPP_MIN_LOG_LEVEL=2
    ${singularity_executable} exec --nv --containall --no-home --cleanenv --pwd \$(pwd) --bind \$(pwd):\$(pwd),${projectDir}/scripts:${projectDir}/scripts:ro,/inputs:/inputs:ro,\${TRAIN_DATASETS_PATH}:\${TRAIN_DATASETS_PATH}:ro,\${TUNE_DATASETS_PATH}:\${TUNE_DATASETS_PATH}:ro,\${DV_CONFIG_PATH}:\${DV_CONFIG_PATH}:ro,\${CHECKPOINT_INDEX_PATH}:\${CHECKPOINT_INDEX_PATH}:ro,\${CHECKPOINT_DATA_PATH}:\${CHECKPOINT_DATA_PATH}:ro,\${ATTEMPT_ROOT_PATH}:\${ATTEMPT_ROOT_PATH} ${training_image} \\
      env PYTHONPATH=\${DEEPVARIANT_IMPORT_ROOT} DVFED_SEED=${federated_seed} \\
      python3 \${PATCHED_TRAIN_PY} \\
        --config=${dv_config}:exome \\
        --config.init_checkpoint=\${BASE_CHECKPOINT_PREFIX} \\
        --config.train_dataset_pbtxt=\$(pwd)/train_local.dataset_config.pbtxt \\
        --config.tune_dataset_pbtxt=\$(pwd)/tune_local.dataset_config.pbtxt \\
        --config.learning_rate=${learning_rate} --config.batch_size=${batch_size} \\
        --config.optimizer=${optimizer} --config.momentum=${momentum} \\
        --config.use_ema=${use_ema} --config.ema_momentum=${ema_momentum} \\
        --config.num_epochs=${local_epochs} --config.tune_every_steps=${tune_every_steps} \\
        --config.steps_per_iter=1 \\
        --experiment_dir=\${FEDERATED_EXPERIMENT_DIR} \\
        --federated_seed=${federated_seed} \\
        --resume_fingerprint=${resume_fingerprint} \\
        --round_start_checkpoint_id=${round_start_checkpoint_id} \\
        --freeze_through=${freeze_through} --client_objective_method=${objective_method} ${proximalArgs} \\
        --fedprox_round_start_npz=\$(pwd)/round_start.npz \\
        --fedprox_schema_json=\$(pwd)/round_start.schema.json \\
        --fedprox_update_npz=\$(pwd)/fedprox_update.npz \\
        --fedprox_metrics_json=\$(pwd)/fedprox_metrics.json

    ${singularity_executable} exec --containall --no-home --cleanenv --pwd \$(pwd) --bind \$(pwd):\$(pwd),${projectDir}/scripts:${projectDir}/scripts:ro ${training_image} \\
      python3 ${projectDir}/scripts/package_fedprox_update.py \\
        --update-npz fedprox_update.npz --round-start-npz round_start.npz \\
        --schema-json round_start.schema.json --trainer-metrics fedprox_metrics.json \\
        --output-dir client_training_outputs/update.bundle \\
        --experiment-id ${experiment_id} --site-id ${site_id} --round-id ${round_id} \\
        --attempt-id ${attempt_id} --round-start-checkpoint-id ${round_start_checkpoint_id} \\
        --config-hash ${config_hash} --client-objective-method ${objective_method} \\
        --resume-fingerprint ${resume_fingerprint} --assignment-id ${assignment_id} \\
        --seed ${federated_seed} --training-sample-count ${training_sample_count} \\
        --aggregation-method person_count_weighted_fedavg \\
        ${objective_method == 'fedprox' ? "--mu ${mu}" : ''} --optimizer ${optimizer} \\
        --momentum ${momentum} --use-ema ${use_ema} --ema-momentum ${ema_momentum} \\
        --freeze-through ${freeze_through} \\
        --learning-rate ${learning_rate} --batch-size ${batch_size} --expected-epochs ${local_epochs}

    cp -R client_training_outputs/update.bundle/. ${attempt_root}/update.bundle/
    cp fedprox_metrics.json ${attempt_root}/metrics.json
    """
}

process ServerHappyEvaluation {
    tag "server-happy-${split}"
    cpus { params.evaluation_threads }
    input:
    path config_marker
    path federation_config
    path benchmark_manifest
    path model_vcfs
    path reference
    path reference_fai
    path sdf
    val required_models
    val split
    val output_root
    val artifact_allowlist_root
    val hap_executable
    val hap_version
    val config_hash
    val benchmark_input_allowlist_root
    path silo_assignments
    path relatedness_audit
    path silo_diagnostics
    output:
    path "evaluation_${split}"
    script:
    def requiredModelArgs = required_models.collect { it.toString() }.join(' ')
    """
    test -s ${config_marker}
    python3 ${projectDir}/scripts/run_server_evaluation.py \
      --benchmark-manifest ${benchmark_manifest} \
      --config ${federation_config} \
      --required-models ${requiredModelArgs} \
      --model-vcfs ${model_vcfs} \
      --split ${split} \
      --reference ${reference} \
      --reference-fai ${reference_fai} \
      --reference-build ${params.reference_build} \
      --sdf ${sdf} \
      --output-root ${output_root}/${split} \
      --artifact-allowlist-root ${artifact_allowlist_root} \
      --hap-executable ${hap_executable} \
      --hap-version ${hap_version} \
      --threads ${task.cpus} \
      --config-hash ${config_hash} \
      --benchmark-input-allowlist-root ${benchmark_input_allowlist_root} \
      --silo-assignments ${silo_assignments} \
      --relatedness-audit ${relatedness_audit} \
      --silo-diagnostics ${silo_diagnostics}
    mkdir -p evaluation_${split}
    cp -R ${output_root}/${split}/. evaluation_${split}/
    """
}

process Stage35WesInputs {
    tag 'stage35-wes-input-staging'
    publishDir { params.stage35_output_dir }, mode: 'copy'
    cpus { params.stage35_workers ?: 2 }
    memory '32 GB'
    time '48h'
    errorStrategy 'terminate'

    input:
    path config_marker
    path stager
    path assignments
    path capture_metadata
    path storage_roots
    path federation_config
    path cram_map
    path reference
    path reference_fai
    path parabricks_reference
    path parabricks_reference_fai
    path samtools_image
    path bcftools_image
    val label_pattern
    val scratch_dir
    val workers
    val window_size
    val singularity_bin
    val python_bin
    val container_bind

    output:
    path 'stage35_inventories'

    script:
    """
    test -s ${config_marker}
    ${python_bin} ${stager} \\
      --assignments "${assignments}" \\
      --capture-metadata "${capture_metadata}" \\
      --storage-input-roots "${storage_roots}" \\
      --cram-map "${cram_map}" \\
      --label-pattern "${label_pattern}" \\
      --reference "${reference}" \\
      --reference-fai "${reference_fai}" \\
      --parabricks-reference "${parabricks_reference}" \\
      --parabricks-reference-fai "${parabricks_reference_fai}" \\
      --config "${federation_config}" \\
      --samtools-image "${samtools_image}" \\
      --bcftools-image "${bcftools_image}" \\
      --singularity "${singularity_bin}" \\
      --container-bind "${container_bind}" \\
      --scratch-dir "${scratch_dir}" \\
      --output-dir stage35_inventories \\
      --workers ${workers} \\
      --window-size ${window_size}
    """
}

workflow {
    def selectedFederationConfig = (params.action == 'stage35_inputs') ? params.stage35_federation_config : params.federation_config
    if (!selectedFederationConfig) error 'params.federation_config is required (stage35_inputs uses --stage35_federation_config)'
    config_ch = Channel.fromPath(selectedFederationConfig, checkIfExists: true)
    validated = ValidateFederatedConfig(config_ch)

    if (params.action == 'stage35_inputs') {
        required = ['stage35_assignments', 'stage35_capture_metadata', 'stage35_storage_roots',
                    'stage35_federation_config', 'stage35_scratch_dir', 'stage35_output_dir',
                    'stage35_cram_map', 'stage35_label_pattern', 'stage35_reference',
                    'stage35_reference_fai', 'stage35_parabricks_reference',
                    'stage35_parabricks_reference_fai', 'stage35_samtools_image', 'stage35_bcftools_image']
        missing = required.findAll { name -> !params.containsKey(name) || params[name] == null }
        if (missing) error "missing stage-35 WES staging parameters: ${missing.join(', ')}"
        Stage35WesInputs(
            validated,
            Channel.fromPath("${projectDir}/scripts/stage_stage35_wes_inputs.py", checkIfExists: true),
            Channel.fromPath(params.stage35_assignments, checkIfExists: true),
            Channel.fromPath(params.stage35_capture_metadata, checkIfExists: true),
            Channel.fromPath(params.stage35_storage_roots, checkIfExists: true),
            Channel.fromPath(params.stage35_federation_config, checkIfExists: true),
            Channel.fromPath(params.stage35_cram_map, checkIfExists: true),
            Channel.fromPath(params.stage35_reference, checkIfExists: true),
            Channel.fromPath(params.stage35_reference_fai, checkIfExists: true),
            Channel.fromPath(params.stage35_parabricks_reference, checkIfExists: true),
            Channel.fromPath(params.stage35_parabricks_reference_fai, checkIfExists: true),
            Channel.fromPath(params.stage35_samtools_image, checkIfExists: true),
            Channel.fromPath(params.stage35_bcftools_image, checkIfExists: true),
            Channel.value(params.stage35_label_pattern),
            Channel.value(params.stage35_scratch_dir),
            Channel.value(params.stage35_workers ?: 2),
            Channel.value(params.stage35_window_size ?: 5000000),
            Channel.value(params.stage35_singularity ?: 'singularity'),
            Channel.value(params.stage35_python ?: 'python3'),
            Channel.value(params.stage35_container_bind ?: '/n:/n'),
        )
    } else if (params.action == 'central_baseline_train') {
        centralManifestPurpose = 'central_baseline'
        centralModelRole = 'centralized_30_train_baseline'
        required = ['central_attempt_root', 'central_output_root', 'train_manifest', 'validation_manifest',
                    'reference', 'parabricks_reference', 'reference_fai', 'example_info', 'dv_config',
                    'input_allowlist_root', 'runtime_allowlist_root', 'silo_assignments',
                    'relatedness_audit', 'silo_diagnostics', 'base_checkpoint_index', 'base_checkpoint_data',
                    'storage_input_roots_file',
                    'make_examples_image', 'training_image', 'samtools_executable', 'reference_build',
                    'singularity_executable', 'shuffle_python', 'shuffle_script']
        missing = required.findAll { name -> !params.containsKey(name) || params[name] == null }
        if (missing) error "missing centralized WES training parameters: ${missing.join(', ')}"
        if (!params.central_attempt_root || !params.central_output_root)
            error 'central_attempt_root and central_output_root are required for isolated central training'
        training_inputs = PrepareTrainingDatasets(
            validated,
            Channel.fromPath(params.federation_config, checkIfExists: true),
            Channel.fromPath(params.train_manifest, checkIfExists: true),
            Channel.fromPath(params.validation_manifest, checkIfExists: true),
            Channel.fromPath(params.reference, checkIfExists: true),
            Channel.fromPath(params.parabricks_reference, checkIfExists: true),
            Channel.fromPath(params.reference_fai, checkIfExists: true),
            Channel.fromPath(params.example_info, checkIfExists: true),
            Channel.fromPath(params.silo_assignments, checkIfExists: true),
            Channel.fromPath(params.relatedness_audit, checkIfExists: true),
            Channel.fromPath(params.silo_diagnostics, checkIfExists: true),
            Channel.value('CENTRAL'), Channel.value(centralManifestPurpose), Channel.value(params.reference_build),
            Channel.value(params.input_allowlist_root), Channel.value(params.make_examples_image),
            Channel.value(params.samtools_executable), Channel.value(params.singularity_executable),
            Channel.value(params.shuffle_python), Channel.value(params.shuffle_script),
            Channel.value(params.runtime_allowlist_root)
        )
        DeepVariantCentralWesTrain(
            validated, training_inputs[0], training_inputs[1],
            Channel.fromPath(params.base_checkpoint_index, checkIfExists: true),
            Channel.fromPath(params.base_checkpoint_data, checkIfExists: true),
            Channel.fromPath(params.dv_config, checkIfExists: true),
            Channel.value(params.storage_input_roots_file),
            Channel.value('CENTRAL'), Channel.value(params.attempt_id ?: 'central-baseline'),
            Channel.value(params.central_attempt_root), Channel.value(params.central_output_root),
            Channel.value(params.training_image),
            Channel.value(params.singularity_executable), Channel.value(params.learning_rate ?: 0.0001),
            Channel.value(params.batch_size ?: 1024), Channel.value(params.local_epochs ?: 2),
            Channel.value(params.optimizer ?: 'sgd'), Channel.value(params.momentum ?: 0.9),
            Channel.value(params.use_ema == null ? true : params.use_ema),
            Channel.value(params.ema_momentum ?: 0.99),
            Channel.value(centralModelRole)
        )
    } else if (params.action == 'train') {
        required = ['attempt_root', 'round_start_bundle', 'site_id', 'round_id', 'attempt_id', 'experiment_id',
                    'config_hash', 'round_start_checkpoint_id', 'resume_fingerprint', 'federated_seed',
                    'assignment_id', 'training_sample_count',
                    'schema_hash', 'checkpoint_schema', 'train_manifest',
                    'validation_manifest', 'reference', 'parabricks_reference', 'reference_fai', 'example_info', 'dv_config', 'input_allowlist_root',
                    'runtime_allowlist_root',
                    'silo_assignments', 'relatedness_audit', 'silo_diagnostics', 'base_checkpoint_index',
                    'base_checkpoint_data', 'make_examples_image', 'training_image', 'samtools_executable',
                    'singularity_executable', 'shuffle_python', 'shuffle_script', 'freeze_through']
        missing = required.findAll { name -> !params.containsKey(name) || params[name] == null }
        if (missing) error "missing site training parameters: ${missing.join(', ')}"
        if (!params.attempt_root || !params.round_id || !params.attempt_id)
            error 'attempt_root, round_id, and attempt_id are required for isolated site training'
        def objectiveMethod = params.client_objective_method ?: 'fedprox'
        if (!(objectiveMethod in ['fedavg', 'fedprox'])) error 'client_objective_method must be fedavg or fedprox'
        def fedproxMu = null
        if (objectiveMethod == 'fedprox') {
            if (params.mu == null) error 'FedProx training requires mu > 0'
            fedproxMu = params.mu.toString().toBigDecimal()
            if (fedproxMu.compareTo(BigDecimal.ZERO) <= 0) error 'FedProx training requires mu > 0'
        } else if (params.mu != null) {
            error 'FedAvg training must not set mu'
        }
        if (!params.checkpoint_schema) error 'params.checkpoint_schema is required'
        gate = TrainingCompatibilityGate(
            validated, config_ch, Channel.fromPath(params.checkpoint_schema, checkIfExists: true),
            Channel.value(params.attempt_root),
            Channel.fromPath(params.round_start_bundle, checkIfExists: true),
            Channel.value(params.shared_checkpoint_root)
        )
        site_inputs = PrepareTrainingDatasets(
            gate,
            Channel.fromPath(params.federation_config, checkIfExists: true),
            Channel.fromPath(params.train_manifest, checkIfExists: true),
            Channel.fromPath(params.validation_manifest, checkIfExists: true),
            Channel.fromPath(params.reference, checkIfExists: true),
            Channel.fromPath(params.parabricks_reference, checkIfExists: true),
            Channel.fromPath(params.reference_fai, checkIfExists: true),
            Channel.fromPath(params.example_info, checkIfExists: true),
            Channel.fromPath(params.silo_assignments, checkIfExists: true),
            Channel.fromPath(params.relatedness_audit, checkIfExists: true),
            Channel.fromPath(params.silo_diagnostics, checkIfExists: true),
            Channel.value(params.site_id), Channel.value('client'), Channel.value(params.reference_build),
            Channel.value(params.input_allowlist_root), Channel.value(params.make_examples_image),
            Channel.value(params.samtools_executable), Channel.value(params.singularity_executable),
            Channel.value(params.shuffle_python), Channel.value(params.shuffle_script),
            Channel.value(params.runtime_allowlist_root)
        )
        DeepVariantFedProxTrain(
            gate, site_inputs[0], site_inputs[1],
            Channel.fromPath(params.round_start_bundle, checkIfExists: true),
            Channel.fromPath(params.base_checkpoint_index, checkIfExists: true),
            Channel.fromPath(params.base_checkpoint_data, checkIfExists: true),
            Channel.fromPath(params.dv_config, checkIfExists: true),
            Channel.value(params.site_id), Channel.value(params.round_id), Channel.value(params.attempt_id),
            Channel.value(params.attempt_root), Channel.value(params.experiment_id), Channel.value(params.config_hash),
            Channel.value(params.round_start_checkpoint_id), Channel.value(params.resume_fingerprint),
            Channel.value(params.federated_seed), Channel.value(params.assignment_id),
            Channel.value(params.training_sample_count), Channel.value(fedproxMu),
            Channel.value(objectiveMethod),
            Channel.value(params.local_epochs ?: 1), Channel.value(params.tune_every_steps ?: 5000),
            Channel.value(params.batch_size ?: 1024),
            Channel.value(params.learning_rate ?: 0.0001), Channel.value(params.optimizer ?: 'sgd'),
            Channel.value(params.momentum ?: 0.9), Channel.value(params.use_ema ?: true),
            Channel.value(params.ema_momentum ?: 0.99), Channel.value(params.freeze_through),
            Channel.value(params.training_image),
            Channel.value(params.singularity_executable)
        )
    } else if (params.action == 'evaluate') {
        required = ['server_eval_manifest', 'model_vcfs', 'reference', 'reference_fai', 'reference_build', 'sdf',
                    'output_root', 'server_artifact_allowlist_root', 'benchmark_input_allowlist_root',
                    'hap_executable', 'hap_version', 'config_hash', 'silo_assignments',
                    'relatedness_audit', 'silo_diagnostics', 'required_models']
        missing = required.findAll { name -> !params.containsKey(name) || params[name] == null }
        if (missing) error "missing server evaluation parameters: ${missing.join(', ')}"
        def requiredModels = params.required_models instanceof Collection
            ? params.required_models.collect { it.toString() }
            : params.required_models.toString().split(/[ ,]+/).findAll { it }
        if (!requiredModels || requiredModels.size() != requiredModels.toSet().size()
                || !requiredModels.contains('federated_final')
                || requiredModels.any { !(it in ['stock', 'centralized_finetuned', 'federated_final']) })
            error 'required_models must contain unique supported model IDs and include federated_final'
        ServerHappyEvaluation(
            validated,
            Channel.fromPath(params.federation_config, checkIfExists: true),
            Channel.fromPath(params.server_eval_manifest, checkIfExists: true),
            Channel.fromPath(params.model_vcfs, checkIfExists: true),
            Channel.fromPath(params.reference, checkIfExists: true),
            Channel.fromPath(params.reference_fai, checkIfExists: true),
            Channel.fromPath(params.sdf, checkIfExists: true),
            Channel.value(requiredModels),
            Channel.value(params.split ?: 'server_eval_test'),
            Channel.value(params.output_root),
            Channel.value(params.server_artifact_allowlist_root),
            Channel.value(params.hap_executable),
            Channel.value(params.hap_version),
            Channel.value(params.config_hash),
            Channel.value(params.benchmark_input_allowlist_root),
            Channel.fromPath(params.silo_assignments, checkIfExists: true),
            Channel.fromPath(params.relatedness_audit, checkIfExists: true),
            Channel.fromPath(params.silo_diagnostics, checkIfExists: true)
        )
    } else if (params.action != 'preflight') {
        error "action must be preflight, stage35_inputs, central_baseline_train, train, or evaluate"
    }
}
