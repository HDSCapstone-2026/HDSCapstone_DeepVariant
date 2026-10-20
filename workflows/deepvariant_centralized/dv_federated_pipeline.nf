#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// Module INCLUDE statements

/*
 * Pipeline parameters
 */

process StreamCRAM {
    tag { "${samp_id}_${region}" }

    // publishDir {"results/${samp_id}"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region)
    path ref
    path ref_fai

    output:
    tuple val(samp_id), val(region), path("*.bam")

    script:
    def is_giab = samp_id==~ /HG00[1-7]/
    def base = is_giab ? params.giab_cram_base : params.cram_base
    def cram_url = "${base}/${samp_id}/${samp_id}.cram"
    def bam_name = "${samp_id}_${region.replace(':', '_')}.bam"
    """
    samtools view -b -T ${ref} -o ${bam_name} ${cram_url} ${region}
    """
}

process IndexBAM {
    tag { "${samp_id}_${region}" }

    // publishDir {"results/${samp_id}"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(bam_file)

    output:
    tuple val(samp_id), val(region), path(bam_file), path("${bam_file}.bai")

    script:
    """
    samtools index ${bam_file}
    """
}

process ExtractCohortTruth {
    tag { "${samp_id}_${region}" }
    
    input:
    tuple val(samp_id), val(region)

    output:
    tuple val(samp_id), val(region), path("${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz"), path("${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz.tbi")

    script:
    def chrom = region.split(':')[0]
    def cohort_url = "https://1000genomes-dragen-v4-4-7.s3.amazonaws.com/data/cohorts/gvcf-genotyper-dragen-4.4.7/hg38/3202-samples-cohort/biallelic-vcf/3202_samples_cohort_gg_${chrom}.biallelic.vcf.gz"
    """
    set -o pipefail
    bcftools view -r ${region} -s ${samp_id} --trim-alt-alleles -Ou "${cohort_url}" \\
        | bcftools norm -m +any -Ou \\
        | bcftools annotate -x INFO -Oz -o ${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz
    bcftools index -t ${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz
    """
}

process ExtractTruth {
    tag { "${samp_id}_${region}" }
    errorStrategy 'retry'
    maxRetries 2
    
    input:
    tuple val(samp_id), val(region), val(label_policy)
    path training_confident_bed

    output:
    tuple val(samp_id), val(region), 
        path("${samp_id}_${region.replace(':','_')}_truth.vcf.gz"), 
        path("${samp_id}_${region.replace(':','_')}_truth.vcf.gz.tbi"), 
        path("${samp_id}_${region.replace(':','_')}_confident.bed")

    script:
    def rt = "${samp_id}_${region.replace(':','_')}"
    def chrom = region.split(':')[0]
    if (!(label_policy in ['cohort_vcf_pseudolabel', 'giab_for_available'])) {
        throw new IllegalArgumentException("unsupported training_label_policy: ${label_policy}")
    }
    if (label_policy == 'giab_for_available' && samp_id ==~ /HG00[1-7]/) {
        def tdir = "${params.giab_truth_dir}/${samp_id}"
        """
        set -o pipefail
        bcftools view -r ${region} ${tdir}/${samp_id}_GRCh38_1_22_v4.2.1_benchmark.vcf.gz -Oz -o ${rt}_truth.vcf.gz
        bcftools index -t ${rt}_truth.vcf.gz
        awk -v c="${chrom}" '\$1 == c' ${training_confident_bed} > ${rt}_confident.bed   # callable regions for training, as for 1000G samples
        """
    } else {
        def cohort_url = "https://1000genomes-dragen-v4-4-7.s3.amazonaws.com/data/cohorts/gvcf-genotyper-dragen-4.4.7/hg38/3202-samples-cohort/biallelic-vcf/3202_samples_cohort_gg_${chrom}.biallelic.vcf.gz"
        """
        set -o pipefail
        bcftools view -r ${region} -s ${samp_id} --trim-alt-alleles -Ou "${cohort_url}" \\
            | bcftools view -i 'GT="alt"' -Ou \\
            | bcftools norm -m +any -Ou \\
            | bcftools annotate -x INFO -Oz -o ${rt}_truth.vcf.gz
        bcftools index -t ${rt}_truth.vcf.gz
        awk -v c="${chrom}" '\$1 == c' ${training_confident_bed} > ${rt}_confident.bed
        """
    }
}

process Pb_MakeExamples {
    tag { "${samp_id}_${silo_id}_${split}_${region}" }

    // publishDir {"training/${split}/examples"}, mode: 'copy'

    input:
    tuple val(samp_id), val(silo_id), val(split), val(region), path(bam_file), path(bai_file), path(truth_vcf), path(truth_vcf_tbi), path(confident_bed)
    path ref
    path ref_fai
    path example_info_template

    output:
    tuple val(samp_id), val(silo_id), val(split), path("${samp_id}_${split}_${region.replace(':','_')}.tfrecord-*.gz"), path("example_info.json")

    script:
    def region_tag=region.replace(':', '_')
    def streams = 2
    def threads_per_stream = Math.max(1, (task.cpus / streams) as int)
    """
    cp -L ${bam_file} reads.bam && cp -L ${bai_file} reads.bam.bai   # pbrun follows symlinks; keep BAM+BAI side by side
    
    # Pb only loads the -L contig, so the confident BED must not name other contigs
    awk -v c="${region.tokenize(':')[0]}" '\$1 == c' ${confident_bed} > confident_region.bed

    pbrun make_examples \\
    --ref ${ref} \\
    --reads reads.bam \\
    -L ${region} \\
    --truth-variants ${truth_vcf} \\
    --examples "${samp_id}_${split}_${region_tag}.tfrecord.gz" \\
    --confident-regions confident_region.bed \\
    --num-gpus 1 \\
    --num-streams-per-gpu ${streams} \\
    --num-cpu-threads-per-stream ${threads_per_stream} \\
    --disable-use-window-selector-model \\
    --channel-insert-size

    cp ${example_info_template} example_info.json
    
    # makes sure no bad shards are saved silently
    for s in *.tfrecord-*.gz; do gzip -t "\$s"; done
    """
}

process ShuffleExamples {
    tag { "${silo_id}_${split}" }

    // publishDir {"training/${split}_shuffled"}, mode: 'copy'

    input:
    tuple val(silo_id), val(split), path(tfrecords), path(example_info)

    output:
    tuple val(silo_id), val(split), path("${silo_id}_${split}.shuffled*.tfrecord.gz"), path("${silo_id}_${split}_dataset_config.pbtxt"), path("example_info.json")

    script:
    def nonempty = (tfrecords instanceof List ? tfrecords : [tfrecords]).findAll {it.size() > 1000}
    def input_list = nonempty.join(',')
    """
    # Flower's Python environment is inherited by SLURM tasks. Keep its
    # Python 3.10 search paths from contaminating Miniforge's base Python.
    unset PYTHONHOME PYTHONPATH
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda env list | awk '\$1 == "dv_shuffle" { found=1 } END { exit !found }' || {
        echo "Required conda environment dv_shuffle is missing; create it before running ShuffleExamples." >&2
        exit 1
    }
    conda activate dv_shuffle
    python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version; print(sys.executable)'

    python3 ${projectDir}/src/shuffle_tfrecords_beam.py \\
        --input_pattern_list="${input_list}" \\
        --output_pattern_prefix="\$(pwd)/${silo_id}_${split}.shuffled" \\
        --output_dataset_config_pbtxt="\$(pwd)/${silo_id}_${split}_dataset_config.pbtxt" \\
        --output_dataset_name="${silo_id}_${split}" \\
        --runner=DirectRunner \\
        --direct_num_workers=1 \\
        --job_server_timeout=600
    """
}

process Pb_Shuffle {
    tag { "${samp_id}_${split}" }

    publishDir {"training/${split}_shuffled"}, mode: 'copy'

    input:
    tuple val(samp_id), val(split), path(tfrecords), path(example_info)

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}.shuffled*.tfrecord.gz"), path("${samp_id}_${split}_dataset_config.pbtxt"), path("example_info.json")

    script:
    def nonempty = (tfrecords instanceof List ? tfrecords : [tfrecords]).findAll {it.size() > 1000}
    def input_list = nonempty.collect { '$PWD/' + it.name }.join(' ')
    """
    pbrun shuffle \\
    --input-pattern-list ${input_list} \\
    --output-pattern-prefix "\$(pwd)/${samp_id}_${split}.shuffled" \\
    --output-dataset-config-pbtxt "\$(pwd)/${samp_id}_${split}_dataset_config.pbtxt" \\
    --output-dataset-name "${samp_id}_${split}" \\
    --direct-num-workers ${task.cpus}
    """
}

process Train {
    tag { "${silo_id}" }

    // Federated-only output, isolated by silo, round, and attempt.
    publishDir { "${params.output_root ?: params.scratch}/sites/${silo_id}/rounds/${round_id}/${attempt_id}" }, mode: 'copy'

    input:
    tuple val(silo_id), path(train_tfrecords), path(train_pbtxt_ref), path(tune_tfrecords), path(tune_pbtxt_ref), path(example_info), val(round_id), val(attempt_id), val(parent_checkpoint_id)
    path dv_config
    path checkpoint_index
    path checkpoint_data
    path global_parameter_bundle
    path tensor_policy
    path checkpoint_codec_script

    output:
    path("checkpoints")
    path("update_bundle", type: 'dir')
    path("result.json")
    path("status.json")
    path("metrics.json")

    script:
    def checkpoint_prefix = checkpoint_index.name.replace('.index', '')
    """
    TRAIN_N=\$(grep num_examples ${train_pbtxt_ref} | awk '{print \$2}')
    TUNE_N=\$(grep num_examples ${tune_pbtxt_ref} | awk '{print \$2}')
    test "\$TRAIN_N" -gt 0
    test "\$TUNE_N" -gt 0
    TRAIN_PAT=\$(basename "\$(grep tfrecord_path ${train_pbtxt_ref} | cut -d'"' -f2)")
    TUNE_PAT=\$(basename  "\$(grep tfrecord_path ${tune_pbtxt_ref} | cut -d'"' -f2)")

    cat > train_local.pbtxt << EOF
    name: "${silo_id}_train"
    tfrecord_path: "\$(pwd)/\${TRAIN_PAT}"
    num_examples: \${TRAIN_N}
    EOF

    cat > tune_local.pbtxt << EOF
    name: "${silo_id}_tune"
    tfrecord_path: "\$(pwd)/\${TUNE_PAT}"
    num_examples: \${TUNE_N}
    EOF

    # Reconstruct from the fixed round-zero template plus global model arrays.
    # Optimizer slots/counters are not exchanged and are reset for every silo.
    mkdir -p round_init
    python3 ${checkpoint_codec_script} materialize \\
        --template-checkpoint-prefix "\$(pwd)/${checkpoint_prefix}" \\
        --bundle-dir ${global_parameter_bundle} \\
        --tensor-policy ${tensor_policy} \\
        --output-prefix "\$(pwd)/round_init/deepvariant.ckpt"

    /opt/deepvariant/bin/train \\
        --config=\$(pwd)/${dv_config}:wgs \\
        --config.init_checkpoint=\$(pwd)/round_init/deepvariant.ckpt \\
        --config.train_dataset_pbtxt=train_local.pbtxt \\
        --config.tune_dataset_pbtxt=tune_local.pbtxt \\
        --config.learning_rate=${params.learning_rate ?: 0.0001} \\
        --config.batch_size=${params.batch_size ?: 1024} \\
        --experiment_dir=\$(pwd)

    if [ -f checkpoints/ema/checkpoint ]; then
        CKPT_NAME=\$(grep '^model_checkpoint_path:' checkpoints/ema/checkpoint | cut -d'"' -f2)
        CKPT_PREFIX="\$(pwd)/checkpoints/ema/\$CKPT_NAME"
    elif [ -f checkpoints/checkpoint ]; then
        CKPT_NAME=\$(grep '^model_checkpoint_path:' checkpoints/checkpoint | cut -d'"' -f2)
        CKPT_PREFIX="\$(pwd)/checkpoints/\$CKPT_NAME"
    else
        echo "DeepVariant training produced no checkpoint pointer" >&2
        exit 1
    fi
    cat > round_metadata.json << EOF
    {
      "silo_id": "${silo_id}",
      "round_id": ${round_id},
      "attempt_id": "${attempt_id}",
      "parent_checkpoint_id": "${parent_checkpoint_id}",
      "checkpoint_id": "${silo_id}_round_${round_id}_${attempt_id}",
      "num_train_examples": \$TRAIN_N,
      "num_validation_examples": \$TUNE_N,
      "status": "completed",
      "created_at": "\$(date -u +%Y-%m-%dT%H:%M:%SZ)",
      "metrics": {}
    }
    EOF
    python3 ${checkpoint_codec_script} export \\
        --checkpoint-prefix "\$CKPT_PREFIX" \\
        --output-dir update_bundle \\
        --tensor-policy ${tensor_policy} \\
        --metadata-json round_metadata.json
    python3 - <<'PY'
    import json, os
    from pathlib import Path
    source = json.loads(Path('round_metadata.json').read_text())
    bundle = json.loads(Path('update_bundle/manifest.json').read_text())
    result = {**source, 'checkpoint_bundle': 'update_bundle',
              'bundle_schema_hash': bundle['schema_hash'],
              'bundle_sha256': bundle['parameters_sha256']}
    status = {key: source[key] for key in (
        'status', 'silo_id', 'round_id', 'attempt_id', 'parent_checkpoint_id', 'checkpoint_id'
    )}
    metrics = {key: source[key] for key in (
        'silo_id', 'round_id', 'num_train_examples', 'num_validation_examples', 'metrics'
    )}
    for name, value in [('result.json', result), ('status.json', status), ('metrics.json', metrics)]:
        temp = Path(name + '.tmp')
        temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\\n')
        os.replace(temp, name)
    PY
    """

}

process ExportSavedModel {
    tag { model_tag }

    input:
    tuple val(model_tag), path(ckpt_dir), path(example_info)
    path export_script

    output:
    tuple val(model_tag), path("savedmodel_${model_tag}")

    script:
    """
    # Fine-tuned run: newest EMA checkpoint
    # Pre-trained: The single *.ckpt in the dir

    if [ -f ${ckpt_dir}/ema/checkpoint ]; then
        NAME=\$(grep '^model_checkpoint_path:' ${ckpt_dir}/ema/checkpoint | cut -d'"' -f2)
        PREFIX=${ckpt_dir}/ema/\${NAME}
    elif [ -f ${ckpt_dir}/checkpoint ]; then
        NAME=\$(grep '^model_checkpoint_path:' ${ckpt_dir}/checkpoint | cut -d'"' -f2)
        PREFIX=${ckpt_dir}/\${NAME}
    else 
        PREFIX=\$(ls ${ckpt_dir}/*.index | head -1); PREFIX=\${PREFIX%.index}
    fi

    DVZIP=\$(ls /opt/deepvariant/bin/train.zip /opt/deepvariant/bin/call_variants.zip 2>/dev/null | head -1)
    python3 -m zipfile -e \${DVZIP} dvzip
    DVROOT=\$(dirname \$(dirname \$(find dvzip -path '*/deepvariant/keras_modeling.py' | head -1)))
    export PYTHONPATH=\$(pwd)/\${DVROOT}:\${PYTHONPATH:-}
    export TF_CPP_MIN_LOG_LEVEL=2
    python3 ${export_script} \${PREFIX} ${example_info} savedmodel_${model_tag}
    rm -rf dvzip
    """
}

process ConvertOnnx {
    tag { model_tag }

    input:
    tuple val(model_tag), path(savedmodel)

    output:
    tuple val(model_tag), path("${model_tag}.onnx")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate dv_onnx

    # Match NVIDIA's stock engine: input "input_1" [128,100,221,7], output "classification" [128,3]
    python3 -m tf2onnx.convert --saved-model ${savedmodel} --opset 17 \\
        --rename-inputs input_1 --rename-outputs classification \\
        --output tmp.onnx

    python3 - <<'EOF'
import onnx
m = onnx.load("tmp.onnx")
for t in list(m.graph.input) + list(m.graph.output):
    t.type.tensor_type.shape.dim[0].dim_value = 128   # Parabricks uses a fixed batch of 128
    print(t.name, [d.dim_value for d in t.type.tensor_type.shape.dim])
onnx.save(m, "${model_tag}.onnx")
EOF
    """
}

process BuildPbEngine {
    tag { model_tag }

    publishDir { "training/engines" }, mode: 'copy'

    input:
    tuple val(model_tag), path(onnx), path(example_info)

    output:
    tuple val(model_tag), path("${model_tag}.eng")

    script:
    """
    # Parabricks 4.7 engines are built with TensorRT 10.14.x; a mismatched version will not load.
    trtexec --help 2>&1 | grep -q 'TensorRT v1014' || { echo "Need TensorRT 10.14.x"; trtexec --help 2>&1 | grep -o 'TensorRT v[0-9]*'; exit 1; }
    
    # A TensorRT engine only runs on the GPU type it was built on: build on the same partition as Pb_DeepVariantCustom
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    
    trtexec --onnx=${onnx} --saveEngine=${model_tag}.eng
    """
}

process Pb_DeepVariantCustom {
    tag {"${samp_id}_${region}_${model_tag}"}

    // publishDir {"results/${samp_id}/deepvariant_${model_tag}"}, mode: 'copy'
    publishDir { "${params.scratch}/results/${samp_id}/deepvariant_${model_tag}" }, mode: 'copy', pattern: '*.g.vcf.gz'
    publishDir { "results/${samp_id}/deepvariant_${model_tag}" },                   mode: 'copy', pattern: '*[!g].vcf.gz*'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file), val(model_tag), path(engine)
    path ref
    path ref_fai

    output:
    tuple val(model_tag), val(samp_id), val(region), path("${samp_id}_${region.replace(':','_')}_${model_tag}.vcf.gz"), path("${samp_id}_${region.replace(':','_')}_${model_tag}.g.vcf.gz")

    script:
    def pfx = "${samp_id}_${region.replace(':','_')}_${model_tag}"
    """
    cp -L ${bam_file} reads.bam && cp -L ${bai_file} reads.bam.bai   # pbrun follows symlinks; keep BAM+BAI side by side
    pbrun deepvariant \\
        --ref ${ref} \\
        --in-bam reads.bam \\
        -L ${region} \\
        --pb-model-file ${engine} \\
        --disable-small-model \\
        --gvcf \\
        --out-variants ${pfx}.g.vcf.gz \\
        --num-gpus 1 \\
        --num-streams-per-gpu 1    # converted engine is big (batch up to 1024); 4 default streams run out of GPU memory

    for f in *.vcf.gz; do 
        case "\$f" in 
            *.g.vcf.gz|${pfx}.vcf.gz) ;;
            *) mv "\$f" ${pfx}.vcf.gz ;;
        esac
    done
    """
}

process Pb_DeepVariantStock {
    tag { "${samp_id}_${region}_stock" }

    // publishDir {"results/${samp_id}/deepvariant_stock"}, mode: 'copy'
    publishDir { "${params.scratch}/results/${samp_id}/deepvariant_stock" }, mode: 'copy', pattern: '*.g.vcf.gz'
    publishDir { "results/${samp_id}/deepvariant_stock" },                   mode: 'copy', pattern: '*[!g].vcf.gz*'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file)
    path ref
    path ref_fai

    output:
    tuple val('stock'), val(samp_id), val(region), 
    path("${samp_id}_${region.replace(':','_')}_stock.vcf.gz"),
    path("${samp_id}_${region.replace(':','_')}_stock.g.vcf.gz")

    script:
    def pfx="${samp_id}_${region.replace(':','_')}_stock"
    """
    cp -L ${bam_file} reads.bam && cp -L ${bai_file} reads.bam.bai   # pbrun follows symlinks; keep BAM+BAI side by side
    pbrun deepvariant \\
        --ref=${ref} \\
        --in-bam reads.bam \\
        -L ${region} \\
        --gvcf \\
        --out-variants ${pfx}.g.vcf.gz \\
        --num-gpus 1
    
    for f in *.vcf.gz; do
        case "\$f" in 
            *.g.vcf.gz|${pfx}.vcf.gz) ;;
            *) mv "\$f" ${pfx}.vcf.gz ;;
        esac
    done
    """
}

process DeepVariantFineTuned {
    tag { "${samp_id}_${region}_finetuned" }

    publishDir {"results/${samp_id}/deepvariant_finetuned"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file)
    path ref
    path ref_fai
    path model_checkpoint_dir

    output:
    tuple val('finetuned'), val(samp_id), val(region), 
    path("${samp_id}_${region.replace(':','_')}_finetuned.vcf.gz"), 
    path("${samp_id}_${region.replace(':','_')}_finetuned.vcf.gz.tbi"), 
    path("${samp_id}_${region.replace(':','_')}_finetuned.g.vcf.gz")

    script:
    def region_tag=region.replace(':', '_')
    """
    CKPT_NAME=\$(grep '^model_checkpoint_path:' ${model_checkpoint_dir}/ema/checkpoint | cut -d'"' -f2)
    CKPT_PREFIX=${model_checkpoint_dir}/ema/\${CKPT_NAME}

    /opt/deepvariant/bin/run_deepvariant \\
        --model_type=WGS \\
        --customized_model=\${CKPT_PREFIX} \\
        --customized_model_json=${model_checkpoint_dir}/ema/example_info.json \\
        --ref=${ref} \\
        --reads=${bam_file} \\
        --regions=${region} \\
        --output_vcf=${samp_id}_${region_tag}_finetuned.vcf.gz \\
        --output_gvcf=${samp_id}_${region_tag}_finetuned.g.vcf.gz \\
        --intermediate_results_dir=intermediate \\
        --num_shards=${task.cpus}
    """
}

process GLnexus {
    tag { "${region}_${model_tag}" }

    // publishDir {"results/joint/${model_tag}"}, mode: 'copy'
    publishDir { "${params.scratch}/results/joint/${model_tag}" }, mode: 'copy'
    
    input:
    tuple val(model_tag), val(region), path(gvcfs)

    output:
    tuple val(model_tag), val(region), path("joint_${model_tag}.bcf")

    script:
    """
    glnexus_cli --config DeepVariantWGS ${gvcfs} > joint_${model_tag}.bcf
    """
}

process ExtractSampleVCF {
    tag { "${samp_id}_${region}_${model_tag}"}

    publishDir {"results/joint/${model_tag}"}
    
    input:
    tuple val(samp_id), val(region), val(model_tag), path(joint_bcf)

    output:
    tuple val(samp_id), val(region), val(model_tag), path("${samp_id}_from_joint_${model_tag}.vcf.gz"), path("${samp_id}_from_joint_${model_tag}.vcf.gz.tbi")

    script:
    """
    s=\$(bcftools query -l ${joint_bcf} | grep -E "^${samp_id}([-_.]|\$)" | head -1)
    
    [ -n "\$s" ] || { echo "no sample matching ${samp_id}" >&2; exit 1; }
    echo "\$s ${samp_id}" > rename.txt
    
    bcftools view -s "\$s" ${joint_bcf} -Oz -o tmp.vcf.gz
    bcftools reheader -s rename.txt -o ${samp_id}_from_joint_${model_tag}.vcf.gz tmp.vcf.gz
    bcftools index -t ${samp_id}_from_joint_${model_tag}.vcf.gz
    """
}

process RegionBed {
    tag { "${samp_id}_${region}" }

    input: 
    tuple val(samp_id), val(region)

    output:
    tuple val(samp_id), val(region), path("${samp_id}_${region.replace(':','_')}.bed")

    script:
    def parts = region.split(':')
    def chrom = parts[0]
    def coords = parts[1].split('-')
    """
    printf "${chrom}\\t${coords[0]}\\t${coords[1]}\\n" > ${samp_id}_${region.replace(':','_')}.bed
    """
}

process IntersectConfidentBed {
    tag { "${samp_id}_${region}" }

    input:
    tuple val(samp_id), val(region), path(region_bed), path(giab_bed)

    output:
    tuple val(samp_id), val(region), path("${samp_id}_confident.bed")

    script:
    """
    bedtools intersect -a ${giab_bed} -b ${region_bed} > ${samp_id}_confident.bed
    """

}

process HapPyEval {
    tag { "${samp_id}_${region}_${model_tag}" }

    publishDir {"results/joint/${model_tag}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), val(model_tag), path(vcf), path(vcf_tbi), path(confident_bed), path(truth_vcf), path(truth_vcf_tbi)
    path ref
    path ref_fai

    output:
    tuple val(samp_id), val(region), val(model_tag), path("${samp_id}_${model_tag}_happy_eval.*")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate happy_eval

    hap.py \\
        ${truth_vcf} \\
        ${vcf} \\
        -f ${confident_bed} \\
        -r ${ref} \\
        --engine-vcfeval-template ${projectDir}/refs/GRCh38_full.sdf \\
        -o ${samp_id}_${model_tag}_happy_eval \\
        --engine=vcfeval \\
        --threads=8
    """
}

process ROCplot {
    tag { "${samp_id}_${region}_${model_tag}" }

    publishDir {"results/joint/${model_tag}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), val(model_tag), path(happy_outputs)
    path roc_plot_script

    output:
    path("${samp_id}_${model_tag}_roc.png")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate happy_eval

    python ${roc_plot_script} ${samp_id}_${model_tag}_happy_eval.roc.all.csv.gz ${samp_id}_${model_tag}_roc.png
    """
}

def giabTruth(s) {
    def p = "${params.giab_truth_dir}/${s}/${s}_GRCh38_1_22_v4.2.1_benchmark"
    return [ file("${p}.vcf.gz"), file("${p}.vcf.gz.tbi"), file("${p}.bed") ]
}

workflow {
    // Nextflow CLI parameter overrides can arrive as strings (for example,
    // ``--training_only True``). Normalize the value before enforcing this
    // workflow's training-only contract.
    def trainingOnly = params.training_only == true ||
        params.training_only?.toString()?.equalsIgnoreCase('true')
    if (!trainingOnly) {
        throw new IllegalArgumentException('dv_federated_pipeline.nf only supports training_only=true')
    }
    ref_ch = Channel.fromPath(params.ref_path)
    ref_fai_ch = Channel.fromPath(params.ref_fai_path)
    example_info_ch = Channel.fromPath("${projectDir}/src/example_info_template.json")
    pb_ref_ch = Channel.fromPath(params.pb_ref_path)
    pb_ref_fai_ch = Channel.fromPath(params.pb_ref_fai_path)

    training_samples_ch = Channel
        .fromPath(params.training_samples)
        .splitCsv(header:true)
        // Accept legacy sample/split/region CSVs and the silo manifest emitted
        // by prepare_silo_training_manifest.py. A missing silo column keeps
        // the legacy per-sample training behavior.
        .map { row ->
            def sample = row.sample_id ?: row.sample
            def silo = row.silo_id ?: row.silo ?: sample
            def rawSplit = row.split
            def split = rawSplit == 'validation' ? 'tune' : rawSplit
            tuple(sample, silo, split, row.region)
        }
        // Test assignments must not enter training-mode read/example generation.
        .filter { sample, silo, split, region -> split in ['train', 'tune'] }
    
    samples_ch = Channel
        .fromPath(params.samples)
        .splitCsv(header:true)
        .map {row -> tuple(row.sample, row.region)}

    eval_samples_ch = samples_ch.map {s, region -> s}.unique().filter { it ==~ /HG00[1-7]/ }

    all_regions_ch = training_samples_ch
        .map {s, silo, split, region -> tuple(s, region)}
        .unique()
    if (!params.training_only) {
        all_regions_ch = all_regions_ch.mix(samples_ch).unique()
    }
    
    bam_ch = StreamCRAM(all_regions_ch, ref_ch.first(), ref_fai_ch.first())
    indexed = IndexBAM(bam_ch)

    training_confident_bed_ch = Channel.fromPath(params.training_confident_bed)

    training_label_policy = params.training_label_policy ?: 'cohort_vcf_pseudolabel'
    cohort_regions_ch = training_samples_ch
        .map { s, silo, split, region -> tuple(s, region) }
        .unique()
        .map { s, region -> tuple(s, region, training_label_policy) }

    // --Training Branch: Join indexed BAMs back w split labels ---------------------------------------
    truth_out = ExtractTruth(cohort_regions_ch, training_confident_bed_ch.first())
    
    train_with_split = training_samples_ch
        .map {s, silo, split, region -> tuple("${s}_${region}", silo, split)}
        .join(indexed.map {s, region, bam, bai -> tuple("${s}_${region}", s, region, bam, bai)})
        .join(truth_out.map { s, region, tvcf, ttbi, bed -> tuple("${s}_${region}", tvcf, ttbi, bed)})
        .map {key, silo, split, s, region, bam, bai, tvcf, ttbi, bed -> tuple(s, silo, split, region, bam, bai, tvcf, ttbi, bed)}
    
    examples_out = Pb_MakeExamples(
        train_with_split, 
        pb_ref_ch.first(), pb_ref_fai_ch.first(),
        example_info_ch.first()
    )
    
    grouped_examples = examples_out
        .groupTuple(by: [1,2])      // combine every sample/region in one (silo, split)
        .map { sample_list, silo, split, tf_lists, info_list -> tuple(silo, split, tf_lists.flatten(), info_list[0]) }

    shuffled_out = ShuffleExamples(grouped_examples)

    dv_config_ch = Channel.fromPath("${projectDir}/training_config/dv_config.py")
    checkpoint_index_ch = Channel.fromPath(params.checkpoint_index)
    checkpoint_data_ch  = Channel.fromPath(params.checkpoint_data)
    global_parameter_bundle_ch = Channel.fromPath(params.global_parameter_bundle, type: 'dir')
    tensor_policy_ch = Channel.fromPath(params.tensor_policy)
    checkpoint_codec_ch = Channel.fromPath(params.checkpoint_codec_script)

    // --Split shuffled_out by split label for feeding into train -------
    train_shuffled = shuffled_out.filter {it[1] == 'train'}
        .map { silo, split, tf, pbtxt, info -> tuple(silo, tf, pbtxt) }

    train_tune_joined = train_shuffled
        .join(shuffled_out.filter { it[1] == 'tune' }.map { silo, split, tf, pbtxt, info -> tuple(silo, tf, pbtxt, info) })
        .map { silo, train_tf, train_pbtxt, tune_tf, tune_pbtxt, example_info ->
            tuple(silo, train_tf, train_pbtxt, tune_tf, tune_pbtxt, example_info,
                  params.round_id, params.attempt_id, params.parent_checkpoint_id)
        }
    
    model_ckpt_dir = Train(
        train_tune_joined,
        dv_config_ch.first(), checkpoint_index_ch.first(), checkpoint_data_ch.first(),
        global_parameter_bundle_ch.first(), tensor_policy_ch.first(), checkpoint_codec_ch.first()
    )
    
    // Training-only mode publishes one local checkpoint per silo and skips
    // export, calling, joint genotyping, and benchmark evaluation.
    if (!params.training_only) {
    // --Main Inference Branch: Join indexed BAMs back for DeepVariant ----------------------------------
    main_w_ids = samples_ch.map {s, region -> tuple("${s}_${region}")}
    
    dv_input = indexed
        .map {s, region, bam, bai -> tuple("${s}_${region}", s, region, bam, bai)}
        .join(main_w_ids.map {key -> tuple(key)})
        .map {key, s, region, bam, bai -> tuple(s, region, bam, bai)}

    export_script_ch = Channel.fromPath("${projectDir}/src/export_savedmodel.py")
    
    // fine-tuned checkpoint plus the pretrained one 
    ckpt_dirs = model_ckpt_dir.map { d -> tuple('finetuned', d) }
    if (params.validate_pb_conversion) {
        ckpt_dirs = ckpt_dirs.mix(
            Channel.fromPath("${projectDir}/checkpoints/wgs_pretrained", type: 'dir')
                   .map { d -> tuple('converted_stock', d) })
    }
    ckpt_with_info = ckpt_dirs.combine(example_info_ch)        // (tag, dir, example_info)

    saved = ExportSavedModel(ckpt_with_info, export_script_ch.first())
    onnx  = ConvertOnnx(saved)
    engines = BuildPbEngine(onnx.combine(example_info_ch))     // (tag, engine)
    
    dv_stock_out = Pb_DeepVariantStock(dv_input, pb_ref_ch.first(), pb_ref_fai_ch.first())
    dv_custom_out = Pb_DeepVariantCustom(dv_input.combine(engines), pb_ref_ch.first(), pb_ref_fai_ch.first())
    // dv_finetuned_out = DeepVariantFineTuned(dv_input, ref_ch.first(), ref_fai_ch.first(), model_ckpt_dir.first())
    
    dv_out = dv_stock_out.mix(dv_custom_out)

    gvcf_grouped = dv_out
        .map { tag, s, region, vcf, gvcf -> tuple(tag, region, gvcf) } 
        .groupTuple(by: [0,1])
    
    joint_out = GLnexus(gvcf_grouped)

    extract_input = joint_out
        .combine(eval_samples_ch)
        .map {model_tag, region, bcf, samp_id -> tuple(samp_id, region, model_tag, bcf) }

    extracted_out = ExtractSampleVCF(extract_input)

    eval_regions = samples_ch.filter { s, regions -> s ==~/HG00[1-7]/ }
    region_bed_ch = RegionBed(eval_regions)
    confident_ch = IntersectConfidentBed(
        region_bed_ch.map { s, region, rbed -> tuple(s, region, rbed, giabTruth(s)[2]) }
    )
    
    joined = extracted_out
        .combine(confident_ch)
        .filter { samp_id, region, model_tag, vcf, tbi, c_samp_id, c_region, bed -> samp_id == c_samp_id && region == c_region }
        .map { samp_id, region, model_tag, vcf, tbi, c_samp_id, c_region, bed -> 
            def t = giabTruth(samp_id)
            tuple(samp_id, region, model_tag, vcf, tbi, bed, t[0], t[1])
        }
    
    HapPyEval(joined, ref_ch.first(), ref_fai_ch.first())
    
    roc_plot_ch = Channel.fromPath("${projectDir}/src/roc_plot.py")
    ROCplot(HapPyEval.out, roc_plot_ch.first())
    }
}
