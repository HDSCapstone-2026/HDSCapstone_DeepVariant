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
    def url =  is_giab ? "${params.giab_bam_base}/${samp_id}${params.giab_bam_suffix}"
                           : kgExomeUrl(samp_id)
    def bam_name = "${samp_id}_${region.replace(':', '_')}.bam"
    """
    samtools view -b -T ${ref} -o ${bam_name} ${url} ${region}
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
    bcftools view -r ${region} -s ${samp_id} --trim-alt-alleles -Ou "${cohort_url}" \\
        | bcftools norm -m +any -Ou \\
        | bcftools annotate -x INFO -Oz -o ${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz
    bcftools index -t ${samp_id}_${region.replace(':','_')}_1000G_truth.vcf.gz
    """
}

process ExtractTruth {
    tag { "${samp_id}_${region}" }
    
    input:
    tuple val(samp_id), val(region)
    path training_confident_bed

    output:
    tuple val(samp_id), val(region), 
        path("${samp_id}_${region.replace(':','_')}_truth.vcf.gz"), 
        path("${samp_id}_${region.replace(':','_')}_truth.vcf.gz.tbi"), 
        path("${samp_id}_${region.replace(':','_')}_confident.bed")

    script:
    def rt = "${samp_id}_${region.replace(':','_')}"
    def chrom = region.split(':')[0]
    if (samp_id ==~ /HG00[1-7]/) {
        def t = giabTruth(samp_id)
        """
        bcftools view -r ${region} ${t[0]}  -Oz -o ${rt}_truth.vcf.gz
        bcftools index -t ${rt}_truth.vcf.gz
        awk -v c="${chrom}" '\$1 == c' ${t[2]} > ${rt}_confident.bed   # GIAB high-confidence regions for tuning/validation
        """
    } else if (region == 'exome') {
        def chroms = (1..22).collect { "chr${it}" }.join(' ')
        """
        for c in ${chroms}; do
          vcf=\$(echo '${params.kg_label_pattern}' | sed "s/{chrom}/\$c/")
          awk -v c=\$c '\$1 == c' ${params.kg_exome_bed} > \${c}.bed
          if bcftools view -h \$vcf | grep -q '^##contig=<ID=chr'; then
            cp \${c}.bed q.bed; echo "\$c \$c" > map.txt
          else
            sed 's/^chr//' \${c}.bed > q.bed; echo "\${c#chr} \$c" > map.txt
          fi
          bcftools view -s ${samp_id} -R q.bed -f PASS,. -v snps,indels \$vcf -Ou \\
            | bcftools view -i 'GT="alt"' -Ou \\
            | bcftools annotate --rename-chrs map.txt -Ou \\
            | bcftools norm -d all -Ob -o part_\${c}.bcf
        done
        bcftools concat \$(for c in ${chroms}; do echo part_\${c}.bcf; done) -Ou \\
          | bcftools sort -T ./sort_tmp -Oz -o ${rt}_truth.vcf.gz
        bcftools index -t ${rt}_truth.vcf.gz
        awk '\$1 ~ /^chr([1-9]|1[0-9]|2[0-2])\$/' ${params.kg_exome_bed} > ${rt}_confident.bed
        [ \$(bcftools view -H ${rt}_truth.vcf.gz | wc -l) -gt 0 ] || { echo "no labels for ${samp_id}" >&2; exit 1; }
        """
    } else {
        def vcf  = params.kg_label_pattern.replace('{chrom}', chrom)
        def bare = chrom.replaceFirst(/^chr/, '')
        """
        awk -v c="${chrom}" '\$1 == c' ${params.kg_exome_bed} > ${rt}_confident.bed
        if bcftools view -h ${vcf} | grep -q '^##contig=<ID=chr'; then
            cp ${rt}_confident.bed query.bed;               echo "${chrom} ${chrom}" > chrmap.txt
        else
            sed 's/^chr//' ${rt}_confident.bed > query.bed; echo "${bare} ${chrom}"  > chrmap.txt
        fi
        bcftools view -s ${samp_id} -R query.bed -f PASS,. -v snps,indels ${vcf} -Ou \\
            | bcftools view -i 'GT="alt"' -Ou \\
            | bcftools annotate --rename-chrs chrmap.txt -Ou \\
            | bcftools norm -d all -Ou \\
            | bcftools sort -T ./sort_tmp -Oz -o ${rt}_truth.vcf.gz
        bcftools index -t ${rt}_truth.vcf.gz
        [ \$(bcftools view -H ${rt}_truth.vcf.gz | wc -l) -gt 0 ] || { echo "no labels for ${samp_id} ${region}" >&2; exit 1; }
        """
    }
}

process Pb_MakeExamples {
    tag { "${samp_id}_${split}_${region}" }

    // publishDir {"training/${split}/examples"}, mode: 'copy'

    input:
    tuple val(samp_id), val(split), val(region), path(bam_file), path(bai_file), path(truth_vcf), path(truth_vcf_tbi), path(confident_bed), path(targets_bed)
    path ref
    path ref_fai
    path example_info

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}_${region.replace(':','_')}.tfrecord-*.gz"), path("example_info.json")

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
    --interval-file ${targets_bed} \\
    --use-wes-model \\
    --truth-variants ${truth_vcf} \\
    --examples "${samp_id}_${split}_${region_tag}.tfrecord.gz" \\
    --confident-regions confident_region.bed \\
    --num-gpus 1 \\
    --num-streams-per-gpu ${streams} \\
    --num-cpu-threads-per-stream ${threads_per_stream} \\
    --disable-use-window-selector-model \\
    --channel-insert-size

    cp ${example_info} example_info.json
    
    # makes sure no bad shards are saved silently
    for s in *.tfrecord-*.gz; do gzip -t "\$s"; done
    """
}

process ShuffleExamples {
    tag { "${samp_id}_${split}" }

    // publishDir {"training/${split}_shuffled"}, mode: 'copy'

    input:
    tuple val(samp_id), val(split), path(tfrecords), path(example_info)

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}.shuffled*.tfrecord.gz"), path("${samp_id}_${split}_dataset_config.pbtxt"), path("example_info.json")

    script:
    def nonempty = (tfrecords instanceof List ? tfrecords : [tfrecords]).findAll {it.size() > 1000}
    def input_list = nonempty.join(',')
    """
    source ${params.conda_sh}
    conda activate dv_shuffle

    python3 ${projectDir}/src/shuffle_tfrecords_beam.py \\
        --input_pattern_list="${input_list}" \\
        --output_pattern_prefix="\$(pwd)/${samp_id}_${split}.shuffled" \\
        --output_dataset_config_pbtxt="\$(pwd)/${samp_id}_${split}_dataset_config.pbtxt" \\
        --output_dataset_name="${samp_id}_${split}" \\
        --runner=apache_beam.runners.portability.fn_api_runner.FnApiRunner \\
        --direct_num_workers=1
    """
}

process Pb_Shuffle {
    tag { "${samp_id}_${split}" }

    publishDir {"${params.outdir}/${split}_shuffled"}, mode: 'copy'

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
    tag { "${samp_id}" }

    // publishDir { "training/experiment_${samp_id}" }, mode: 'copy'
    publishDir { "${params.outdir}/training/experiment_${samp_id}" }, mode: 'copy'

    input:
    tuple val(samp_id), path(train_tfrecords), path(train_pbtxt_ref), path(tune_tfrecords), path(tune_pbtxt_ref), path(example_info)
    path dv_config
    path checkpoint_index
    path checkpoint_data
    path train_frozen // wrapper for training; KEEPS SOME LAYERS FROZEN

    output:
    path("checkpoints")

    script:
    def checkpoint_prefix = checkpoint_index.name.replace('.index', '')
    """
    [ -e example_info.json ] || cp -L ${example_info} example_info.json
    TRAIN_N=\$(grep num_examples ${train_pbtxt_ref} | awk '{print \$2}')
    TUNE_N=\$(grep num_examples ${tune_pbtxt_ref} | awk '{print \$2}')
    TRAIN_PAT='*_train.tfrecord-*.gz'
    TUNE_PAT='*_tune.tfrecord-*.gz'

    cat > train_local.pbtxt << EOF
    name: "${samp_id}_train"
    tfrecord_path: "\$(pwd)/\${TRAIN_PAT}"
    num_examples: \${TRAIN_N}
    EOF

    cat > tune_local.pbtxt << EOF
    name: "${samp_id}_tune"
    tfrecord_path: "\$(pwd)/\${TUNE_PAT}"
    num_examples: \${TUNE_N}
    EOF


    python3 -m zipfile -e /opt/deepvariant/bin/train.zip dvzip
    DVROOT=\$(dirname \$(dirname \$(find dvzip -path '*/deepvariant/train.py' | head -1)))
    export PYTHONPATH=\$(pwd)/\${DVROOT}:\${PYTHONPATH:-}

    python3 ${train_frozen} \\
        --freeze_through=${params.freeze_through} \\
        --config=\$(pwd)/${dv_config}:exome \\
        --config.init_checkpoint=\$(pwd)/${checkpoint_prefix} \\
        --config.train_dataset_pbtxt=train_local.pbtxt \\
        --config.tune_dataset_pbtxt=tune_local.pbtxt \\
        --config.learning_rate=${params.learning_rate} \\
        --config.batch_size=1024 \\
        --config.warmup_steps=${params.warmup_steps} \\
        --warmup_start_lr=${params.warmup_start_lr} \\
        --config.num_epochs=${params.num_epochs} \\
        --config.learning_rate_num_epochs_per_decay=${params.lr_epochs_per_decay} \\
        --config.learning_rate_decay_rate=${params.lr_decay_rate} \\
        --config.tune_every_steps=${params.tune_every_steps} \\
        --experiment_dir=\$(pwd)
    rm -rf dvzip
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
    # Fine-tuned run: BEST!! EMA checkpoint
    # Pre-trained: The single *.ckpt in the dir

    if ls ${ckpt_dir}/ema/checkpoint-*.index >/dev/null 2>&1; then
        # best tune/f1_weighted: name is checkpoint-<step>-<metric>-1
        PREFIX=\$(ls ${ckpt_dir}/ema/checkpoint-*.index | sed 's/\\.index\$//' \\
                 | awk -F- '{print \$(NF-1) "\\t" \$0}' | sort -k1,1gr | head -1 | cut -f2)
        echo "Exporting \$PREFIX" >&2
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
    source ${params.conda_sh}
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

    publishDir { "${params.outdir}/engines" }, mode: 'copy'

    input:
    tuple val(model_tag), path(onnx), path(example_info)

    output:
    tuple val(model_tag), path("${model_tag}.eng")

    script:
    """
    # Parabricks 4.7 engines are built with TensorRT 10.14.x; a mismatched version will not load.
    trtexec --help > trt_help.txt 2>&1 || true
    grep -q 'TensorRT v1014' trt_help.txt || { echo "Need TensorRT 10.14.x"; grep -o 'TensorRT v[0-9]*' trt_help.txt; exit 1; }
    
    # A TensorRT engine only runs on the GPU type it was built on: build on the same partition as Pb_DeepVariantCustom
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    
    trtexec --onnx=${onnx} --saveEngine=${model_tag}.eng
    """
}

process Pb_DeepVariantCustom {
    tag {"${samp_id}_${region}_${model_tag}"}

    // publishDir {"results/${samp_id}/deepvariant_${model_tag}"}, mode: 'copy'
    publishDir { "${params.outdir}/${samp_id}/deepvariant_${model_tag}" }, mode: 'copy', pattern: '*.g.vcf.gz'
    publishDir { "${params.outdir}/${samp_id}/deepvariant_${model_tag}" },                   mode: 'copy', pattern: '*[!g].vcf.gz*'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file), path(targets_bed), val(model_tag), path(engine)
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
        --interval-file ${targets_bed} \\
        --use-wes-model \\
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
    publishDir { "${params.outdir}/${samp_id}/deepvariant_stock" }, mode: 'copy', pattern: '*.g.vcf.gz'
    publishDir { "${params.outdir}/${samp_id}/deepvariant_stock" },                   mode: 'copy', pattern: '*[!g].vcf.gz*'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file), path(targets_bed)
    path ref
    path ref_fai

    output:
    tuple val('stock'), val(samp_id), val(region), 
    path("${samp_id}_${region.replace(':','_')}_stock.vcf.gz"),
    path("${samp_id}_${region.replace(':','_')}_stock.g.vcf.gz")

    script:
    def pfx="${samp_id}_${region.replace(':','_')}_stock"
    """
    hostname; nvidia-smi --query-gpu=name,compute_mode,memory.used --format=csv
    cp -L ${bam_file} reads.bam && cp -L ${bai_file} reads.bam.bai   # pbrun follows symlinks; keep BAM+BAI side by side
    pbrun deepvariant \\
        --ref=${ref} \\
        --in-bam reads.bam \\
        --interval-file ${targets_bed} \\
        --use-wes-model \\
        --disable-small-model \\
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

    publishDir {"${params.outdir}/${samp_id}/deepvariant_finetuned"}, mode: 'copy'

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
    publishDir { "${params.outdir}/joint/${model_tag}" }, mode: 'copy'
    
    input:
    tuple val(model_tag), val(region), path(gvcfs)

    output:
    tuple val(model_tag), val(region), path("joint_${model_tag}.bcf")

    script:
    """
    glnexus_cli --config DeepVariant ${gvcfs} > joint_${model_tag}.bcf
    """
}

process ExtractSampleVCF {
    tag { "${samp_id}_${region}_${model_tag}"}

    publishDir {"${params.outdir}/joint/${model_tag}"}
    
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
    path capture_bed

    output:
    tuple val(samp_id), val(region), path("${samp_id}_${region.replace(':','_')}.targets.bed")

    script:
    def out   = "${samp_id}_${region.replace(':','_')}.targets.bed"
    if (region == 'exome') {
        """
        awk '\$1 ~ /^chr([1-9]|1[0-9]|2[0-2])\$/' ${capture_bed} | cut -f1-3 \\
            | sort -k1,1 -k2,2n | bedtools merge > ${out}
        test -s ${out} || { echo "No capture targets on chr1-22"; exit 1; }
        """
    } else {
        def parts = region.split(':')
        def chrom = parts[0]
        def window = parts.size() > 1 ? "${chrom}\\t${parts[1].split('-')[0]}\\t${parts[1].split('-')[1]}"
                                  : "${chrom}\\t0\\t999999999"
        // region may be a whole chromosome ("chr1") or a window ("chr1:1000-2000")
        """
        printf "${window}\\n" > window.bed
        bedtools intersect -a ${capture_bed} -b window.bed \\
            | sort -k1,1 -k2,2n | bedtools merge > ${out} 
        test -s ${out} || { echo "No capture targets in ${region}"; exit 1; }
        """
    }
}

process IntersectConfidentBed {
    tag { "${samp_id}_${region}" }

    input:
    tuple val(samp_id), val(region), path(region_bed), path(giab_bed)

    output:
    tuple val(samp_id), val(region), path("${samp_id}_${region.replace(':','_')}_eval.bed")

    script:
    def out = "${samp_id}_${region.replace(':','_')}_eval.bed"
    """
    set -o pipefail

    bedtools intersect -a ${giab_bed} -b ${region_bed} | sort -k1,1 -k2,2n > ${out}
    [ -s ${out} ] || { echo "empty eval BED for ${samp_id} ${region}" >&2; exit 1; }
    """

}


process HapPyEval {
    tag { "${samp_id}_${region}_${model_tag}" }

    publishDir {"${params.outdir}/joint/${model_tag}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), val(model_tag), path(vcf), path(vcf_tbi), path(confident_bed), path(truth_vcf), path(truth_vcf_tbi)
    path ref
    path ref_fai

    output:
    tuple val(samp_id), val(region), val(model_tag), path("${samp_id}_${model_tag}_happy_eval.*")

    script:
    """
    source ${params.conda_sh}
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

    publishDir {"${params.outdir}/joint/${model_tag}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), val(model_tag), path(happy_outputs)
    path roc_plot_script

    output:
    path("${samp_id}_${model_tag}_roc.png")

    script:
    """
    source ${params.conda_sh}
    conda activate happy_eval

    python ${roc_plot_script} ${samp_id}_${model_tag}_happy_eval.roc.all.csv.gz ${samp_id}_${model_tag}_roc.png
    """
}

def giabTruth(s) {
    def p   = "${params.giab_truth_dir}/${s}/${s}_GRCh38_1_22_v4.2.1_benchmark"
    def bed = file("${p}_noinconsistent.bed").exists() ? file("${p}_noinconsistent.bed") : file("${p}.bed")
    return [ file("${p}.vcf.gz"), file("${p}.vcf.gz.tbi"), bed ]
}

def kgExomeUrl(s) {
    def hit = file(params.kg_exome_map).readLines().find { it.startsWith("${s}\t") }
    if (!hit) error "No 1000 Genomes exome CRAM for ${s} in ${params.kg_exome_map}"
    return hit.split('\t')[1]
}

// ---- WHOLE COHORT PROCESSES -------------------------------------------
process FetchCram {
    tag { samp_id }

    input:
    tuple val(samp_id), path(targets_bed)
    path ref
    path ref_fai

    output:
    tuple val(samp_id), path("${samp_id}.target.cram"), path("${samp_id}.target.cram.crai")

    script:
    def is_giab = samp_id ==~ /HG00[1-7]/
    def url = is_giab ? "${params.giab_bam_base}/${samp_id}${params.giab_bam_suffix}" : kgExomeUrl(samp_id)
    def ext = url.endsWith('.cram') ? 'cram' : 'bam'
    def SAM = "singularity exec -B ${params.bind_dir} ${projectDir}/containers/samtools_latest.sif"
    """
    N=8
    S=\$(curl -sSIL "${url}" | awk 'tolower(\$1)=="content-length:"{s=\$2+0} END{print s+0}')
    [ "\$S" -gt 0 ] || { echo "no Content-Length for ${url}" >&2; exit 1; }

    # 8 byte ranges in parallel; wait on each one so a failed part fails the task
    pids=()
    for i in \$(seq 0 \$((N-1))); do
        a=\$(( i*S/N )); b=\$(( (i+1)*S/N - 1 ))
        curl -sS --fail --retry 5 --retry-all-errors --retry-delay 30 -r \$a-\$b -o part\$i "${url}" &
        pids+=(\$!)
    done
    for p in "\${pids[@]}"; do wait \$p; done

    # every part must be exactly its range size
    for i in \$(seq 0 \$((N-1))); do
        a=\$(( i*S/N )); b=\$(( (i+1)*S/N - 1 ))
        [ \$(stat -c%s part\$i) -eq \$(( b-a+1 )) ] || { echo "part\$i wrong size" >&2; exit 1; }
    done
    # EBI sometimes writes "<Error><Code>ConnectionClosedException..." (~250 bytes) over real data,
    # keeping the size: re-fetch 1 MB around each one and patch it in place
    fix_part() {
        local i=\$1 a=\$2 b=\$3 tries=0 off s e max
        max=\$(( b-a ))
        while off=\$(grep -abo '<Error><Code>' part\$i | head -1 | cut -d: -f1); [ -n "\$off" ]; do
            tries=\$((tries+1))
            [ \$tries -le 50 ] || { echo "part\$i: could not repair error text" >&2; return 1; }
            s=\$(( off > 4096 ? off-4096 : 0 )); e=\$(( s+1048575 )); [ \$e -gt \$max ] && e=\$max
            curl -sS --fail --retry 5 --retry-all-errors --retry-delay 10 -r \$((a+s))-\$((a+e)) -o fix.bin "${url}" || continue
            [ \$(stat -c%s fix.bin) -eq \$(( e-s+1 )) ] || continue
            grep -aq '<Error><Code>' fix.bin && continue
            dd if=fix.bin of=part\$i bs=1M conv=notrunc oflag=seek_bytes seek=\$s status=none
            echo "part\$i: patched EBI error text at byte \$(( a+off ))" >&2
        done
        rm -f fix.bin
    }
    for i in \$(seq 0 \$((N-1))); do
        a=\$(( i*S/N )); b=\$(( (i+1)*S/N - 1 ))
        fix_part \$i \$a \$b
    done
    cat \$(for i in \$(seq 0 \$((N-1))); do echo part\$i; done) > in.${ext} && rm -f part*
    [ \$(stat -c%s in.${ext}) -eq \$S ]

    # keep on-target reads only; decoding every target block also catches corrupt blocks
    ${SAM} samtools index -@ ${task.cpus} in.${ext}
    ${SAM} samtools view -C -@ ${task.cpus} -T ${ref} -L ${targets_bed} -o ${samp_id}.target.cram in.${ext}
    ${SAM} samtools index ${samp_id}.target.cram
    ${SAM} samtools quickcheck ${samp_id}.target.cram
    rm -f in.${ext} in.${ext}.*
    """
}

process StreamMakeExamples {
    tag { "${samp_id}_${split}" }

    input:
    tuple val(samp_id), path(cram), path(crai), val(split), val(region), path(truth_vcf), path(truth_vcf_tbi), path(confident_bed), path(targets_bed)
    path ref
    path ref_fai
    path pb_ref
    path pb_ref_fai
    path example_info

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}.tfrecord-*.gz"), path("example_info.json")

    script:
    def SAM = "singularity exec -B ${params.bind_dir} ${projectDir}/containers/samtools_latest.sif"
    def PB  = "singularity exec --nv -B ${params.bind_dir} ${projectDir}/containers/pb_train_4.3.2-1.sif"
    """
    export SINGULARITYENV_SSL_CERT_FILE=${params.cert_path} SINGULARITYENV_CURL_CA_BUNDLE=${params.cert_path}
    ${SAM} samtools view -b -@ ${task.cpus} -T ${ref} -o reads.bam ${cram}
    ${SAM} samtools index -@ ${task.cpus} reads.bam

    if [ "${params.use_gpu_lock}" = "true" ] && [ -z "\${SLURM_JOB_ID:-}" ]; then
        for g in 0 1 2 3; do exec 9>/tmp/dv_gpu_\$g.lock; flock -n 9 && { export CUDA_VISIBLE_DEVICES=\$g; break; }; done
        echo "using GPU \$CUDA_VISIBLE_DEVICES" >&2
    fi

    ${PB} pbrun make_examples \\
        --ref ${pb_ref} --reads reads.bam \\
        --interval-file ${targets_bed} --use-wes-model \\
        --truth-variants ${truth_vcf} --confident-regions ${confident_bed} \\
        --examples ${samp_id}_${split}.tfrecord.gz \\
        --num-gpus 1 --num-streams-per-gpu 2 --num-cpu-threads-per-stream ${(task.cpus / 2) as int} \\
        --disable-use-window-selector-model --channel-insert-size

    cp ${example_info} example_info.json
    for s in *.tfrecord-*.gz; do gzip -t "\$s"; done
    rm -f reads.bam reads.bam.bai
    rm -f \$(readlink -f ${cram}) \$(readlink -f ${crai})
    """
}

process StreamCall {
    tag { "${samp_id}" }
    publishDir { "${params.outdir}/${samp_id}" }, mode: 'copy', pattern: '*[!g].vcf.gz*'

    input:
    tuple val(samp_id), path(cram), path(crai), val(region), path(targets_bed), path(engine)
    path ref
    path ref_fai
    path pb_ref
    path pb_ref_fai

    output:
    tuple val(samp_id), val(region), path("${samp_id}_stock.vcf.gz"), path("${samp_id}_stock.vcf.gz.tbi"),
          path("${samp_id}_finetuned.vcf.gz"), path("${samp_id}_finetuned.vcf.gz.tbi"),
          path("${samp_id}_stock.g.vcf.gz"), path("${samp_id}_finetuned.g.vcf.gz")

    script:
    def SAM = "singularity exec -B ${params.bind_dir} ${projectDir}/containers/samtools_latest.sif"
    def PB  = "singularity exec --nv -B ${params.bind_dir} ${projectDir}/containers/parabricks_4.7.1-1.sif"
    """
    export SINGULARITYENV_SSL_CERT_FILE=${params.cert_path} SINGULARITYENV_CURL_CA_BUNDLE=${params.cert_path}
    
    if [ "${params.use_gpu_lock}" = "true" ] && [ -z "\${SLURM_JOB_ID:-}" ]; then
        for g in 0 1 2 3; do exec 9>/tmp/dv_gpu_\$g.lock; flock -n 9 && { export CUDA_VISIBLE_DEVICES=\$g; break; }; done
        echo "using GPU \$CUDA_VISIBLE_DEVICES" >&2
    fi
    
    ${SAM} samtools view -b -@ ${task.cpus} -T ${ref} -o reads.bam ${cram}
    ${SAM} samtools index -@ ${task.cpus} reads.bam

    ${PB} pbrun deepvariant \\
        --ref ${pb_ref} \\
        --in-bam reads.bam \\
        --interval-file ${targets_bed} \\
        --use-wes-model \\
        --disable-small-model \\
        --out-variants ${samp_id}_stock.g.vcf.gz \\
        --gvcf \\
        --num-gpus 1

    ${PB} pbrun deepvariant \\
        --ref ${pb_ref} \\
        --in-bam reads.bam \\
        --interval-file ${targets_bed} \\
        --use-wes-model \\
        --pb-model-file ${engine} \\
        --disable-small-model \\
        --out-variants ${samp_id}_finetuned.g.vcf.gz \\
        --gvcf \\
        --num-gpus 1 \\
        --num-streams-per-gpu 1

    ls -l *.vcf.gz*
    rm -f reads.bam reads.bam.bai
    """
}

process CountExamples {
    tag { "${exp}_${split}" }
    input:
    tuple val(exp), val(split), path(tfrecords), path(example_info)
    output:
    tuple val(exp), val(split), path(tfrecords), path("${split}.dataset_config.pbtxt"), path(example_info)
    script:
    """
    python3 - <<'EOF'
import glob, gzip, struct, os
import multiprocessing as mp

def count(f):
    n = 0
    with gzip.open(f, "rb") as fh:
        while True:
            h = fh.read(8)
            if len(h) < 8: break
            fh.seek(struct.unpack("<Q", h)[0] + 8, 1)   # skip length CRC, record, record CRC
            n += 1
    return n

files = sorted(glob.glob("*.tfrecord-*.gz"))
with mp.get_context("fork").Pool(${task.cpus}) as p:
    n = sum(p.map(count, files, chunksize=1))
cwd = os.getcwd()
open("${split}.dataset_config.pbtxt", "w").write(
    f'name: "${split}"\\ntfrecord_path: "{cwd}/.tfrecord-*.gz"\\nnum_examples: {n}\\n')
print("${split}", n)
EOF
    """
}


workflow {
    // train samples whose examples were already made in an earlier launch
    def done_train = params.extra_train_examples ?
        file(params.extra_train_examples).list().collect { it.replaceAll(/_train\.tfrecord-.*/, '') }.toSet() : [] as Set
    log.info "train samples with finished examples: ${done_train.size()}"

    // sample_split names whose examples already exist (made in an earlier run)
    def premade = params.premade_examples ?
        file(params.premade_examples).list().collect { it.replaceAll(/\.tfrecord-.*/, '') }.toSet() : [] as Set
    log.info "samples with premade examples: ${premade.size()}"

    // CRAMs downloaded on another instance (sample.target.cram + .crai)
    def predl = params.predownloaded_crams ?
        file(params.predownloaded_crams).list().findAll { it.endsWith('.target.cram') }.collect { it - '.target.cram' }.toSet() : [] as Set
    log.info "predownloaded CRAMs: ${predl.size()}"

    ref_ch          = Channel.fromPath(params.ref_path)
    ref_fai_ch      = Channel.fromPath(params.ref_fai_path)
    pb_ref_ch       = Channel.fromPath(params.pb_ref_path)
    pb_ref_fai_ch   = Channel.fromPath(params.pb_ref_fai_path)
    // Example-generation and export metadata must match the official WES seed.
    example_info_ch = Channel.fromPath("${params.ckpt_dir}/model.example_info.json", checkIfExists: true)
    capture_bed_ch  = Channel.fromPath(params.capture_bed)
    training_confident_bed_ch = Channel.fromPath(params.training_confident_bed)

    training_samples_ch = Channel.fromPath(params.training_samples).splitCsv(header: true)
        .map { row -> tuple(row.sample, row.split, row.region) }
        .filter { s, split, r -> !premade.contains("${s}_${split}".toString()) }
    samples_ch = Channel.fromPath(params.samples).splitCsv(header: true)
        .map { row -> tuple(row.sample, row.region) }

    // ---- targets and labels ----------------------------------------------------------
    all_regions_ch = samples_ch.mix(training_samples_ch.map { s, split, r -> tuple(s, r) }).unique()
    targets_ch     = RegionBed(all_regions_ch, capture_bed_ch.first())
    targets_keyed  = targets_ch.map { s, r, tbed -> tuple("${s}_${r}".toString(), tbed) }

    // ---- download each sample once (CPU) -------------------------------------------------
    fetch_input = training_samples_ch.map { s, split, r -> tuple(s, r) }
        .mix(samples_ch)
        .unique()
        .map { s, r -> tuple("${s}_${r}".toString(), s) }
        .join(targets_keyed)
        .map { k, s, tbed -> tuple(s, tbed) }
    crams = FetchCram(fetch_input.filter { s, tbed -> !predl.contains(s) }, ref_ch.first(), ref_fai_ch.first())
    if (params.predownloaded_crams) {
        crams = crams.mix(Channel.fromPath("${params.predownloaded_crams}/*.target.cram")
            .map { f -> tuple(f.name - '.target.cram', f, file("${f}.crai")) })
    }

    label_regions = training_samples_ch.map { s, split, r -> tuple(s, r) }
        .mix(samples_ch.filter { s, r -> !(s ==~ /HG00[1-7]/) })      // 1KGP test samples need labels too
        .unique()
    truth_out   = ExtractTruth(label_regions, training_confident_bed_ch.first())
    truth_keyed = truth_out.map { s, r, tvcf, ttbi, cbed -> tuple("${s}_${r}".toString(), tvcf, ttbi, cbed) }

    // ---- training ---------------------------------------------------------------------
    train_input = training_samples_ch
        .map { s, split, r -> tuple("${s}_${r}".toString(), s, split, r) }
        .join(truth_keyed)
        .join(targets_keyed)
        .map { k, s, split, r, tvcf, ttbi, cbed, tbed -> tuple(s, split, r, tvcf, ttbi, cbed, tbed) }
        .combine(crams, by: 0)
        .map { s, split, r, tvcf, ttbi, cbed, tbed, cram, crai -> tuple(s, cram, crai, split, r, tvcf, ttbi, cbed, tbed) }

    examples_out = StreamMakeExamples(train_input, ref_ch.first(), ref_fai_ch.first(), pb_ref_ch.first(), pb_ref_fai_ch.first(), example_info_ch.first())

    // finished train examples from an earlier launch (their CRAMs were deleted after use)
    if (params.premade_examples) {
        premade_out = Channel.fromPath("${params.premade_examples}/*.tfrecord-*.gz")
            .map { f -> def m = (f.name =~ /^(.+)_(train|tune)\.tfrecord-/); tuple(m[0][1], m[0][2], f) }
            .groupTuple(by: [0,1])
            .combine(example_info_ch)                    // (s, split, [shards], example_info)
        examples_out = examples_out.mix(premade_out)
    }

    grouped = examples_out
        .map { s, split, tf, info -> tuple(params.experiment, split, tf, info) }
        .groupTuple(by: [0,1])
        .map { e, split, tf_lists, info_list -> tuple(e, split, tf_lists.flatten().sort { it.name }, info_list.sort { it.toString() }[0]) }

    counted = CountExamples(grouped)        // (exp, split, tfrecords, pbtxt, example_info)

    train_tune_joined = counted.filter { it[1] == 'train' }.map { e, sp, tf, pb, info -> tuple(e, tf, pb) }
        .join(counted.filter { it[1] == 'tune' }.map { e, sp, tf, pb, info -> tuple(e, tf, pb, info) })

    dv_config_ch        = Channel.fromPath("${projectDir}/training_config/dv_config.py")
    checkpoint_index_ch = Channel.fromPath("${params.ckpt_dir}/deepvariant.wes.ckpt.index")
    checkpoint_data_ch  = Channel.fromPath("${params.ckpt_dir}/deepvariant.wes.ckpt.data-00000-of-00001")
    train_frozen_ch     = Channel.fromPath("${projectDir}/src/train_frozen.py")
    model_ckpt_dir = Train(train_tune_joined, dv_config_ch.first(), checkpoint_index_ch.first(),
                           checkpoint_data_ch.first(), train_frozen_ch.first())

    // ---- checkpoint -> Parabricks engine ----------------------------------------------
    export_script_ch = Channel.fromPath("${projectDir}/src/export_savedmodel.py")
    saved   = ExportSavedModel(model_ckpt_dir.map { d -> tuple('finetuned', d) }.combine(example_info_ch),
                               export_script_ch.first())
    onnx    = ConvertOnnx(saved)
    engines = BuildPbEngine(onnx.combine(example_info_ch))          // (tag, engine)

    // ---- calling: stream each test sample once, call with stock and fine-tuned ---------
    call_input = samples_ch
        .map { s, r -> tuple("${s}_${r}".toString(), s, r) }
        .join(targets_keyed)
        .map { k, s, r, tbed -> tuple(s, r, tbed) }
        .combine(crams, by: 0)
        .map { s, r, tbed, cram, crai -> tuple(s, cram, crai, r, tbed) }
        .combine(engines.map { tag, eng -> eng })

    called = StreamCall(call_input, ref_ch.first(), ref_fai_ch.first(), pb_ref_ch.first(), pb_ref_fai_ch.first())

    persample = called.flatMap { s, r, sv, st, fv, ft, sg, fg ->
        [ tuple(s, r, 'stock', sv, st), tuple(s, r, 'finetuned', fv, ft) ] }

    eval_vcfs = persample
    if (params.joint_genotype) {
        gvcf_grouped = called
            .flatMap { s, r, sv, st, fv, ft, sg, fg -> [ tuple('stock', r, sg), tuple('finetuned', r, fg) ] }
            .groupTuple(by: [0,1])
        joint_out = GLnexus(gvcf_grouped)
        extracted = ExtractSampleVCF(joint_out.combine(samples_ch.map { s, r -> s }.unique())
                                              .map { m, r, bcf, s -> tuple(s, r, m, bcf) })
        eval_vcfs = eval_vcfs.mix(extracted.map { s, r, m, v, t -> tuple(s, r, "${m}-joint".toString(), v, t) })
    }

    // ---- evaluation ---------------------------------------------------------------------
    confident_ch = IntersectConfidentBed(
        targets_ch.join(samples_ch, by: [0,1])
            .map { s, r, tbed -> tuple(s, r, tbed, s ==~ /HG00[1-7]/ ? giabTruth(s)[2] : file(params.kg_exome_bed)) })
    conf_keyed = confident_ch.map { s, r, bed -> tuple("${s}_${r}".toString(), bed) }

    eval_in = eval_vcfs
        .map { s, r, m, v, t -> tuple("${s}_${r}".toString(), s, r, m, v, t) }
        .combine(conf_keyed, by: 0)                                  // (key, s, r, m, vcf, tbi, bed)

    giab_eval = eval_in.filter { k, s, r, m, v, t, bed -> s ==~ /HG00[1-7]/ }
        .map { k, s, r, m, v, t, bed -> def g = giabTruth(s); tuple(s, r, m, v, t, bed, g[0], g[1]) }
    kg_eval = eval_in.filter { k, s, r, m, v, t, bed -> !(s ==~ /HG00[1-7]/) }
        .combine(truth_keyed.map { k, tv, tt, cb -> tuple(k, tv, tt) }, by: 0)
        .map { k, s, r, m, v, t, bed, tv, tt -> tuple(s, r, m, v, t, bed, tv, tt) }

    HapPyEval(giab_eval.mix(kg_eval), ref_ch.first(), ref_fai_ch.first())
    ROCplot(HapPyEval.out, Channel.fromPath("${projectDir}/src/roc_plot.py").first())
}
