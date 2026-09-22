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
    def cram_url = "${params.cram_base}/${samp_id}/${samp_id}.cram"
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

process MakeExamplesTrain {
    tag { "${samp_id}_${split}" }

    publishDir {"training/${split}/examples"}, mode: 'copy'

    input:
    tuple val(samp_id), val(split), val(region), path(bam_file), path(bai_file)
    path ref
    path ref_fai
    path truth_vcf
    path truth_vcf_tbi
    path confident_bed
    path example_info_template

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}.tfrecord.gz"), path("example_info.json")

    script:
    def region_tag=region.replace(':', '_')
    """
    /opt/deepvariant/bin/make_examples \\
        --mode=training \\
        --ref ${ref} \\
        --reads ${bam_file} \\
        --examples "${samp_id}_${split}.tfrecord.gz" \\
        --truth_variants ${truth_vcf} \\
        --confident_regions ${confident_bed} \\
        --regions ${region} \\
        --channel_list="BASE_CHANNELS,insert_size" \\
        --task 0
    
    cp ${example_info_template} example_info.json
    """
}

process ShuffleExamples {
    tag { "${samp_id}_${split}" }

    publishDir {"training/${split}_shuffled"}, mode: 'copy'

    input:
    tuple val(samp_id), val(split), path(tfrecord), path(example_info)

    output:
    tuple val(samp_id), val(split), path("${samp_id}_${split}.shuffled*.tfrecord.gz"), path("${samp_id}_${split}_dataset_config.pbtxt"), path("example_info.json")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate dv_shuffle

    python3 ${projectDir}/src/shuffle_tfrecords_beam.py \\
        --input_pattern_list="${tfrecord}" \\
        --output_pattern_prefix="\$(pwd)/${samp_id}_${split}.shuffled" \\
        --output_dataset_config_pbtxt="\$(pwd)/${samp_id}_${split}_dataset_config.pbtxt" \\
        --output_dataset_name="${samp_id}_${split}" \\
        --runner=DirectRunner
    """
}

process Train {
    tag { "${samp_id}" }

    publishDir { "training/experiment_${samp_id}" }, mode: 'copy'

    input:
    tuple val(samp_id), path(train_tfrecords), path(train_pbtxt_ref), path(tune_tfrecords), path(tune_pbtxt_ref), path(example_info)
    path dv_config
    path checkpoint_index
    path checkpoint_data

    output:
    path("checkpoints")

    script:
    def checkpoint_prefix = checkpoint_index.name.replace('.index', '')
    """
    TRAIN_N=\$(grep num_examples ${train_pbtxt_ref} | awk '{print \$2}')
    TUNE_N=\$(grep num_examples ${tune_pbtxt_ref} | awk '{print \$2}')

    cat > train_local.pbtxt << EOF
    name: "${samp_id}_train"
    tfrecord_path: "\$(pwd)/${samp_id}_train.shuffled-?????-of-?????.tfrecord.gz"
    num_examples: \${TRAIN_N}
    EOF

    cat > tune_local.pbtxt << EOF
    name: "${samp_id}_tune"
    tfrecord_path: "\$(pwd)/${samp_id}_tune.shuffled-?????-of-?????.tfrecord.gz"
    num_examples: \${TUNE_N}
    EOF

    /opt/deepvariant/bin/train \\
        --config=\$(pwd)/training_config/${dv_config}:wgs+test \\
        --config.init_checkpoint=\$(pwd)/${checkpoint_prefix} \\
        --config.train_dataset_pbtxt=train_local.pbtxt \\
        --config.tune_dataset_pbtxt=tune_local.pbtxt \\
        --experiment_dir=\$(pwd)
    """

}

process DeepVariant {
    tag { "${samp_id}_${region}" }

    publishDir {"results/${samp_id}/deepvariant"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(bam_file), path(bai_file)
    path ref
    path ref_fai

    output:
    tuple val(samp_id), val(region), 
          path("${samp_id}_${region.replace(':','_')}.vcf.gz"), 
          path("${samp_id}_${region.replace(':','_')}.vcf.gz.tbi"), 
          path("${samp_id}_${region.replace(':','_')}.g.vcf.gz")

    script:
    def region_tag=region.replace(':', '_')
    """
    /opt/deepvariant/bin/run_deepvariant \\
        --model_type=WGS \\
        --ref=${ref} \\
        --reads=${bam_file} \\
        --regions=${region} \\
        --output_vcf=${samp_id}_${region_tag}.vcf.gz \\
        --output_gvcf=${samp_id}_${region_tag}.g.vcf.gz \\
        --intermediate_results_dir=intermediate \\
        --num_shards=${task.cpus}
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
    tuple val(samp_id), val(region), path(region_bed)
    path confident_bed

    output:
    tuple val(samp_id), val(region), path("${samp_id}_confident.bed")

    script:
    """
    bedtools intersect -a ${confident_bed} -b ${region_bed} > ${samp_id}_confident.bed
    """

}

process HapPyEval {
    tag { "${samp_id}_${region}" }

    publishDir {"results/${samp_id}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(vcf), path(vcf_tbi), path(gvcf), path(confident_bed)
    path truth_vcf
    path truth_vcf_tbi
    path ref
    path ref_fai

    output:
    tuple val(samp_id), val(region), path("${samp_id}_happy_eval.*")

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
        -o ${samp_id}_happy_eval \\
        --engine=vcfeval \\
        --threads=8
    """
}

process ROCplot {
    tag { "${samp_id}_${region}" }

    publishDir {"results/${samp_id}/happy"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(happy_outputs)
    path roc_plot_script

    output:
    path("${samp_id}_roc.png")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate happy_eval

    python ${roc_plot_script} ${samp_id}_happy_eval.roc.all.csv.gz ${samp_id}_roc.png
    """
}

workflow {
    ref_ch = Channel.fromPath(params.ref_path)
    ref_fai_ch = Channel.fromPath(params.ref_fai_path)
    truth_ch = Channel.fromPath(params.truth_vcf)
    truth_tbi_ch = Channel.fromPath(params.truth_vcf_tbi)
    bed_ch = Channel.fromPath(params.confident_bed)
    example_info_ch = Channel.fromPath("${projectDir}/src/example_info_template.json")

    training_samples_ch = Channel
        .fromPath(params.training_samples)
        .splitCsv(header:true)
        .map {row -> tuple(row.sample, row.split, row.region)}
    
    samples_ch = Channel
        .fromPath(params.samples)
        .splitCsv(header:true)
        .map {row -> tuple(row.sample, row.region)}

    all_regions_ch = samples_ch
        .mix(training_samples_ch.map {s, split, region -> tuple(s, region)})
        .unique()
    
    bam_ch = StreamCRAM(all_regions_ch, ref_ch.first(), ref_fai_ch.first())
    indexed = IndexBAM(bam_ch)

    // --Training Branch: Join indexed BAMs back w split labels ---------------------------------------
    train_with_split = training_samples_ch
        .map {s, split, region -> tuple("${s}_${region}", split)}
        .join(indexed.map {s, region, bam, bai -> tuple("${s}_${region}", s, region, bam, bai)})
        .map {key, split, s, region, bam, bai -> tuple(s, split, region, bam, bai)}
    
    examples_out = MakeExamplesTrain(
        train_with_split, 
        ref_ch.first(), ref_fai_ch.first(), 
        truth_ch.first(), truth_tbi_ch.first(), 
        bed_ch.first(),
        example_info_ch.first()
    )

    dv_config_ch = Channel.fromPath("${projectDir}/dv_config.py")
    checkpoint_index_ch = Channel.fromPath("${projectDir}/checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.index")
    checkpoint_data_ch  = Channel.fromPath("${projectDir}/checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.data-00000-of-00001")

    shuffled_out = ShuffleExamples(examples_out)

    // --Split shuffled_out by split label for feeding into train -------
    train_shuffled = shuffled_out.filter {it[1] == 'train'}
        .map { s, split, tf, pbtxt, info -> tuple(s, tf, pbtxt) }
    tune_shuffled = shuffled_out.filter {it[1] == 'tune'}
        .map { s, split, tf, pbtxt, info -> tuple(s, tf, pbtxt, tf.getClass()) }

    train_tune_joined = train_shuffled
        .join(shuffled_out.filter { it[1] == 'tune' }.map { s, split, tf, pbtxt, info -> tuple(s, tf, pbtxt, info) })
        .map { s, train_tf, train_pbtxt, tune_tf, tune_pbtxt, example_info -> tuple(s, train_tf, train_pbtxt, tune_tf, tune_pbtxt, example_info) }
    
    Train(train_tune_joined, dv_config_ch.first(), checkpoint_index_ch.first(), checkpoint_data_ch.first())
    
    // --Main Inference Branch: Join indexed BAMs back for DeepVariant ----------------------------------
    main_w_ids = samples_ch.map {s, region -> tuple("${s}_${region}")}
    
    dv_input = indexed
        .map {s, region, bam, bai -> tuple("${s}_${region}", s, region, bam, bai)}
        .join(main_w_ids.map {key -> tuple(key)})
        .map {key, s, region, bam, bai -> tuple(s, region, bam, bai)}

    dv_out = DeepVariant(dv_input, ref_ch.first(), ref_fai_ch.first())

    region_bed_ch = RegionBed(samples_ch)
    confident_ch = IntersectConfidentBed(region_bed_ch, bed_ch.first())
    
    //Only evaluate GIAB samples w hap.py
    giab_only = dv_out
    .filter { it[0] == 'NA12878' }
    .map { tuple("${it[0]}_${it[1]}", it[0], it[1], it[2], it[3], it[4]) }

    confident_keyed = confident_ch
        .map { tuple("${it[0]}_${it[1]}", it[2]) }

    joined = giab_only.join(confident_keyed)
        .map { tuple(it[1], it[2], it[3], it[4], it[5], it[6]) }
    
    HapPyEval(joined, truth_ch.first(), truth_tbi_ch.first(), ref_ch.first(), ref_fai_ch.first())
    
    roc_plot_ch = Channel.fromPath("${projectDir}/roc_plot.py")
    ROCplot(HapPyEval.out, roc_plot_ch)
}