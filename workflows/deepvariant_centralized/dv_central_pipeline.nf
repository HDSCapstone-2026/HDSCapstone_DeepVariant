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
    path("${samp_id}_happy_eval.*")

    script:
    """
    source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
    conda activate happy_eval

    hap.py \\
        ${truth_vcf} \\
        ${vcf} \\
        -f ${confident_bed} \\
        -r ${ref} \\
        --engine-vcfeval-template ${env('HOME')}/refs/GRCh38_full.sdf \\
        -o ${samp_id}_happy_eval \\
        --engine=vcfeval \\
        --threads=8
    """
}

workflow {
    ref_ch = Channel.fromPath(params.ref_path)
    ref_fai_ch = Channel.fromPath(params.ref_fai_path)
    truth_ch = Channel.fromPath(params.truth_vcf)
    truth_tbi_ch = Channel.fromPath(params.truth_vcf_tbi)
    bed_ch = Channel.fromPath(params.confident_bed)
    
    samples_ch = Channel
        .fromPath(params.samples)
        .splitCsv(header:true)
        .map {row -> tuple(row.sample, row.region)}
    
    bam_ch = StreamCRAM(samples_ch, ref_ch.first(), ref_fai_ch.first())
    indexed = IndexBAM(bam_ch)
    dv_out = DeepVariant(indexed, ref_ch.first(), ref_fai_ch.first())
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
}