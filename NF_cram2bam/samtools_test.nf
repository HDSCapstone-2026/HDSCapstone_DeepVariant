#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// Module INCLUDE statements

/*
 * Pipeline parameters
 */

process StreamCRAM {
    tag { "${samp_id}_${region}" }

    publishDir {"results/${samp_id}"}, mode: 'copy'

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

    publishDir {"results/${samp_id}"}, mode: 'copy'

    input:
    tuple val(samp_id), val(region), path(bam_file)

    output:
    tuple val(samp_id), val(region), path(bam_file), path("${bam_file}.bai")

    script:
    """
    samtools index ${bam_file}
    """
}

workflow {
    ref_ch = Channel.fromPath(params.ref_path)
    ref_fai_ch = Channel.fromPath(params.ref_fai_path)
    samples_ch = Channel
        .fromPath(params.samples)
        .splitCsv(header:true)
        .map {row -> tuple(row.sample, row.region)}
    bam_ch = StreamCRAM(samples_ch, ref_ch.first(), ref_fai_ch.first())
    indexed = IndexBAM(bam_ch)
}