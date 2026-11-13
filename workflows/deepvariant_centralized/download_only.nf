#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// Module INCLUDE statements
include { RegionBed; FetchCram } from './dv_wes_pipeline.nf'

/*
 * Pipeline parameters
 */

workflow {
    s = Channel.fromPath(params.download_samples).splitCsv(header: true).map { r -> tuple(r.sample, r.region) }
    t = RegionBed(s, Channel.fromPath(params.capture_bed).first())
    FetchCram(t.map { id, r, bed -> tuple(id, bed) }, Channel.fromPath(params.ref_path).first(), Channel.fromPath(params.ref_fai_path).first())
}
