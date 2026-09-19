#!/usr/bin/env nextflow
nextflow.enable.dsl=2

process HaplotypeCaller {
    tag "$sample"
    label 'calling'
    publishDir "${params.outdir}/gvcfs", mode: 'copy', overwrite: false
    input:
    tuple val(sample), path(bam, stageAs: 'input.bam'), path(bai, stageAs: 'input.bam.bai')
    tuple path(ref, stageAs: 'reference.fa'), path(fai, stageAs: 'reference.fa.fai'), path(dict, stageAs: 'reference.dict')
    val interval
    path validator
    output:
    tuple val(sample), path("${sample}.g.vcf.gz"), path("${sample}.g.vcf.gz.tbi"), emit: calls
    path "${sample}.versions.txt", emit: versions
    script:
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    """
    python3 ${validator} bam input.bam '${sample}'
    gatk --version > ${sample}.versions.txt 2>&1
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' HaplotypeCaller \
        -R reference.fa -I input.bam -L '${interval}' \
        -ERC GVCF --sample-ploidy 2 --native-pair-hmm-threads ${task.cpus} \
        -O ${sample}.g.vcf.gz
    test -s ${sample}.g.vcf.gz
    test -s ${sample}.g.vcf.gz.tbi
    """
    stub:
    """
    printf 'STUB ONLY\n' > ${sample}.g.vcf.gz
    printf 'STUB ONLY\n' > ${sample}.g.vcf.gz.tbi
    printf 'STUB ONLY\n' > ${sample}.versions.txt
    """
}

process CombineGVCFs {
    label 'cohort'
    publishDir "${params.outdir}/cohort", mode: 'copy', overwrite: false
    input:
    tuple val(samples), path(gvcfs), path(indexes)
    tuple path(ref, stageAs: 'reference.fa'), path(fai, stageAs: 'reference.fa.fai'), path(dict, stageAs: 'reference.dict')
    val interval
    output:
    tuple path('cohort.g.vcf.gz'), path('cohort.g.vcf.gz.tbi')
    script:
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    def files = gvcfs instanceof List ? gvcfs : [gvcfs]
    def variants = files.collect { "-V '${it}'" }.join(' ')
    """
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' CombineGVCFs \
        -R reference.fa -L '${interval}' ${variants} -O cohort.g.vcf.gz
    test -s cohort.g.vcf.gz
    test -s cohort.g.vcf.gz.tbi
    """
    stub:
    """
    printf 'STUB ONLY\n' > cohort.g.vcf.gz
    printf 'STUB ONLY\n' > cohort.g.vcf.gz.tbi
    """
}

process GenotypeGVCFs {
    label 'cohort'
    publishDir "${params.outdir}/cohort", mode: 'copy', overwrite: false
    input:
    tuple path(gvcf), path(index)
    tuple path(ref, stageAs: 'reference.fa'), path(fai, stageAs: 'reference.fa.fai'), path(dict, stageAs: 'reference.dict')
    val interval
    val samples
    path validator
    output:
    path 'cohort.raw.vcf.gz'
    path 'cohort.raw.vcf.gz.tbi'
    path 'summary.json'
    script:
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    def sampleArgs = samples.collect { "'${it}'" }.join(' ')
    """
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' GenotypeGVCFs \
        -R reference.fa -L '${interval}' -V ${gvcf} -O cohort.raw.vcf.gz
    test -s cohort.raw.vcf.gz
    test -s cohort.raw.vcf.gz.tbi
    python3 ${validator} vcf cohort.raw.vcf.gz ${sampleArgs} > summary.json
    """
    stub:
    """
    printf 'STUB ONLY\n' > cohort.raw.vcf.gz
    printf 'STUB ONLY\n' > cohort.raw.vcf.gz.tbi
    printf '{"status":"stub"}\n' > summary.json
    """
}

// Read and validate all manifest rows before launching any compute tasks.
def checkedFile(value) {
    def result = file(value, checkIfExists: true)
    if (!result.isFile() || result.size() == 0) error "Missing or empty file: ${value}"
    return result
}

workflow {
    ['samples', 'reference', 'interval', 'outdir'].each { name ->
        if (!params[name]) error "Required parameter: --${name}"
    }
    if (!(params.interval ==~ /[A-Za-z0-9_.-]+:[0-9]+-[0-9]+/)) {
        error 'Use one 1-based inclusive interval: contig:start-end'
    }
    if (workflow.profile.tokenize(',').contains('slurm') && !params.gatk_container) {
        error 'The slurm profile requires --gatk_container /absolute/path/versioned.sif'
    }
    def ref = checkedFile(params.reference)
    def fai = checkedFile("${ref}.fai")
    def dict = checkedFile(params.reference_dict ?: ref.toString().replaceFirst(/\.[^.\/]+$/, '') + '.dict')
    // Contigs may contain hyphens; split at colon, then split only the coordinate range.
    def contig = params.interval.split(':')[0]
    def bounds = params.interval.split(':')[1].split('-').collect { it.toLong() }
    def referenceRow = fai.readLines().find { it.split('\t')[0] == contig }
    if (!referenceRow || bounds[0] < 1 || bounds[1] < bounds[0] || bounds[1] > referenceRow.split('\t')[1].toLong()) {
        error 'Interval is outside the reference index'
    }
    def manifest = checkedFile(params.samples)
    def lines = manifest.readLines()
    if (lines[0] != 'sample\tbam') error 'Manifest header must be sample<TAB>bam'
    def seen = [] as Set
    def rows = lines.drop(1).findAll { it.trim() }.collect { line ->
        def fields = line.split('\t', -1)
        if (fields.size() != 2 || !(fields[0] ==~ /[A-Za-z0-9][A-Za-z0-9_.-]*/) || !fields[1]) {
            error "Invalid manifest row: ${line}"
        }
        def sample = fields[0]
        if (sample == 'cohort' || !seen.add(sample)) error "Reserved or duplicate sample: ${sample}"
        def bam = checkedFile(manifest.parent.resolve(fields[1]))
        if (!bam.toString().endsWith('.bam')) error "Expected BAM: ${bam}"
        def baiPath = file("${bam}.bai")
        def bai = checkedFile(baiPath.exists() ? baiPath : bam.toString().replaceFirst(/\.bam$/, '.bai'))
        tuple(sample, bam, bai)
    }
    if (!rows) error 'Manifest contains no samples'
    def reference = Channel.value(tuple(ref, fai, dict))
    def validator = Channel.value(file("${projectDir}/bin/validate_data.py", checkIfExists: true))
    HaplotypeCaller(Channel.fromList(rows), reference, params.interval, validator)
    // toList preserves tuples and creates a barrier: cohort work starts after ALL samples finish.
    def cohort = HaplotypeCaller.out.calls.toList().map { calls ->
        def ordered = calls.sort { a, b -> a[0] <=> b[0] }
        tuple(ordered.collect { it[0] }, ordered.collect { it[1] }, ordered.collect { it[2] })
    }
    CombineGVCFs(cohort, reference, params.interval)
    GenotypeGVCFs(CombineGVCFs.out, reference, params.interval, rows.collect { it[0] }.sort(), validator)
}
