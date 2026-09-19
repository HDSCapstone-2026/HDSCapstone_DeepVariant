#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/* Centralized GATK baseline.  Stub output is deliberately synthetic and is
 * only useful for testing orchestration; it is never a biological call. */

process StreamCRAM {
    tag { "${sample}_${region}" }
    label 'streaming'

    input:
    tuple val(sample), val(region)
    path reference
    path reference_fai

    output:
    tuple val(sample), val(region), path("*.bam")

    script:
    def bam = "${sample}_${region.replace(':', '_')}.bam"
    def url = "${params.cram_base}/${sample}/${sample}.cram"
    """
    samtools view -b -T ${reference} -o ${bam} ${url} ${region}
    test -s ${bam}
    """

    stub:
    def bam = "${sample}_${region.replace(':', '_')}.bam"
    """
    # Synthetic placeholder: stub mode is an orchestration test only.
    printf 'STUB ONLY - not a biological BAM\\n' > ${bam}
    test -s ${bam}
    """
}

process IndexBAM {
    tag { "${sample}_${region}" }
    label 'streaming'

    input:
    tuple val(sample), val(region), path(bam)

    output:
    tuple val(sample), val(region), path("*.bam"), path("*.bam.bai")

    script:
    """
    samtools index ${bam}
    test -s ${bam}.bai
    """

    stub:
    """
    printf 'STUB ONLY - not a biological BAM index\\n' > ${bam}.bai
    """
}

process HaplotypeCaller {
    tag { "${sample}_${region}" }
    label 'haplotypecaller'
    publishDir "${params.outdir}/${sample}/gatk", mode: 'copy', overwrite: false

    input:
    tuple val(sample), val(region), path(bam), path(bai)
    path reference
    path reference_fai
    path reference_dict

    output:
    tuple val(sample), val(region), path("*.g.vcf.gz"), path("*.g.vcf.gz.tbi"), emit: calls

    script:
    def stem = "${sample}_${region.replace(':', '_')}"
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    """
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' HaplotypeCaller \\
        -R ${reference} \\
        -I ${bam} \\
        -L '${region}' \\
        -ERC GVCF \\
        --native-pair-hmm-threads ${task.cpus} \\
        -O ${stem}.g.vcf.gz
    test -s ${stem}.g.vcf.gz
    test -s ${stem}.g.vcf.gz.tbi
    """

    stub:
    def stem = "${sample}_${region.replace(':', '_')}"
    """
    gzip -c <<'EOF' > ${stem}.g.vcf.gz
    ##fileformat=VCFv4.2
    ##source=GATK-centralized-STUB-NOT-BIOLOGICAL
    #CHROM	POS	ID	REF	ALT	QUAL	FILTER	INFO	FORMAT	${sample}
    EOF
    printf 'STUB ONLY - not an index\\n' > ${stem}.g.vcf.gz.tbi
    """
}

process CombineGVCFs {
    tag { region }
    label 'cohort'
    publishDir "${params.outdir}/cohort", mode: 'copy', overwrite: false

    input:
    tuple val(samples), val(region), path(gvcfs), path(indexes)
    path reference
    path reference_fai
    path reference_dict

    output:
    tuple val(region), path('cohort.g.vcf.gz'), path('cohort.g.vcf.gz.tbi'), emit: combined

    script:
    def ordered = (gvcfs instanceof List ? gvcfs : [gvcfs]).sort { a, b -> a.name <=> b.name }
    def variants = ordered.collect { "-V ${it}" }.join(' ')
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    """
    # Indexes are staged as inputs and checked before combination.
    for f in ${indexes.join(' ')}; do test -s "\$f"; done
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' CombineGVCFs \\
        -R ${reference} -L '${region}' ${variants} -O cohort.g.vcf.gz
    test -s cohort.g.vcf.gz
    test -s cohort.g.vcf.gz.tbi
    """

    stub:
    def orderedSamples = samples.sort()
    def columns = orderedSamples.join('\t')
    """
    gzip -c <<'EOF' > cohort.g.vcf.gz
    ##fileformat=VCFv4.2
    ##source=GATK-centralized-STUB-NOT-BIOLOGICAL
    #CHROM	POS	ID	REF	ALT	QUAL	FILTER	INFO	FORMAT	${columns}
    EOF
    printf 'STUB ONLY - not an index\\n' > cohort.g.vcf.gz.tbi
    """
}

process GenotypeGVCFs {
    tag { region }
    label 'cohort'
    publishDir "${params.outdir}/cohort", mode: 'copy', overwrite: false

    input:
    tuple val(region), path(gvcf), path(gvcf_index)
    path reference
    path reference_fai
    path reference_dict
    val expected_samples

    output:
    tuple val(region), path('cohort.raw.vcf.gz'), path('cohort.raw.vcf.gz.tbi'), emit: cohort_vcf

    script:
    def heap = Math.max(1, (task.memory.toGiga() * 0.75) as int)
    """
    gatk --java-options '-Xmx${heap}g -XX:ActiveProcessorCount=${task.cpus}' GenotypeGVCFs \\
        -R ${reference} -L '${region}' -V ${gvcf} -O cohort.raw.vcf.gz
    test -s cohort.raw.vcf.gz
    test -s cohort.raw.vcf.gz.tbi
    EXPECTED_SAMPLES='${expected_samples.join(',')}' python3 - <<'PY'
    import gzip, os
    expected = set(filter(None, os.environ['EXPECTED_SAMPLES'].split(',')))
    with gzip.open('cohort.raw.vcf.gz', 'rt') as stream:
        header = next((line.rstrip().split('\\t') for line in stream if line.startswith('#CHROM')), None)
    if header is None or not expected.issubset(set(header[9:])):
        raise SystemExit('Final VCF is missing one or more expected sample columns')
    PY
    """

    stub:
    def columns = expected_samples.sort().join('\t')
    """
    gzip -c <<'EOF' > cohort.raw.vcf.gz
    ##fileformat=VCFv4.2
    ##source=GATK-centralized-STUB-NOT-BIOLOGICAL
    #CHROM	POS	ID	REF	ALT	QUAL	FILTER	INFO	FORMAT	${columns}
    EOF
    printf 'STUB ONLY - not an index\\n' > cohort.raw.vcf.gz.tbi
    """
}

process RegionBed {
    tag { "${sample}_${region}" }

    input:
    tuple val(sample), val(region)

    output:
    tuple val(sample), val(region), path('*.bed')

    script:
    def stem = "${sample}_${region.replace(':', '_')}"
    def parts = region.split(':')
    def bounds = parts[1].split('-')
    """
    printf '%s\\t%s\\t%s\\n' '${parts[0]}' '${bounds[0]}' '${bounds[1]}' > ${stem}.bed
    """
}

process IntersectConfidentBed {
    tag { "${sample}_${region}" }
    label 'bedtools'

    input:
    tuple val(sample), val(region), path(region_bed)
    path confident_bed

    output:
    tuple val(sample), val(region), path('*_confident.bed')

    script:
    def output = "${sample}_${region.replace(':', '_')}_confident.bed"
    """
    bedtools intersect -a ${confident_bed} -b ${region_bed} > ${output}
    test -s ${output}
    """

    stub:
    def output = "${sample}_${region.replace(':', '_')}_confident.bed"
    """
    cp ${region_bed} ${output}
    test -s ${output}
    """
}

process HapPyEval {
    tag { "${sample}_${region}" }
    label 'happy'
    publishDir "${params.outdir}/${sample}/happy", mode: 'copy', overwrite: false

    input:
    tuple val(sample), val(region), path(vcf), path(vcf_tbi), path(confident_bed)
    path truth_vcf
    path truth_vcf_tbi
    path reference
    path rtg_sdf

    output:
    tuple val(sample), val(region), path('*.summary.csv'), path('*.extended.csv'), path('*.roc.all.csv.gz'), emit: happy

    script:
    def prefix = "${sample}_gatk_happy_eval"
    """
    source "${params.conda_init}"
    conda activate happy_eval
    hap.py ${truth_vcf} ${vcf} \\
        -f ${confident_bed} -r ${reference} \\
        --engine-vcfeval-template ${rtg_sdf} \\
        -o ${prefix} --engine=vcfeval --threads ${task.cpus}
    test -s ${prefix}.summary.csv
    test -s ${prefix}.extended.csv
    test -s ${prefix}.roc.all.csv.gz
    """

    stub:
    def prefix = "${sample}_gatk_happy_eval"
    """
    printf 'STUB ONLY - not a biological evaluation\\n' > ${prefix}.summary.csv
    printf 'STUB ONLY - not a biological evaluation\\n' > ${prefix}.extended.csv
    gzip -c <<'EOF' > ${prefix}.roc.all.csv.gz
    Filter,Type,METRIC.Recall,METRIC.Precision
    PASS,SNP,0.0,1.0
    PASS,SNP,1.0,0.0
    EOF
    """
}

process ROCplot {
    tag { "${sample}_${region}" }
    label 'happy'
    publishDir "${params.outdir}/${sample}/happy", mode: 'copy', overwrite: false

    input:
    tuple val(sample), val(region), path(summary), path(extended), path(roc)
    path plot_script

    output:
    path '*.png'

    script:
    """
    python3 ${plot_script} ${roc} ${sample}_gatk_roc.png
    test -s ${sample}_gatk_roc.png
    """
}

def checkedFile(value, label) {
    if (!value) error "Required parameter: --${label}"
    def f = file(value, checkIfExists: true)
    if (!f.isFile() || f.size() == 0) error "Missing or empty ${label}: ${value}"
    return f
}

def parseManifest(path) {
    def lines = path.readLines()
    if (!lines || lines[0].trim() != 'sample,region') error 'Manifest header must be exactly sample,region'
    def seen = [] as Set
    def rows = lines.drop(1).findAll { it.trim() }.collect { line ->
        def fields = line.split(',', -1)*.trim()
        if (fields.size() != 2 || !(fields[0] ==~ /[A-Za-z0-9][A-Za-z0-9_.-]*/)) error "Invalid sample in manifest: ${line}"
        if (!(fields[1] ==~ /[A-Za-z0-9_.-]+:[0-9]+-[0-9]+/)) error "Invalid region in manifest: ${line}"
        def coordinate = fields[1].split(':')[1].split('-')*.toLong()
        if (coordinate[0] < 1 || coordinate[1] < coordinate[0]) error "Invalid region coordinates: ${line}"
        if (!seen.add(fields[0])) error "Duplicate sample in manifest: ${fields[0]}"
        if (fields[0] == 'cohort') error 'Reserved sample name in manifest: cohort'
        tuple(fields[0], fields[1])
    }
    if (!rows) error 'Manifest contains no samples'
    return rows
}

workflow {
    def ref = checkedFile(params.reference, 'reference')
    def fai = checkedFile(params.reference_fai, 'reference_fai')
    def dict = checkedFile(params.reference_dict, 'reference_dict')
    def truth = checkedFile(params.truth_vcf, 'truth_vcf')
    def truth_tbi = checkedFile(params.truth_vcf_tbi, 'truth_vcf_tbi')
    def confident = checkedFile(params.confident_bed, 'confident_bed')
    def sdf = checkedFile(params.rtg_sdf, 'rtg_sdf')
    def manifest = checkedFile(params.samples, 'samples')
    if (!params.cram_base) error 'Required parameter: --cram_base'
    if (!params.outdir) error 'Required parameter: --outdir'
    def rows = parseManifest(manifest)
    def sampleNames = rows.collect { it[0] }.sort()
    if (!sampleNames.contains('NA12878')) error 'Manifest must contain NA12878 for hap.py evaluation'

    samples = Channel.fromList(rows)
    streamed = StreamCRAM(samples, ref, fai)
    indexed = IndexBAM(streamed)
    // Keep the stable manifest key on the BAM branch so duplicate records
    // cannot be accidentally joined to another sample/region.
    manifest_keys = samples.map { sample, region -> tuple("${sample}_${region}") }
    indexed_keyed = indexed.map { sample, region, bam, bai -> tuple("${sample}_${region}", sample, region, bam, bai) }
    indexed_for_calling = indexed_keyed.join(manifest_keys)
        .map { key, sample, region, bam, bai -> tuple(sample, region, bam, bai) }
    called = HaplotypeCaller(indexed_for_calling, ref, fai, dict)

    combined_input = called.calls.toList().map { calls ->
        def ordered = calls.sort { a, b -> a[0] <=> b[0] }
        tuple(ordered.collect { it[0] }, ordered[0][1], ordered.collect { it[2] }, ordered.collect { it[3] })
    }
    combined = CombineGVCFs(combined_input, ref, fai, dict)
    genotyped = GenotypeGVCFs(combined, ref, fai, dict, sampleNames)

    region_bed = RegionBed(samples)
    restricted = IntersectConfidentBed(region_bed, confident)

    // The cohort VCF is evaluated once, using the NA12878-keyed region BED.
    cohort_for_eval = genotyped.cohort_vcf
        .map { region, vcf, tbi -> tuple("NA12878_${region}", 'NA12878', region, vcf, tbi) }
    bed_for_eval = restricted
        .filter { sample, region, bed -> sample == 'NA12878' }
        .map { sample, region, bed -> tuple("${sample}_${region}", sample, region, bed) }
    evaluation = cohort_for_eval.join(bed_for_eval)
        .map { key, sample, region, vcf, tbi, bed -> tuple(sample, region, vcf, tbi, bed) }
    happy = HapPyEval(evaluation, truth, truth_tbi, ref, sdf)
    ROCplot(happy, file("${projectDir}/src/roc_plot.py", checkIfExists: true))
}
