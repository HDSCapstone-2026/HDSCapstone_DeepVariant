nextflow.enable.dsl=2

/*
 * Bounded, resumable preparation for the small-150 two-client WES pilot.
 * This is a single-host Brev workflow; it does not provide silo isolation.
 */

process BuildCaptureTargets {
    tag 'capture-targets'
    cpus 2
    memory '4 GB'
    container { params.bedtools_image }
    input:
    path capture_bed
    output:
    path 'capture_targets.grch38.bed'
    script:
    """
    awk '\$1 ~ /^chr([1-9]|1[0-9]|2[0-2])\$/' ${capture_bed} | cut -f1-3 \\
      | sort -k1,1 -k2,2n | bedtools merge > capture_targets.grch38.bed
    test -s capture_targets.grch38.bed
    """
}

process FetchTargetCram {
    tag { "fetch-${sample}-${role}" }
    cpus 2
    memory '12 GB'
    container null
    publishDir { "${params.input_root}/${client_id}/crams" }, mode: 'copy', overwrite: false
    input:
    tuple val(sample), val(role), val(superpop), val(client_id), val(source_kind), val(url)
    path target_bed
    path reference
    output:
    tuple val(sample), val(role), val(superpop), val(client_id), val(source_kind),
          path("${sample}.target.cram"), path("${sample}.target.cram.crai")
    script:
    def ext = source_kind == 'giab_bam' ? 'bam' : 'cram'
    def samtoolsImage = params.samtools_image
    def rawCacheDir = params.raw_cache_dir
    """
    set -euo pipefail
    ext='${ext}'
    source_url='${url}'
    raw_cache_dir='${rawCacheDir}'
    raw_file="\$raw_cache_dir/${sample}.\$ext"
    mkdir -p "\$raw_cache_dir"
    if [[ ! -s "\$raw_file" ]]; then
      size=\$(curl -fsSI --retry 5 --retry-all-errors --max-time 60 "\$source_url" \\
        | awk 'tolower(\$1)=="content-length:" {n=\$2+0} END {print n+0}')
      test "\$size" -gt 0 || { echo "No Content-Length for \$source_url" >&2; exit 1; }
      parts=8
      pids=()
      for i in \$(seq 0 \$((parts-1))); do
        start=\$((i*size/parts)); end=\$(((i+1)*size/parts-1))
        expected=\$((end-start+1))
        if [[ -s "part\$i" ]] && [[ \$(stat -c%s "part\$i") -eq \$expected ]]; then
          continue
        fi
        curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 \\
          -r "\$start-\$end" -o "part\$i" "\$source_url" &
        pids+=(\$!)
      done
      for pid in "\${pids[@]}"; do wait "\$pid"; done
      for i in \$(seq 0 \$((parts-1))); do
        start=\$((i*size/parts)); end=\$(((i+1)*size/parts-1))
        test "\$(stat -c%s "part\$i")" -eq \$((end-start+1)) || { echo "short range part \$i" >&2; exit 1; }
      done
      # Repair rare EBI gateway error text returned inside an otherwise full-size range.
      fix_part() {
        local i=\$1 base=\$2 max=\$3 off tries=0 left right
        while off=\$(grep -abo '<Error><Code>' "part\$i" | head -n1 | cut -d: -f1); do
          tries=\$((tries+1)); test "\$tries" -le 50 || return 1
          left=\$((off>4096 ? off-4096 : 0)); right=\$((left+1048575)); test "\$right" -le "\$max" || right=\$max
          curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 \\
            -r "\$((base+left))-\$((base+right))" -o fix.bin "\$source_url"
          test "\$(stat -c%s fix.bin)" -eq \$((right-left+1)) || continue
          grep -aq '<Error><Code>' fix.bin && continue
          dd if=fix.bin of="part\$i" bs=1M conv=notrunc oflag=seek_bytes seek="\$left" status=none
          echo "repaired EBI error text in part \$i" >&2
        done
      }
      for i in \$(seq 0 \$((parts-1))); do
        start=\$((i*size/parts)); end=\$(((i+1)*size/parts-1))
        fix_part "\$i" "\$start" "\$((end-start))"
      done
      cat \$(for i in \$(seq 0 \$((parts-1))); do echo "part\$i"; done) > "\$raw_file"
      test "\$(stat -c%s "\$raw_file")" -eq "\$size"
      rm -f part*
    fi
    test -s "\$raw_file"
    docker run --rm -v /home/ubuntu/workspace:/home/ubuntu/workspace -v "\$PWD:\$PWD" -w "\$PWD" ${samtoolsImage} \\
      samtools index -@ ${task.cpus} "\$raw_file"
    docker run --rm -v /home/ubuntu/workspace:/home/ubuntu/workspace -v "\$PWD:\$PWD" -w "\$PWD" ${samtoolsImage} \\
      samtools view -C -@ ${task.cpus} -T ${reference} -L ${target_bed} \\
        -o ${sample}.target.cram "\$raw_file"
    docker run --rm -v /home/ubuntu/workspace:/home/ubuntu/workspace -v "\$PWD:\$PWD" -w "\$PWD" ${samtoolsImage} \\
      samtools index -@ ${task.cpus} ${sample}.target.cram
    docker run --rm -v /home/ubuntu/workspace:/home/ubuntu/workspace -v "\$PWD:\$PWD" -w "\$PWD" ${samtoolsImage} \\
      samtools quickcheck ${sample}.target.cram
    test -s ${sample}.target.cram.crai
    rm -f "\$raw_file" "\$raw_file.crai" "\$raw_file.bai" fix.bin
    """
}

process ExtractSmallTruth {
    tag { "truth-${sample}" }
    cpus 2
    memory '8 GB'
    container { params.bcftools_image }
    publishDir { "${params.input_root}/${client_id}/truth" }, mode: 'copy', overwrite: false
    input:
    tuple val(sample), val(role), val(superpop), val(client_id), path(label_vcfs), path(exome_bed)
    output:
    tuple val(sample), val(role), val(superpop), val(client_id),
          path("${sample}.truth.vcf.gz"), path("${sample}.truth.vcf.gz.tbi"), path("${sample}.confident.bed")
    script:
    """
    set -euo pipefail
    test \$(find . -maxdepth 1 -name 'ALL.chr*.vcf.gz' | wc -l) -eq 22
    for c in \$(seq 1 22); do
      chrom="chr\$c"
      vcf="ALL.\$chrom.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz"
      awk -v c="\$chrom" '\$1 == c' ${exome_bed} > "\$chrom.bed"
      if bcftools view -h "\$vcf" | grep -q '^##contig=<ID=chr'; then
        cp "\$chrom.bed" query.bed; printf '%s %s\\n' "\$chrom" "\$chrom" > chrmap.txt
      else
        sed 's/^chr//' "\$chrom.bed" > query.bed
        printf '%s %s\\n' "\${chrom#chr}" "\$chrom" > chrmap.txt
      fi
      bcftools view -s ${sample} -R query.bed -f PASS,. -v snps,indels "\$vcf" -Ou \\
        | bcftools view -i 'GT="alt"' -Ou \\
        | bcftools annotate --rename-chrs chrmap.txt -Ou \\
        | bcftools norm -d all -Ob -o "part_\$chrom.bcf"
    done
    bcftools concat \$(for c in \$(seq 1 22); do echo "part_chr\$c.bcf"; done) -Ou \\
      | bcftools sort -T ./sort_tmp -Oz -o ${sample}.truth.vcf.gz
    bcftools index -t ${sample}.truth.vcf.gz
    awk '\$1 ~ /^chr([1-9]|1[0-9]|2[0-2])\$/' ${exome_bed} > ${sample}.confident.bed
    test -s ${sample}.truth.vcf.gz && test -s ${sample}.truth.vcf.gz.tbi
    test \$(bcftools view -H ${sample}.truth.vcf.gz | wc -l) -gt 0
    """
}

process ConvertTargetToBam {
    tag { "bam-${sample}-${role}" }
    cpus 2
    memory '8 GB'
    container { params.samtools_image }
    input:
    tuple val(sample), val(role), val(superpop), val(client_id), path(cram), path(crai)
    path reference
    output:
    tuple val(sample), val(role), val(superpop), val(client_id), path("${sample}.reads.bam"), path("${sample}.reads.bam.bai")
    script:
    """
    samtools view -b -@ ${task.cpus} -T ${reference} -o ${sample}.reads.bam ${cram}
    samtools index -@ ${task.cpus} ${sample}.reads.bam
    test -s ${sample}.reads.bam && test -s ${sample}.reads.bam.bai
    """
}

process MakeSmallExamples {
    tag { "examples-${sample}-${role}" }
    cpus 6
    memory '32 GB'
    container { params.make_examples_image }
    containerOptions '--gpus all --volume /gpu_locks:/gpu_locks'
    publishDir { "${params.example_root}/${client_id}/${role}/${sample}" }, mode: 'copy', overwrite: false,
      pattern: '*.tfrecord-*.gz'
    input:
    tuple val(sample), val(role), val(superpop), val(client_id), path(bam), path(bai),
          path(truth_vcf), path(truth_tbi), path(confident_bed)
    path target_bed
    path reference
    path example_info
    path parabricks_reference
    output:
    tuple val(sample), val(role), val(superpop), val(client_id), path("${sample}_${role}.tfrecord-*.gz")
    script:
    """
    set -euo pipefail
    cp -L ${bam} reads.bam
    cp -L ${bai} reads.bam.bai
    selected=''
    for gpu in 0 1 2 3; do
      exec 9>/gpu_locks/gpu-\$gpu.lock
      if flock -n 9; then selected="\$gpu"; break; fi
    done
    test -n "\$selected" || { echo 'no free GPU lock' >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="\$selected"
    echo "sample=${sample} role=${role} gpu=\$selected" >&2
    pbrun make_examples \\
      --ref ${parabricks_reference} --reads reads.bam \\
      --interval-file ${target_bed} --use-wes-model \\
      --truth-variants ${truth_vcf} --confident-regions ${confident_bed} \\
      --examples ${sample}_${role}.tfrecord.gz \\
      --num-gpus 1 --num-streams-per-gpu 2 --num-cpu-threads-per-stream 3 \\
      --disable-use-window-selector-model --channel-insert-size
    ls -lh ${sample}_${role}.tfrecord-*.gz
    for shard in ${sample}_${role}.tfrecord-*.gz; do gzip -t "\$shard"; done
    """
}

process CountSmallExamples {
    tag { "count-${sample}-${role}" }
    cpus 1
    memory '2 GB'
    container null
    publishDir { "${params.input_root}/preparation_audit" }, mode: 'copy', overwrite: true
    input:
    tuple val(sample), val(role), val(superpop), val(client_id), path(shards)
    output:
    path "${sample}.${role}.count.tsv"
    script:
    """
    python3 - <<'PY'
import gzip, glob, struct
n=0
files=sorted(glob.glob('*.tfrecord-*.gz'))
if not files: raise SystemExit('no TFRecord shards')
for name in files:
    with gzip.open(name,'rb') as f:
        while True:
            b=f.read(8)
            if not b: break
            if len(b)!=8: raise SystemExit(f'truncated TFRecord length: {name}')
            size=struct.unpack('<Q',b)[0]
            if len(f.read(4))!=4: raise SystemExit(f'truncated length CRC: {name}')
            if len(f.read(size))!=size: raise SystemExit(f'truncated record: {name}')
            if len(f.read(4))!=4: raise SystemExit(f'truncated record CRC: {name}')
            n+=1
if n<1: raise SystemExit('empty example set')
open('${sample}.${role}.count.tsv','w').write('sample\trole\tclient_id\tshards\texamples\n' + f'${sample}\t${role}\t${client_id}\t{len(files)}\t{n}\n')
print('${sample}', '${role}', len(files), n)
PY
    """
}

workflow {
    plan = Channel.fromPath(params.plan, checkIfExists: true)
        .splitCsv(header: true, sep: '\t')
        .map { r -> tuple(r.sample, r.role, r.superpop, r.client_id, r.source_kind, r.url) }
    target = BuildCaptureTargets(Channel.fromPath(params.capture_bed, checkIfExists: true))
    ref = Channel.fromPath(params.reference, checkIfExists: true).first()
    crams = FetchTargetCram(plan, target.first(), ref)
    cramOnly = params.cram_only?.toString()?.toBoolean() ?: false
    if (cramOnly) {
        crams.view { sample, role, pop, client, kind, cram, crai -> "staged ${sample} (${role}, ${client})" }
    } else {
        exome = Channel.fromPath(params.exome_bed, checkIfExists: true).first()
        pbref = Channel.fromPath(params.parabricks_reference, checkIfExists: true).first()
        info = Channel.fromPath(params.example_info, checkIfExists: true).first()
        label_files = Channel.fromPath("${params.label_dir}/ALL.chr*.vcf.gz*", checkIfExists: true).collect()
        kg_sample_plan = plan.filter { sample, role, pop, client, kind, url -> kind == '1kg_cram' }
            .map { sample, role, pop, client, kind, url -> tuple(sample, role, pop, client) }
        truth = ExtractSmallTruth(kg_sample_plan.combine(label_files).combine(exome))

        train_crams = crams.filter { sample, role, pop, client, kind, cram, crai -> role in ['train', 'tune'] }
            .map { sample, role, pop, client, kind, cram, crai -> tuple(sample, role, pop, client, cram, crai) }
        bams = ConvertTargetToBam(train_crams, ref)
        training_truth = truth.filter { sample, role, pop, client, vcf, tbi, confident -> role in ['train', 'tune'] }
            .map { sample, role, pop, client, vcf, tbi, confident -> tuple(sample, role, pop, client, vcf, tbi, confident) }
        examples_input = bams.map { s, r, p, c, bam, bai -> tuple(s, r, p, c, bam, bai) }
            .join(training_truth, by: [0, 1, 2, 3])
            .map { s, r, p, c, bam, bai, vcf, tbi, confident -> tuple(s, r, p, c, bam, bai, vcf, tbi, confident) }
        examples = MakeSmallExamples(examples_input, target.first(), ref, info, pbref)
        CountSmallExamples(examples)
    }
}
