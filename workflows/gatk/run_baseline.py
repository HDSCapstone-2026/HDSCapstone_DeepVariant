#!/usr/bin/env python3
"""Small-cohort, interval-restricted GATK germline smoke test (Python stdlib only)."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Missing or empty input: {path}')
    return path


def inputs(args):
    ref = require_file(Path(args.reference).resolve())
    require_file(Path(str(ref) + '.fai'))
    require_file(ref.with_suffix('.dict'))
    match = re.fullmatch(r'([^:\s]+):(\d+)-(\d+)', args.interval)
    if not match:
        raise ValueError('Use one 1-based inclusive interval, e.g. chr20:10000000-10100000')
    contig, start, end = match.group(1), int(match.group(2)), int(match.group(3))
    lengths = dict(line.split('\t')[:2] for line in Path(str(ref) + '.fai').read_text().splitlines())
    if contig not in lengths or not 1 <= start <= end <= int(lengths[contig]):
        raise ValueError('Interval is outside the reference index')
    manifest = require_file(Path(args.samples).resolve())
    samples = []
    with manifest.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames != ['sample', 'bam']:
            raise ValueError('Manifest header must be sample<TAB>bam')
        for row in reader:
            sample, bam = row.get('sample'), row.get('bam')
            if None in row or not sample or not bam or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', sample):
                raise ValueError(f'Invalid manifest row: {row}')
            if sample == 'cohort':
                raise ValueError('Sample ID cohort is reserved for combined output')
            if sample in [s for s, _ in samples]:
                raise ValueError(f'Duplicate sample: {sample}')
            path = Path(bam)
            path = require_file((manifest.parent / path).resolve())
            if path.suffix != '.bam':
                raise ValueError('Only analysis-ready BAM input is supported')
            indexes = [Path(str(path) + '.bai'), path.with_suffix('.bai')]
            if not any(p.is_file() and p.stat().st_size for p in indexes):
                raise ValueError(f'Missing BAI index: {path}')
            samples.append((sample, path))
    if not samples:
        raise ValueError('Manifest contains no samples')
    return ref, samples


def commands(args, ref, samples, out):
    base = ['gatk', '--java-options', f'-Xmx{args.java_memory_gb}g -XX:ActiveProcessorCount={args.threads}']
    common = ['-R', str(ref), '-L', args.interval]
    variants = []
    steps = []
    for sample, bam in samples:
        target = out / f'{sample}.g.vcf.gz'
        steps.append((f'call.{sample}', base + ['HaplotypeCaller'] + common + [
            '-I', str(bam), '-O', str(target), '-ERC', 'GVCF',
            '--native-pair-hmm-threads', str(args.threads), '--sample-ploidy', '2']))
        variants.extend(['-V', str(target)])
    merged = out / 'cohort.g.vcf.gz'
    steps.append(('combine', base + ['CombineGVCFs'] + common + variants + ['-O', str(merged)]))
    steps.append(('genotype', base + ['GenotypeGVCFs'] + common + [
        '-V', str(merged), '-O', str(out / 'cohort.raw.vcf.gz')]))
    return steps


def check_bam(sample, bam):
    subprocess.run(['samtools', 'quickcheck', '-v', str(bam)], check=True)
    header = subprocess.check_output(['samtools', 'view', '-H', str(bam)], text=True)
    rows = [line.split('\t') for line in header.splitlines()]
    if not any(row[0] == '@HD' and 'SO:coordinate' in row for row in rows):
        raise ValueError(f'BAM must be coordinate sorted: {bam}')
    groups = [dict(field.split(':', 1) for field in row[1:]) for row in rows if row[0] == '@RG']
    if not groups or any(group.get('SM') != sample for group in groups):
        raise ValueError(f'Every BAM read group must have SM={sample}: {bam}')
    # Inspect alignment statistics; GATK will additionally validate indexed traversal.
    subprocess.run(['samtools', 'idxstats', str(bam)], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('reference', 'samples', 'interval', 'output'):
        parser.add_argument('--' + option, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--java-memory-gb', type=int, default=12)
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and print commands; no tools or output directory needed')
    args = parser.parse_args()
    if args.threads < 1 or args.java_memory_gb < 1:
        raise ValueError('Threads and Java memory must be positive')
    ref, samples = inputs(args)
    out = Path(args.output).resolve()
    steps = commands(args, ref, samples, out)
    if args.dry_run:
        for _, cmd in steps:
            print(shlex.join(cmd))
        return
    for tool in ('gatk', 'samtools'):
        if not shutil.which(tool):
            raise ValueError(f'{tool} is not on PATH; load your cluster software environment')
    for sample, bam in samples:
        check_bam(sample, bam)
    # Exclusive creation prevents overwriting old/partial/concurrent runs.
    out.mkdir(parents=True, exist_ok=False)
    (out / 'logs').mkdir()
    metadata = {'status': 'running', 'arguments': vars(args),
                'samples': {s: str(b) for s, b in samples}, 'reference': str(ref),
                'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'steps': []}
    report = out / 'run.json'
    report.write_text(json.dumps(metadata, indent=2) + '\n')
    try:
        with (out / 'logs' / 'versions.log').open('w') as log:
            for tool in ('gatk', 'samtools'):
                subprocess.run([tool, '--version'], stdout=log, stderr=subprocess.STDOUT, check=True)
        for name, cmd in steps:
            print(shlex.join(cmd), flush=True)
            start = time.monotonic()
            with (out / 'logs' / f'{name}.log').open('w') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            target = Path(cmd[cmd.index('-O') + 1])
            require_file(target)
            require_file(Path(str(target) + '.tbi'))
            metadata['steps'].append({'name': name, 'command': cmd, 'seconds': time.monotonic() - start})
            report.write_text(json.dumps(metadata, indent=2) + '\n')
        count = 0
        found_header = False
        with gzip.open(out / 'cohort.raw.vcf.gz', 'rt') as vcf:
            for line in vcf:
                if line.startswith('#CHROM\t'):
                    found_header = True
                    if set(line.rstrip().split('\t')[9:]) != {s for s, _ in samples}:
                        raise ValueError('Final VCF sample names do not match manifest')
                elif not line.startswith('#'):
                    count += 1
        if not found_header:
            raise ValueError('Final VCF has no column header')
        metadata.update(status='complete', variant_records=count)
    except Exception as exc:
        metadata.update(status='failed', error=str(exc))
        raise
    finally:
        report.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Complete: {out}/cohort.raw.vcf.gz ({count} variant records)')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'ERROR: {error}')
