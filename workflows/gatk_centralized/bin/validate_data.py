#!/usr/bin/env python3
"""Streaming BAM-header and final VCF checks; Python standard library only."""
import gzip
import json
import struct
import sys


def validate_bam(path, sample):
    with gzip.open(path, 'rb') as handle:
        if handle.read(4) != b'BAM\x01':
            raise ValueError('Input is not a BAM')
        length_bytes = handle.read(4)
        if len(length_bytes) != 4:
            raise ValueError('Truncated BAM header')
        length = struct.unpack('<i', length_bytes)[0]
        if not 0 < length <= 64 * 1024 * 1024:
            raise ValueError('Invalid or unsupported BAM header length')
        header = handle.read(length)
        if len(header) != length:
            raise ValueError('Truncated BAM header')
    rows = [line.split('\t') for line in header.decode().splitlines()]
    if not any(row[0] == '@HD' and 'SO:coordinate' in row for row in rows):
        raise ValueError('BAM must declare coordinate sorting')
    groups = [dict(field.split(':', 1) for field in row[1:]) for row in rows if row[0] == '@RG']
    if not groups or any(group.get('SM') != sample for group in groups):
        raise ValueError(f'Every BAM read group must have SM={sample}')


def validate_vcf(path, samples):
    found = False
    count = 0
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            if line.startswith('#CHROM\t'):
                actual = line.rstrip('\r\n').split('\t')[9:]
                if sorted(actual) != sorted(samples):
                    raise ValueError('Final VCF sample names do not match manifest')
                found = True
            elif not line.startswith('#'):
                if not found or len(line.rstrip('\r\n').split('\t')) != 9 + len(samples):
                    raise ValueError('Malformed VCF record')
                count += 1
    if not found:
        raise ValueError('Final VCF lacks column header')
    return dict(status='complete', samples=sorted(samples), variant_records=count)


if __name__ == '__main__':
    try:
        if sys.argv[1] == 'bam' and len(sys.argv) == 4:
            validate_bam(sys.argv[2], sys.argv[3])
        elif sys.argv[1] == 'vcf' and len(sys.argv) >= 4:
            print(json.dumps(validate_vcf(sys.argv[2], sys.argv[3:]), indent=2))
        else:
            raise ValueError('Usage: validate_data.py bam|vcf FILE SAMPLE [SAMPLE ...]')
    except (ValueError, OSError, EOFError, IndexError) as exc:
        sys.exit(f'ERROR: {exc}')
