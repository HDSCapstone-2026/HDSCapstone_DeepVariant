"""Data checks run locally; integration test needs NEXTFLOW_TEST=1 and Java/Nextflow."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('validate_data', ROOT / 'NF_gatk_baseline/bin/validate_data.py')
validate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validate)


class DataValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def bam(self, header):
        path = self.root / 'input.bam'
        header = header.encode()
        with gzip.open(path, 'wb') as stream:
            stream.write(b'BAM\x01' + struct.pack('<i', len(header)) + header)
        return path

    def test_bam_sample_and_sort(self):
        path = self.bam('@HD\tSO:coordinate\n@RG\tID:1\tSM:A\n')
        validate.validate_bam(path, 'A')
        with self.assertRaisesRegex(ValueError, 'SM=B'):
            validate.validate_bam(path, 'B')
        path = self.bam('@HD\tSO:unsorted\n@RG\tID:1\tSM:A\n')
        with self.assertRaisesRegex(ValueError, 'coordinate'):
            validate.validate_bam(path, 'A')

    def test_mixed_read_groups(self):
        path = self.bam('@HD\tSO:coordinate\n@RG\tID:1\tSM:A\n@RG\tID:2\tSM:B\n')
        with self.assertRaisesRegex(ValueError, 'SM=A'):
            validate.validate_bam(path, 'A')

    def test_vcf_samples_and_count(self):
        path = self.root / 'out.vcf.gz'
        with gzip.open(path, 'wt') as stream:
            stream.write('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n')
            stream.write('chr20\t1\t.\tA\tC\t50\t.\t.\tGT\t0/1\t0/0\n')
        self.assertEqual(validate.validate_vcf(path, ['B', 'A'])['variant_records'], 1)
        with self.assertRaisesRegex(ValueError, 'sample names'):
            validate.validate_vcf(path, ['A'])

    def test_empty_vcf_fails(self):
        path = self.root / 'out.vcf.gz'
        with gzip.open(path, 'wt') as stream:
            stream.write('##fileformat=VCFv4.2\n')
        with self.assertRaisesRegex(ValueError, 'column header'):
            validate.validate_vcf(path, ['A'])


@unittest.skipUnless(os.environ.get('NEXTFLOW_TEST') == '1', 'Set NEXTFLOW_TEST=1 with Java and Nextflow installed')
class NextflowIntegrationTest(unittest.TestCase):
    def test_stub_single_and_multiple_samples_and_invalid_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in {'ref.fa': '>chr20\nA\n', 'ref.fa.fai': 'chr20\t1000\t0\t1\t2\n',
                                  'ref.dict': '@SQ\tSN:chr20\tLN:1000\n',
                                  'a.bam': 'stub', 'a.bam.bai': 'stub',
                                  'b.bam': 'stub', 'b.bam.bai': 'stub'}.items():
                (root / name).write_text(content)
            for name, rows in [('single', 'A\ta.bam\n'), ('multi', 'A\ta.bam\nB\tb.bam\n'),
                               ('invalid', 'A\ta.bam\nA\tb.bam\n')]:
                samples = root / f'{name}.tsv'
                samples.write_text('sample\tbam\n' + rows)
                cmd = [os.environ.get('NEXTFLOW', 'nextflow'), 'run',
                       str(ROOT / 'NF_gatk_baseline/gatk_baseline.nf'), '-profile', 'stub', '-stub-run',
                       '--reference', str(root / 'ref.fa'), '--samples', str(samples),
                       '--interval', 'chr20:1-100', '--outdir', str(root / name),
                       '-work-dir', str(root / f'work-{name}')]
                result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=180)
                if name == 'invalid':
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('duplicate sample', result.stdout + result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(json.loads((root / name / 'cohort/summary.json').read_text())['status'], 'stub')
                    self.assertTrue((root / name / 'gvcfs/A.g.vcf.gz.tbi').exists())
                    if name == 'multi':
                        self.assertTrue((root / name / 'gvcfs/B.g.vcf.gz.tbi').exists())

    def test_real_scripts_with_mock_gatk(self):
        # Exercise non-stub command generation, input staging and final validation.
        # The mock emits tiny gzip VCF fixtures; it does not call biological variants.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ref.fa').write_text('>chr20\nA\n')
            (root / 'ref.fa.fai').write_text('chr20\t1000\t0\t1\t2\n')
            (root / 'ref.dict').write_text('@SQ\tSN:chr20\tLN:1000\n')
            for sample in ['A', 'B']:
                header = f'@HD\tSO:coordinate\n@RG\tID:1\tSM:{sample}\n'.encode()
                with gzip.open(root / f'{sample}.bam', 'wb') as handle:
                    handle.write(b'BAM\x01' + struct.pack('<i', len(header)) + header)
                (root / f'{sample}.bam.bai').write_text('mock index')
            (root / 'samples.tsv').write_text('sample\tbam\nA\tA.bam\nB\tB.bam\n')
            binary = root / 'bin'
            binary.mkdir()
            mock = binary / 'gatk'
            mock.write_text('#!' + sys.executable + '\n' + MOCK_GATK)
            mock.chmod(0o755)
            config = root / 'test.config'
            config.write_text("process { withLabel: calling { cpus = 1; memory = '1 GB' }; withLabel: cohort { cpus = 1; memory = '1 GB' } }\n")
            cmd = [os.environ.get('NEXTFLOW', 'nextflow'), 'run',
                   str(ROOT / 'NF_gatk_baseline/gatk_baseline.nf'), '-profile', 'local', '-c', str(config),
                   '--reference', str(root / 'ref.fa'), '--samples', str(root / 'samples.tsv'),
                   '--interval', 'chr20:1-100', '--outdir', str(root / 'out'),
                   '-work-dir', str(root / 'work')]
            env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'])
            result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((root / 'out/cohort/summary.json').read_text())
            self.assertEqual(summary, {'status': 'complete', 'samples': ['A', 'B'], 'variant_records': 0})


MOCK_GATK = r"""
import gzip
from pathlib import Path
import sys
args = sys.argv[1:]
if args == ['--version']:
    print('mock GATK for orchestration test')
    sys.exit(0)
for name in ['reference.fa', 'reference.fa.fai', 'reference.dict']:
    assert Path(name).is_file(), name
out = Path(args[args.index('-O') + 1])
if 'HaplotypeCaller' in args:
    assert Path('input.bam.bai').is_file()
    assert args[args.index('-ERC') + 1] == 'GVCF'
    samples = [out.name.split('.g.vcf.gz')[0]]
else:
    samples = []
    for i, arg in enumerate(args):
        if arg == '-V':
            assert Path(args[i + 1] + '.tbi').is_file()
            with gzip.open(args[i + 1], 'rt') as handle:
                for line in handle:
                    if line.startswith('#CHROM'):
                        samples.extend(line.rstrip().split('\t')[9:])
with gzip.open(out, 'wt') as handle:
    handle.write('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t' + '\t'.join(sorted(samples)) + '\n')
Path(str(out) + '.tbi').write_text('mock index')
"""
