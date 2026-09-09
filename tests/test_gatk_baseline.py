"""Orchestration tests; no claim of biological validation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import gzip

RUNNER = Path(__file__).resolve().parents[1] / 'workflows/gatk/run_baseline.py'
spec = importlib.util.spec_from_file_location('baseline', RUNNER)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, content in {'ref.fa': '>chr20\nA\n', 'ref.fa.fai': 'chr20\t1000\t0\t1\t2\n',
                              'ref.dict': '@SQ\tSN:chr20\tLN:1000\n',
                              'a.bam': 'placeholder', 'a.bam.bai': 'placeholder',
                              'b.bam': 'placeholder', 'b.bam.bai': 'placeholder',
                              'samples.tsv': 'sample\tbam\nA\ta.bam\nB\tb.bam\n'}.items():
            (self.root / name).write_text(content)
        self.argv = [str(RUNNER), '--reference', str(self.root / 'ref.fa'),
                     '--samples', str(self.root / 'samples.tsv'), '--interval', 'chr20:1-100',
                     '--output', str(self.root / 'result')]

    def test_dry_run(self):
        result = subprocess.run([sys.executable] + self.argv + ['--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 4)
        self.assertIn('CombineGVCFs', result.stdout)
        self.assertIn('GenotypeGVCFs', result.stdout)
        self.assertFalse((self.root / 'result').exists())

    def test_bad_inputs(self):
        for content in ('sample\tbam\nA\ta.bam\nA\tb.bam\n', 'sample,bam\nA,a.bam\n', 'sample\tbam\ncohort\ta.bam\n'):
            (self.root / 'samples.tsv').write_text(content)
            result = subprocess.run([sys.executable] + self.argv + ['--dry-run'], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_outside_interval(self):
        args = self.argv.copy()
        args[args.index('chr20:1-100')] = 'chr20:1-1001'
        self.assertNotEqual(subprocess.run([sys.executable] + args + ['--dry-run'], capture_output=True).returncode, 0)

    def test_sample_mismatch(self):
        with patch.object(baseline.subprocess, 'run'), patch.object(baseline.subprocess, 'check_output',
                return_value='@HD\tSO:coordinate\n@RG\tID:rg1\tSM:wrong\n'):
            with self.assertRaisesRegex(ValueError, 'SM=A'):
                baseline.check_bam('A', self.root / 'a.bam')

    def fake_run(self, cmd, **kwargs):
        if '-O' in cmd:
            target = Path(cmd[cmd.index('-O') + 1])
            with gzip.open(target, 'wt') as handle:
                handle.write('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n')
            Path(str(target) + '.tbi').write_text('mock index')
        return subprocess.CompletedProcess(cmd, 0)

    def test_complete_and_no_overwrite(self):
        with patch.object(sys, 'argv', self.argv), patch.object(baseline.shutil, 'which', return_value='/mock'), \
             patch.object(baseline, 'check_bam'), patch.object(baseline.subprocess, 'run', side_effect=self.fake_run):
            baseline.main()
            report = json.loads((self.root / 'result/run.json').read_text())
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['variant_records'], 0)
            self.assertEqual(len(report['steps']), 4)
            with self.assertRaises(FileExistsError):
                baseline.main()

    def test_failure_stops_pipeline(self):
        def fail(cmd, **kwargs):
            if 'HaplotypeCaller' in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            return self.fake_run(cmd, **kwargs)
        with patch.object(sys, 'argv', self.argv), patch.object(baseline.shutil, 'which', return_value='/mock'), \
             patch.object(baseline, 'check_bam'), patch.object(baseline.subprocess, 'run', side_effect=fail):
            with self.assertRaises(subprocess.CalledProcessError):
                baseline.main()
        report = json.loads((self.root / 'result/run.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertFalse((self.root / 'result/cohort.raw.vcf.gz').exists())


if __name__ == '__main__':
    unittest.main()
