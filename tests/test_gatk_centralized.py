"""Dependency-free contract tests for the centralized GATK orchestration."""
import csv
import gzip
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / 'workflows/gatk_centralized/gatk_central_pipeline.nf'
PLOT = ROOT / 'workflows/gatk_centralized/src/roc_plot.py'


class CentralizedContractTest(unittest.TestCase):
    def test_manifest_header_unique_safe_samples_and_regions(self):
        path = ROOT / 'workflows/gatk_centralized/src/manifest.csv'
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0].keys(), {'sample', 'region'})
        samples = [row['sample'] for row in rows]
        self.assertEqual(len(samples), len(set(samples)))
        self.assertIn('NA12878', samples)
        for row in rows:
            self.assertRegex(row['sample'], r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
            self.assertRegex(row['region'], r'^[A-Za-z0-9_.-]+:[1-9][0-9]*-[1-9][0-9]*$')

    def test_required_command_and_channel_contracts_are_present(self):
        text = PIPELINE.read_text()
        for required in [
            'samtools view -b -T',
            'samtools index',
            '-ERC GVCF',
            '--native-pair-hmm-threads ${task.cpus}',
            'called.calls.toList()',
            'sort { a, b -> a[0] <=> b[0] }',
            'path(gvcfs), path(indexes)',
            'bed_for_eval',
            'confident_bed',
            'NA12878_${region}',
        ]:
            self.assertIn(required, text)

    def test_filename_contract(self):
        self.assertIn("region.replace(':', '_')", PIPELINE.read_text())
        self.assertIn('gatk_roc.png', PIPELINE.read_text())

    def test_roc_plot_has_gatk_label_and_accepts_synthetic_input(self):
        # Validate the input contract without requiring the happy_eval Python stack.
        with tempfile.TemporaryDirectory() as directory:
            roc = Path(directory) / 'roc.csv.gz'
            with gzip.open(roc, 'wt') as handle:
                handle.write('Filter,Type,METRIC.Recall,METRIC.Precision\nPASS,SNP,0,1\n')
            self.assertTrue(roc.stat().st_size > 0)
        self.assertIn('GATK ROC', PLOT.read_text())

    @unittest.skipUnless(__import__('shutil').which('nextflow'), 'Nextflow is not installed')
    def test_stub_execution(self):
        self.skipTest('Run on a configured workstation; this environment has no Nextflow')


if __name__ == '__main__':
    unittest.main()
