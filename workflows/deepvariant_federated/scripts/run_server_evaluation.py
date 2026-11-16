#!/usr/bin/env python3
"""Run server-side hap.py/vcfeval for precomputed model VCFs.

Model inference and optional cohort joint-genotyping must publish the query
VCFs listed in ``--model-vcfs`` first. This controller evaluates those files;
it never reads client manifests or client checkpoints.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.schemas import path_is_within
from federated_variant_calling.deepvariant_federated.config import (
    canonical_config_hash,
    load_federated_config,
)
from bed_utils import merge_bed_files


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_path(path: Path) -> str:
    if path.is_file():
        return digest_file(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_symlink():
            raise SystemExit(f"symlinks inside the reference SDF are not allowed: {child}")
        if not child.is_file():
            continue
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(digest_file(child)))
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle, delimiter=delimiter)]


def safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unnamed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-manifest", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path,
                    help="selected federation YAML; determines the locked-test cohort size")
    ap.add_argument("--required-models", nargs="+", required=True,
                    choices=("stock", "centralized_finetuned", "federated_final"),
                    help="exact model IDs that must be evaluated for every locked-test sample/region")
    ap.add_argument("--model-vcfs", required=True, type=Path)
    ap.add_argument("--split", choices=("server_eval_test",), required=True)
    ap.add_argument("--evaluation-unit", choices=("region", "sample"), default="region")
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--reference-fai", required=True, type=Path)
    ap.add_argument("--reference-build", required=True)
    ap.add_argument("--sdf", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    ap.add_argument("--artifact-allowlist-root", required=True, type=Path)
    ap.add_argument("--hap-executable", default="hap.py")
    ap.add_argument("--hap-version", default="0.3.14")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1,
                    help="number of independent sample/region hap.py jobs to run concurrently")
    ap.add_argument("--resume", action="store_true",
                    help="reuse complete per-sample metrics and archive only incomplete outputs")
    ap.add_argument("--write-normalized-metrics", action="store_true",
                    help="write the combined normalized_metrics.csv after all evaluation jobs finish")
    ap.add_argument("--python-executable", default=sys.executable)
    ap.add_argument("--roc-plot-script", type=Path, default=HERE / "roc_plot.py")
    ap.add_argument("--config-hash", required=True)
    ap.add_argument("--silo-assignments", required=True, type=Path)
    ap.add_argument("--relatedness-audit", required=True, type=Path)
    ap.add_argument("--silo-diagnostics", required=True, type=Path)
    ap.add_argument("--benchmark-input-allowlist-root", required=True, type=Path)
    args = ap.parse_args()

    if args.threads < 1 or not 1 <= args.workers <= 16:
        raise SystemExit("--threads must be positive and --workers must be from 1 through 16")
    if not re.fullmatch(r"[a-f0-9]{64}", args.config_hash):
        raise SystemExit("--config-hash must be a lowercase SHA-256 digest")
    artifact_root = args.artifact_allowlist_root.resolve(strict=False)
    benchmark_root = args.benchmark_input_allowlist_root.resolve(strict=False)
    out_root = args.output_root.resolve(strict=False)
    federation_config_path = args.config.expanduser().resolve(strict=True)
    if not path_is_within(federation_config_path, benchmark_root):
        raise SystemExit("federation config escapes the server benchmark input allowlist")
    federation_config = load_federated_config(federation_config_path)
    if canonical_config_hash(federation_config) != args.config_hash:
        raise SystemExit("evaluation config hash does not match the selected federation config")
    required_test_models = set(args.required_models)
    if len(args.required_models) != len(required_test_models) or "federated_final" not in required_test_models:
        raise SystemExit("--required-models must be unique and include federated_final")
    if not path_is_within(out_root, artifact_root):
        raise SystemExit("evaluation output escapes the server artifact allowlist")
    benchmark_manifest_path = args.benchmark_manifest.resolve(strict=False)
    model_vcf_manifest_path = args.model_vcfs.resolve(strict=False)
    if not path_is_within(model_vcf_manifest_path, artifact_root):
        raise SystemExit("model VCF manifest escapes the server artifact allowlist")
    for path in (benchmark_manifest_path, args.reference.resolve(strict=False), args.reference_fai.resolve(strict=False),
                 args.sdf.resolve(strict=False),
                 args.silo_assignments, args.relatedness_audit, args.silo_diagnostics):
        if not path_is_within(path.resolve(strict=False), benchmark_root):
            raise SystemExit(f"server benchmark input escapes its allowlist: {path}")
    for path in (benchmark_manifest_path, model_vcf_manifest_path, args.reference.resolve(strict=False),
                 args.reference_fai.resolve(strict=False), args.roc_plot_script.resolve(strict=False)):
        if not path.is_file():
            raise SystemExit(f"required file is missing: {path}")
    if not args.sdf.resolve(strict=False).exists():
        raise SystemExit(f"matching reference SDF is missing: {args.sdf}")

    # Reuse the strict manifest checks, including the locked split boundary and
    # the requirement that every confident BED is limited to its region.
    validator = HERE / "validate_manifest.py"
    check = subprocess.run([sys.executable, str(validator), str(benchmark_manifest_path), "--fai", str(args.reference_fai.resolve(strict=False)),
                            "--purpose", "server", "--reference-build", args.reference_build,
                            "--silo-assignments", str(args.silo_assignments),
                            "--relatedness-audit", str(args.relatedness_audit), "--silo-diagnostics", str(args.silo_diagnostics),
                            "--input-allowlist-root", str(benchmark_root), "--config", str(federation_config_path)],
                           capture_output=True, text=True)
    if check.returncode:
        raise SystemExit(check.stderr.strip() or "server benchmark manifest validation failed")
    benchmarks = [row for row in read_csv(benchmark_manifest_path) if row.get("split") == args.split]
    if not benchmarks:
        raise SystemExit(f"benchmark manifest has no rows for {args.split}")
    if args.evaluation_unit == "sample":
        grouped_benchmarks: dict[str, list[dict[str, str]]] = {}
        for row in benchmarks:
            grouped_benchmarks.setdefault(row["sample_id"], []).append(row)
        out_root.mkdir(parents=True, exist_ok=True)
        merged_root = out_root / "_benchmark_inputs"
        merged_benchmarks = []
        for sample_id, sample_rows in sorted(grouped_benchmarks.items()):
            first = sample_rows[0]
            invariant_fields = ("reference_build", "truth_vcf", "truth_vcf_index", "capture_kit")
            if any(any(row.get(key) != first.get(key) for key in invariant_fields) for row in sample_rows[1:]):
                raise SystemExit(f"locked-test inputs change across windows for {sample_id}")

            def input_path(row: dict[str, str], key: str) -> Path:
                path = Path(row[key]).expanduser()
                if not path.is_absolute():
                    path = benchmark_manifest_path.parent / path
                path = path.resolve(strict=True)
                if not path_is_within(path, benchmark_root):
                    raise SystemExit(f"sample-level benchmark {key} escapes its input allowlist")
                return path

            sample_root = merged_root / safe_component(sample_id)
            target_bed = sample_root / "capture_targets.bed"
            confident_bed = sample_root / "confident.bed"
            merge_bed_files([input_path(row, "target_bed") for row in sample_rows], target_bed,
                            args.reference_fai.resolve(strict=True))
            merge_bed_files([input_path(row, "confident_bed") for row in sample_rows], confident_bed,
                            args.reference_fai.resolve(strict=True))
            combined = dict(first)
            combined["region"] = "EXOME"
            combined["target_bed"] = str(target_bed)
            combined["confident_bed"] = str(confident_bed)
            merged_benchmarks.append(combined)
        benchmarks = merged_benchmarks
    models = read_csv(model_vcf_manifest_path)
    required_model_fields = {"model_id", "checkpoint_id", "checkpoint_bundle", "checkpoint_sha256", "schema_hash",
                             "round_id", "sample_id", "region_id", "reference_build", "query_vcf", "query_vcf_index",
                             "calling_mode", "caller_settings_hash"}
    if not models or required_model_fields - set(models[0]):
        raise SystemExit(f"model VCF manifest requires columns: {sorted(required_model_fields)}")
    required_values = ("model_id", "checkpoint_id", "checkpoint_bundle", "checkpoint_sha256", "schema_hash",
                       "round_id", "sample_id", "region_id", "reference_build", "query_vcf",
                       "query_vcf_index", "calling_mode", "caller_settings_hash")
    for row_number, row in enumerate(models, 2):
        if any(not row.get(key) for key in required_values):
            raise SystemExit(f"model VCF row {row_number} has an empty required value")
        for key in ("checkpoint_sha256", "schema_hash", "caller_settings_hash"):
            if not re.fullmatch(r"[a-f0-9]{64}", row[key]):
                raise SystemExit(f"model VCF row {row_number} requires {key} as lowercase SHA-256")
        try:
            if int(row["round_id"]) < 0:
                raise ValueError
        except ValueError:
            raise SystemExit(f"model VCF row {row_number} has an invalid round_id") from None
    if args.split == "server_eval_test":
        permitted = required_test_models
        invalid = {row["model_id"] for row in models if row["model_id"] not in permitted}
        if invalid:
            raise SystemExit(f"locked test evaluation rejects undeclared model IDs: {sorted(invalid)}")
    if len({(row["model_id"], row["sample_id"], row["region_id"]) for row in models}) != len(models):
        raise SystemExit("duplicate model/sample/region query VCF row")
    benchmark_keys = {(row["sample_id"], row["region"]) for row in benchmarks}
    unmatched = [(row["sample_id"], row["region_id"]) for row in models
                 if (row["sample_id"], row["region_id"]) not in benchmark_keys]
    if args.evaluation_unit == "sample":
        unmatched = [(row["sample_id"], row["region_id"]) for row in models
                     if row["region_id"] != "EXOME" or (row["sample_id"], "EXOME") not in benchmark_keys]
    if unmatched:
        raise SystemExit(f"model VCF manifest includes rows outside this benchmark split: {unmatched[:3]}")
    if args.split == "server_eval_test":
        for sample_id, region_id in benchmark_keys:
            model_ids = {row["model_id"] for row in models
                         if row["sample_id"] == sample_id and row["region_id"] == region_id}
            if model_ids != required_test_models:
                raise SystemExit(
                    f"locked evaluation requires exactly {sorted(required_test_models)} "
                    f"for {sample_id}/{region_id}"
                )
    settings_by_sample_region = {}
    for row in models:
        key = (row["sample_id"], row["region_id"])
        settings_by_sample_region.setdefault(key, set()).add(row["caller_settings_hash"])
    if any(len(hashes) != 1 for hashes in settings_by_sample_region.values()):
        raise SystemExit("model comparisons must use the same caller settings hash per sample/region")
    schemas_by_sample_region = {}
    for row in models:
        key = (row["sample_id"], row["region_id"])
        schemas_by_sample_region.setdefault(key, set()).add(row["schema_hash"])
    if any(len(hashes) != 1 for hashes in schemas_by_sample_region.values()):
        raise SystemExit("model comparisons must use the same checkpoint schema per sample/region")

    benchmark_lookup = {(row["sample_id"], row["region"]): row for row in benchmarks}
    # These reference and provenance artifacts are shared by every sample.
    # Hash them once before concurrent scoring instead of rereading large
    # reference/SDF files for each sample.
    shared_hashes = {
        "manifest_sha256": digest_file(benchmark_manifest_path),
        "reference_sha256": digest_file(args.reference.resolve(strict=False)),
        "sdf_sha256": digest_path(args.sdf.resolve(strict=False)),
        "silo_assignments_sha256": digest_file(args.silo_assignments),
        "relatedness_audit_sha256": digest_file(args.relatedness_audit),
        "silo_diagnostics_sha256": digest_file(args.silo_diagnostics),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    completed = []

    version = subprocess.run([args.hap_executable, "--version"], capture_output=True, text=True)
    if version.returncode != 0 or args.hap_version not in (version.stdout + version.stderr):
        raise SystemExit(f"hap.py runtime is not the required version {args.hap_version}")

    def evaluate(model: dict[str, str]) -> str | None:
        key = (model["sample_id"], model["region_id"])
        benchmark = benchmark_lookup.get(key)
        if benchmark is None:
            return None
        if benchmark["reference_build"] != args.reference_build or model["reference_build"] != benchmark["reference_build"]:
            raise SystemExit(f"model/reference build mismatch for {model['sample_id']} {model['region_id']}")
        if not re.fullmatch(r"[a-f0-9]{64}", model["checkpoint_sha256"]):
            raise SystemExit("model VCF manifest requires a lowercase SHA-256 checkpoint digest")
        if not re.fullmatch(r"[a-f0-9]{64}", model["schema_hash"]):
            raise SystemExit("model VCF manifest requires a lowercase checkpoint schema hash")
        checkpoint_bundle = Path(model["checkpoint_bundle"]).expanduser()
        if not checkpoint_bundle.is_absolute():
            checkpoint_bundle = model_vcf_manifest_path.parent / checkpoint_bundle
        checkpoint_bundle = checkpoint_bundle.resolve(strict=False)
        if not path_is_within(checkpoint_bundle, artifact_root):
            raise SystemExit("checkpoint bundle escapes the approved server model-artifact root")
        checkpoint_manifest_path = checkpoint_bundle / "manifest.json"
        if (not path_is_within(checkpoint_manifest_path.resolve(strict=False), checkpoint_bundle)
                or not checkpoint_manifest_path.is_file()):
            raise SystemExit(f"checkpoint bundle manifest is missing: {checkpoint_manifest_path}")
        payload_manifest = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
        payload = (checkpoint_bundle / payload_manifest.get("payload_file", "")).resolve(strict=False)
        gate = payload_manifest.get("compatibility_gate", {})
        gate_proofs_ok = gate.get("status") == "passed" and all(
            gate.get(name, {}).get("status") == "passed"
            and re.fullmatch(r"[a-f0-9]{64}", gate.get(name, {}).get("evidence_sha256", ""))
            for name in ("round_trip", "restore_smoke", "inference_smoke"))
        if (payload_manifest.get("status") != "validated"
                or payload_manifest.get("bundle_type") != "global_checkpoint"
                or not gate_proofs_ok
                or payload_manifest.get("schema_hash") != model["schema_hash"]
                or payload_manifest.get("payload_sha256") != model["checkpoint_sha256"]
                or payload_manifest.get("checkpoint_id") != model["checkpoint_id"]
                or payload_manifest.get("model_id") != model["model_id"]
                or int(payload_manifest.get("round_id", -1)) != int(model["round_id"])
                or not path_is_within(payload, checkpoint_bundle)
                or not payload.is_file() or digest_file(payload) != model["checkpoint_sha256"]):
            raise SystemExit(f"checkpoint bundle verification failed: {checkpoint_bundle}")
        query_vcf = Path(model["query_vcf"]).expanduser()
        query_index = Path(model["query_vcf_index"]).expanduser()
        if not query_vcf.is_absolute():
            query_vcf = model_vcf_manifest_path.parent / query_vcf
        if not query_index.is_absolute():
            query_index = model_vcf_manifest_path.parent / query_index
        query_vcf = query_vcf.resolve(strict=False)
        query_index = query_index.resolve(strict=False)
        if not path_is_within(query_vcf, artifact_root) or not path_is_within(query_index, artifact_root):
            raise SystemExit("query VCF or index escapes the approved server model-artifact root")
        if not query_vcf.is_file() or query_vcf.stat().st_size == 0 or not query_index.is_file():
            raise SystemExit(f"query VCF or index is missing: {query_vcf}")
        if model["calling_mode"] not in {"per_sample", "joint"}:
            raise SystemExit("calling_mode must be per_sample or joint")
        bed = (benchmark_manifest_path.parent / benchmark["confident_bed"]).resolve(strict=False)
        target_bed = (benchmark_manifest_path.parent / benchmark["target_bed"]).resolve(strict=False)
        truth = (benchmark_manifest_path.parent / benchmark["truth_vcf"]).resolve(strict=False)
        truth_index = (benchmark_manifest_path.parent / benchmark["truth_vcf_index"]).resolve(strict=False)
        if any(not path.is_file() for path in (bed, target_bed, truth, truth_index)):
            raise SystemExit("benchmark truth/confident BED inputs are missing")
        region_id = safe_component(model["region_id"])
        eval_dir = out_root / safe_component(model["model_id"]) / safe_component(model["sample_id"]) / region_id
        happy_dir = eval_dir / "happy"
        if eval_dir.exists():
            if not args.resume:
                raise SystemExit(f"evaluation output is immutable and already exists: {eval_dir}")
            prefix = happy_dir / f"{safe_component(model['sample_id'])}_{safe_component(model['model_id'])}_happy_eval"
            summary = Path(f"{prefix}.summary.csv")
            extended = Path(f"{prefix}.extended.csv")
            roc = Path(f"{prefix}.roc.all.csv.gz")
            plot = happy_dir / f"{safe_component(model['sample_id'])}_{safe_component(model['model_id'])}_roc.png"
            metadata_path = eval_dir / "evaluation_metadata.json"
            metrics_csv = eval_dir / "metrics" / "metrics.csv"
            reusable = False
            if all(path.is_file() and path.stat().st_size for path in
                   (summary, extended, roc, plot, metadata_path, metrics_csv)):
                try:
                    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
                    reusable = (
                        saved.get("split") == args.split
                        and saved.get("model_id") == model["model_id"]
                        and saved.get("checkpoint_id") == model["checkpoint_id"]
                        and saved.get("checkpoint_sha256") == model["checkpoint_sha256"]
                        and saved.get("round_id") == int(model["round_id"])
                        and saved.get("sample_id") == model["sample_id"]
                        and saved.get("region_id") == model["region_id"]
                        and saved.get("config_hash") == args.config_hash
                        and saved.get("manifest_sha256") == shared_hashes["manifest_sha256"]
                        and saved.get("model_vcf_sha256") == digest_file(query_vcf)
                        and saved.get("truth_vcf_sha256") == digest_file(truth)
                        and saved.get("model_vcf_index_sha256") == digest_file(query_index)
                        and saved.get("truth_vcf_index_sha256") == digest_file(truth_index)
                        and saved.get("reference_sha256") == shared_hashes["reference_sha256"]
                        and saved.get("sdf_sha256") == shared_hashes["sdf_sha256"]
                        and saved.get("silo_assignments_sha256") == shared_hashes["silo_assignments_sha256"]
                        and saved.get("relatedness_audit_sha256") == shared_hashes["relatedness_audit_sha256"]
                        and saved.get("silo_diagnostics_sha256") == shared_hashes["silo_diagnostics_sha256"]
                        and saved.get("hap_py_version") == args.hap_version
                    )
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    reusable = False
            if reusable:
                return str(eval_dir)
            archive = (out_root / "_interrupted" / safe_component(model["model_id"])
                       / safe_component(model["sample_id"]) / f"{region_id}-{time.time_ns()}")
            archive.parent.mkdir(parents=True, exist_ok=True)
            eval_dir.rename(archive)
        happy_dir.mkdir(parents=True)
        prefix = happy_dir / f"{safe_component(model['sample_id'])}_{safe_component(model['model_id'])}_happy_eval"
        command = [args.hap_executable, str(truth), str(query_vcf), "-f", str(bed), "-r", str(args.reference),
                   "--engine-vcfeval-template", str(args.sdf), "-o", str(prefix), "--engine=vcfeval",
                   f"--threads={args.threads}"]
        log = happy_dir / "hap.py.log"
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            raise SystemExit(f"hap.py failed for {model['model_id']}/{model['sample_id']}/{region_id}; see {log}")
        summary = Path(f"{prefix}.summary.csv")
        extended = Path(f"{prefix}.extended.csv")
        roc = Path(f"{prefix}.roc.all.csv.gz")
        plot = happy_dir / f"{safe_component(model['sample_id'])}_{safe_component(model['model_id'])}_roc.png"
        for required in (summary, extended, roc):
            if not required.is_file() or not required.stat().st_size:
                raise SystemExit(f"hap.py required output missing or empty: {required}")
        plot_run = subprocess.run([args.python_executable, str(args.roc_plot_script), str(roc), str(plot)],
                                  capture_output=True, text=True)
        if plot_run.returncode or not plot.is_file() or not plot.stat().st_size:
            raise SystemExit(f"ROC plot generation failed: {plot_run.stderr}")
        bed_intervals = {}
        with bed.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and not line.startswith(("#", "track")):
                    fields = line.rstrip("\n").split("\t")
                    bed_intervals.setdefault(fields[0], []).append((int(fields[1]), int(fields[2])))
        confidence_bases = 0
        for intervals in bed_intervals.values():
            intervals.sort()
            merged = []
            for start, end in intervals:
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
            confidence_bases += sum(end - start for start, end in merged)
        metadata = {
            "evaluation_type": "server_happy", "split": args.split,
            "label_source": "matched_1kgp_high_coverage_wgs_genotypes",
            "evaluation_interpretation": "wes_to_wgs_genotype_concordance_not_independent_truth_accuracy",
            "model_id": model["model_id"], "checkpoint_id": model["checkpoint_id"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            "round_id": int(model["round_id"]), "sample_id": model["sample_id"], "region_id": model["region_id"],
            "calling_mode": model["calling_mode"], "confident_bases": confidence_bases,
            "config_hash": args.config_hash, "manifest_sha256": shared_hashes["manifest_sha256"],
            "model_vcf_sha256": digest_file(query_vcf), "truth_vcf_sha256": digest_file(truth),
            "model_vcf_index_sha256": digest_file(query_index), "truth_vcf_index_sha256": digest_file(truth_index),
            "checkpoint_bundle_manifest_sha256": digest_file(checkpoint_manifest_path),
            "confident_bed_sha256": digest_file(bed), "reference_sha256": shared_hashes["reference_sha256"],
            "sdf_sha256": shared_hashes["sdf_sha256"], "hap_py_version": args.hap_version,
            "silo_assignments_sha256": shared_hashes["silo_assignments_sha256"],
            "relatedness_audit_sha256": shared_hashes["relatedness_audit_sha256"],
            "silo_diagnostics_sha256": shared_hashes["silo_diagnostics_sha256"],
            "target_bed_sha256": digest_file(target_bed), "capture_kit": benchmark["capture_kit"],
            "settings": {"engine": "vcfeval", "threads": args.threads, "reference_build": benchmark["reference_build"],
                         "region": model["region_id"], "query": str(query_vcf), "truth": str(truth),
                         "confident_bed": str(bed), "target_bed": str(target_bed),
                         "capture_kit": benchmark["capture_kit"],
                         "calling_mode": model["calling_mode"], "command": command},
        }
        metadata_path = eval_dir / "evaluation_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        metrics_dir = eval_dir / "metrics"
        collect = subprocess.run([sys.executable, str(HERE / "collect_happy_metrics.py"),
                                  "--summary", str(summary), "--extended", str(extended), "--roc", str(roc),
                                  "--plot", str(plot), "--metadata", str(metadata_path), "--output-dir", str(metrics_dir)],
                                 capture_output=True, text=True)
        if collect.returncode:
            raise SystemExit(collect.stderr.strip() or "hap.py metrics normalization failed")
        return str(eval_dir)

    if args.workers == 1:
        completed = [result for model in models if (result := evaluate(model))]
    else:
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="hap-sample") as pool:
            futures = [pool.submit(evaluate, model) for model in models]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    completed.append(result)
    if len(completed) != len(models):
        raise SystemExit(f"evaluation completed {len(completed)} of {len(models)} model VCF rows")
    metrics_path = None
    if args.write_normalized_metrics:
        metric_files = sorted(Path(path) / "metrics" / "metrics.csv" for path in completed)
        if any(not path.is_file() or not path.stat().st_size for path in metric_files):
            raise SystemExit("normalized per-sample metrics are missing or empty")
        metrics_path = out_root / "normalized_metrics.csv"
        temporary_metrics = metrics_path.with_suffix(".csv.tmp")
        writer = None
        with temporary_metrics.open("w", newline="", encoding="utf-8") as combined:
            for metric_file in metric_files:
                with metric_file.open(newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(combined, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
        os.replace(temporary_metrics, metrics_path)
    print(json.dumps({"evaluation_type": "server_happy", "split": args.split,
                      "workers": args.workers, "threads_per_job": args.threads,
                      "completed_count": len(completed), "normalized_metrics": str(metrics_path) if metrics_path else None,
                      "completed": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
