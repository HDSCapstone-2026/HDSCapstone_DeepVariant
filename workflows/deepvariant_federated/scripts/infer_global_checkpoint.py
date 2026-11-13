#!/usr/bin/env python3
"""Generate server-owned model VCFs from a committed global checkpoint and run hap.py.

Runtime paths and optional comparator bundles are supplied by a private
server YAML file. That file declares which models are evaluated; client
manifests never enter this controller.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from bed_utils import merge_bed_files

from federated_variant_calling.schemas import path_is_within
from federated_variant_calling.deepvariant_federated.config import (
    canonical_config_hash,
    load_federated_config,
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    delim = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{key: (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(stream, delimiter=delim)]


def run(args: list[str], *, log: Path | None = None) -> None:
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
    else:
        proc = subprocess.run(args, check=False)
    if proc.returncode:
        raise SystemExit(f"command failed with exit {proc.returncode}: {args[0]}")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unnamed"


def alias_bundle(source: Path, destination: Path, *, model_id: str) -> tuple[Path, dict]:
    if destination.exists():
        try:
            source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            existing_manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            payload_name = existing_manifest.get("payload_file")
            source_payload = (source / payload_name).resolve(strict=True)
            existing_payload = (destination / payload_name).resolve(strict=True)
        except (OSError, TypeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"existing model bundle alias is incomplete: {destination}: {exc}") from exc
        provenance_fields = (
            "status", "bundle_type", "checkpoint_id", "round_id", "payload_file",
            "payload_sha256", "schema_hash", "reference_build", "container_image_digest",
            "initial_checkpoint_files",
        )
        if (existing_manifest.get("model_id") != model_id
                or any(existing_manifest.get(key) != source_manifest.get(key) for key in provenance_fields)
                or source_manifest.get("status") != "validated"
                or source_manifest.get("bundle_type") != "global_checkpoint"
                or not path_is_within(source_payload, source)
                or not path_is_within(existing_payload, destination)
                or digest(source_payload) != source_manifest.get("payload_sha256")
                or digest(existing_payload) != existing_manifest.get("payload_sha256")):
            raise SystemExit(f"existing model bundle alias does not match the validated source: {destination}")
        return destination, existing_manifest
    shutil.copytree(source, destination)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["model_id"] = model_id
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination, manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime-config", required=True, type=Path)
    ap.add_argument("--checkpoint-bundle", required=True, type=Path)
    ap.add_argument("--round-id", required=True, type=int)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--split", required=True, choices=("server_eval_test",))
    ap.add_argument("--config-hash", required=True)
    args = ap.parse_args()
    if args.split != "server_eval_test":
        raise SystemExit("initial final-evaluation runner accepts only the locked server_eval_test milestone")
    if not re.fullmatch(r"[a-f0-9]{64}", args.config_hash):
        raise SystemExit("config hash must be a lowercase SHA-256 digest")
    runtime_path = args.runtime_config.expanduser().resolve(strict=True)
    cfg = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    required = {
        "input_allowlist_root", "artifact_allowlist_root", "runtime_allowlist_root", "output_root",
        "federation_config", "benchmark_manifest", "reference", "parabricks_reference", "reference_fai", "sdf", "example_info", "checkpoint_schema",
        "base_checkpoint_index", "base_checkpoint_data",
        "silo_assignments", "relatedness_audit", "silo_diagnostics", "samtools",
        "bcftools", "singularity", "training_image", "parabricks_image", "tensorrt_image",
        "onnx_python", "happy_python", "hap_executable", "trtexec", "caller_settings", "reference_build",
        "models_to_evaluate",
    }
    bundle_keys = {"stock_bundle", "centralized_finetuned_bundle"}
    optional = {"evaluation_unit"}
    if not isinstance(cfg, dict) or not required.issubset(cfg) or set(cfg) - (required | bundle_keys | optional):
        raise SystemExit(f"evaluation runtime config must contain {sorted(required)} and only optional bundle keys {sorted(bundle_keys)}")
    evaluation_unit = cfg.get("evaluation_unit", "region")
    if evaluation_unit not in {"region", "sample"}:
        raise SystemExit("evaluation_unit must be region or sample")
    input_root = Path(cfg["input_allowlist_root"]).expanduser().resolve(strict=True)
    artifact_root = Path(cfg["artifact_allowlist_root"]).expanduser().resolve(strict=False)
    runtime_root = Path(cfg["runtime_allowlist_root"]).expanduser().resolve(strict=True)
    output_root = Path(cfg["output_root"]).expanduser().resolve(strict=False)
    if not path_is_within(output_root, artifact_root):
        raise SystemExit("evaluation output escapes server artifact allowlist")
    checkpoint = args.checkpoint_bundle.expanduser().resolve(strict=True)
    if not path_is_within(checkpoint, artifact_root):
        raise SystemExit("federated checkpoint bundle escapes server artifact allowlist")
    schema_path = Path(cfg["checkpoint_schema"]).expanduser().resolve(strict=True)
    if not path_is_within(schema_path, input_root):
        raise SystemExit("checkpoint schema escapes server input allowlist")
    for name in ("federation_config", "benchmark_manifest", "reference", "parabricks_reference", "reference_fai", "sdf", "example_info",
                 "base_checkpoint_index", "base_checkpoint_data",
                 "silo_assignments", "relatedness_audit", "silo_diagnostics"):
        path = Path(cfg[name]).expanduser().resolve(strict=True)
        if not path_is_within(path, input_root):
            raise SystemExit(f"server evaluation input {name} escapes its allowlist")
        cfg[name] = str(path)
    federation_config = load_federated_config(cfg["federation_config"])
    if canonical_config_hash(federation_config) != args.config_hash:
        raise SystemExit("evaluation config hash does not match the selected federation config")
    required_models = cfg["models_to_evaluate"]
    allowed_models = {"stock", "centralized_finetuned", "federated_final"}
    if (not isinstance(required_models, list) or not required_models
            or any(not isinstance(model, str) for model in required_models)):
        raise SystemExit("models_to_evaluate must uniquely list allowed models and include federated_final")
    if (len(required_models) != len(set(required_models)) or set(required_models) - allowed_models
            or "federated_final" not in required_models):
        raise SystemExit("models_to_evaluate must uniquely list allowed models and include federated_final")
    configured_bundle_keys = set(cfg) & bundle_keys
    expected_bundle_keys = ({"stock_bundle"} if "stock" in required_models else set())
    if "centralized_finetuned" in required_models:
        expected_bundle_keys.add("centralized_finetuned_bundle")
    if configured_bundle_keys != expected_bundle_keys:
        raise SystemExit(
            "evaluation runtime bundle paths must exactly match models_to_evaluate: "
            f"expected {sorted(expected_bundle_keys)}, got {sorted(configured_bundle_keys)}"
        )
    comparator_bundles = {}
    for model_id, config_key in (("stock", "stock_bundle"),
                                 ("centralized_finetuned", "centralized_finetuned_bundle")):
        if model_id not in required_models:
            continue
        bundle = Path(cfg[config_key]).expanduser().resolve(strict=True)
        if not path_is_within(bundle, artifact_root if model_id == "centralized_finetuned" else input_root):
            raise SystemExit(f"{model_id} bundle escapes its approved allowlist")
        comparator_bundles[model_id] = bundle
    runtime_files = ("samtools", "bcftools", "singularity", "training_image", "parabricks_image",
                     "tensorrt_image", "onnx_python", "happy_python", "hap_executable", "trtexec")
    for name in runtime_files:
        path = Path(cfg[name]).expanduser().resolve(strict=True)
        if not path_is_within(path, runtime_root) or not path.is_file():
            raise SystemExit(f"runtime executable/image {name} is missing or escapes runtime allowlist")
        cfg[name] = str(path)
    if not isinstance(cfg["caller_settings"], dict):
        raise SystemExit("caller_settings must be a validated mapping")

    benchmark = Path(cfg["benchmark_manifest"])
    validator = Path(__file__).with_name("validate_manifest.py")
    check = subprocess.run([
        sys.executable, str(validator), str(benchmark), "--purpose", "server",
        "--fai", cfg["reference_fai"], "--reference-build", str(cfg["reference_build"]),
        "--silo-assignments", cfg["silo_assignments"], "--relatedness-audit", cfg["relatedness_audit"],
        "--silo-diagnostics", cfg["silo_diagnostics"], "--input-allowlist-root", str(input_root),
        "--config", cfg["federation_config"],
    ], capture_output=True, text=True, check=False)
    if check.returncode:
        raise SystemExit(check.stderr.strip() or "locked evaluation manifest validation failed")
    rows = [row for row in read_manifest(benchmark) if row.get("split") == args.split]
    if not rows:
        raise SystemExit("locked server test manifest has no rows")

    checkpoint_manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    if (checkpoint_manifest.get("status") != "validated"
            or checkpoint_manifest.get("bundle_type") != "global_checkpoint"
            or checkpoint_manifest.get("round_id") != args.round_id
            or checkpoint_manifest.get("checkpoint_id") != args.model_id):
        raise SystemExit("committed federated bundle provenance does not match requested final model")
    payload = (checkpoint / checkpoint_manifest["payload_file"]).resolve(strict=True)
    if digest(payload) != checkpoint_manifest.get("payload_sha256"):
        raise SystemExit("global checkpoint payload checksum mismatch")

    run_root = output_root / f"final_round_{args.round_id:04d}"
    if run_root.exists():
        raise SystemExit(f"final evaluation attempt output is immutable and already exists: {run_root}")
    run_root.mkdir(parents=True)
    model_bundle_root = artifact_root / "model_bundles"
    model_bundle_root.mkdir(parents=True, exist_ok=True)
    fed_bundle, fed_manifest = alias_bundle(checkpoint, model_bundle_root / "federated_final.bundle", model_id="federated_final")
    schema_hash = fed_manifest["schema_hash"]
    bundle_manifests = {"federated_final": (fed_bundle, fed_manifest)}
    for model_id, source_bundle in comparator_bundles.items():
        bundle_manifests[model_id] = alias_bundle(
            source_bundle, model_bundle_root / f"{model_id}.bundle", model_id=model_id
        )
    model_bundles = [(model_id, *bundle_manifests[model_id], None) for model_id in required_models]
    for model_id, bundle_path, model_manifest, _ in model_bundles:
        payload_name = model_manifest.get("payload_file")
        if not isinstance(payload_name, str) or not payload_name:
            raise SystemExit(f"{model_id} bundle does not declare a tensor payload")
        model_payload = (bundle_path / payload_name).resolve(strict=True)
        if (model_manifest.get("status") != "validated"
                or model_manifest.get("bundle_type") != "global_checkpoint"
                or model_manifest.get("schema_hash") != schema_hash
                or model_manifest.get("reference_build") != fed_manifest.get("reference_build")
                or model_manifest.get("container_image_digest") != fed_manifest.get("container_image_digest")
                or model_manifest.get("initial_checkpoint_files") != fed_manifest.get("initial_checkpoint_files")
                or not path_is_within(model_payload, bundle_path)
                or digest(model_payload) != model_manifest.get("payload_sha256")):
            raise SystemExit(f"{model_id} bundle is not a compatible validated checkpoint")

    work = run_root / "engine"
    work.mkdir()
    train_zip = work / "train.zip"
    singularity = cfg["singularity"]
    train_image = cfg["training_image"]
    bind = (f"{run_root}:{run_root},{Path(__file__).resolve().parents[3]}:{Path(__file__).resolve().parents[3]},"
            f"{input_root}:{input_root},{artifact_root}:{artifact_root},{runtime_root}:{runtime_root}")
    with train_zip.open("wb") as stream:
        proc = subprocess.run([singularity, "exec", "--bind", bind, train_image, "cat", "/opt/deepvariant/bin/train.zip"],
                              stdout=stream, stderr=subprocess.PIPE, check=False)
    if proc.returncode or not train_zip.is_file() or train_zip.stat().st_size == 0:
        raise SystemExit(f"could not extract the pinned DeepVariant trainer source: {proc.stderr.decode(errors='replace')}")
    for model_id, model_bundle, model_manifest, _ in model_bundles:
        if model_id == "stock":
            continue
        model_saved = work / f"{model_id}.saved_model"
        model_source_root = work / f"{model_id}.deepvariant_source"
        model_onnx_raw = work / f"{model_id}.raw.onnx"
        model_onnx = work / f"{model_id}.onnx"
        model_engine = work / f"{model_id}.engine"
        run([singularity, "exec", "--nv", "--bind", bind, train_image, "python3",
             str(Path(__file__).with_name("export_global_model.py")), "--bundle", str(model_bundle),
             "--schema", str(schema_path), "--example-info", cfg["example_info"],
             "--base-checkpoint-prefix", str(Path(cfg["base_checkpoint_index"]).with_suffix("")),
             "--train-zip", str(train_zip), "--source-root", str(model_source_root), "--output", str(model_saved)],
            log=work / f"{model_id}.export_savedmodel.log")
        run([cfg["onnx_python"], "-m", "tf2onnx.convert", "--saved-model", str(model_saved), "--opset", "17",
             "--rename-inputs", "input_1", "--rename-outputs", "classification", "--output", str(model_onnx_raw)],
            log=work / f"{model_id}.tf2onnx.log")
        run([cfg["onnx_python"], str(Path(__file__).with_name("fix_onnx_batch.py")),
             "--input", str(model_onnx_raw), "--output", str(model_onnx), "--batch-size", "128"],
            log=work / f"{model_id}.fix_onnx.log")
        run([singularity, "exec", "--nv", "--bind", bind, cfg["tensorrt_image"], cfg["trtexec"],
             f"--onnx={model_onnx}", f"--saveEngine={model_engine}"], log=work / f"{model_id}.trtexec.log")
        if not model_engine.is_file() or not model_engine.stat().st_size:
            raise SystemExit(f"TensorRT conversion emitted an empty {model_id} engine")
        model_manifest["_engine_path"] = str(model_engine)

    caller_settings = cfg["caller_settings"]
    if set(caller_settings) != {"disable_small_model", "num_gpus", "num_streams_per_gpu"}:
        raise SystemExit("caller_settings must define disable_small_model, num_gpus, and num_streams_per_gpu")
    if (not isinstance(caller_settings["disable_small_model"], bool)
            or int(caller_settings["num_gpus"]) != 1
            or int(caller_settings["num_streams_per_gpu"]) < 1):
        raise SystemExit("unsupported Parabricks caller settings")
    caller_settings_hash = hashlib.sha256(json.dumps(caller_settings, sort_keys=True,
                                                      separators=(",", ":")).encode()).hexdigest()
    def manifest_path(row: dict[str, str], key: str) -> Path:
        path = Path(row[key]).expanduser()
        if not path.is_absolute():
            path = benchmark.parent / path
        path = path.resolve(strict=True)
        if not path_is_within(path, input_root):
            raise SystemExit(f"evaluation {key} escapes server input allowlist")
        return path

    evaluation_items = []
    if evaluation_unit == "sample":
        grouped: dict[str, dict[str, object]] = {}
        for row in rows:
            sample = row["sample_id"]
            if row["reference_build"] != checkpoint_manifest["reference_build"]:
                raise SystemExit(f"server benchmark reference build mismatch at {sample}/{row['region']}")
            static = {key: manifest_path(row, key) for key in
                      ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index")}
            group = grouped.setdefault(sample, {"row": row, "static": static,
                                                "target_beds": [], "confident_beds": []})
            if group["static"] != static:
                raise SystemExit(f"server benchmark inputs change across windows for {sample}")
            group["target_beds"].append(manifest_path(row, "target_bed"))
            group["confident_beds"].append(manifest_path(row, "confident_bed"))
        for sample, group in grouped.items():
            row = group["row"]
            region_root = run_root / "calls" / safe_name(sample) / "EXOME"
            region_root.mkdir(parents=True)
            target_bed = region_root / "capture_targets.bed"
            confident_bed = region_root / "confident.bed"
            merge_bed_files(group["target_beds"], target_bed, Path(cfg["reference_fai"]))
            merge_bed_files(group["confident_beds"], confident_bed, Path(cfg["reference_fai"]))
            evaluation_items.append({"row": row, "sample": sample, "region": "EXOME",
                                     "region_root": region_root, "target_bed": target_bed,
                                     "source_cram": group["static"]["cram_path"],
                                     "cram_index": group["static"]["cram_index_path"]})
    else:
        for row in rows:
            sample, region = row["sample_id"], row["region"]
            if row["reference_build"] != checkpoint_manifest["reference_build"]:
                raise SystemExit(f"server benchmark reference build mismatch at {sample}/{region}")
            evaluation_items.append({"row": row, "sample": sample, "region": region,
                                     "region_root": run_root / "calls" / safe_name(sample) / safe_name(region),
                                     "source_cram": manifest_path(row, "cram_path"),
                                     "cram_index": manifest_path(row, "cram_index_path")})

    vcf_rows = []
    for item in evaluation_items:
        row = item["row"]
        sample = item["sample"]
        region = item["region"]
        source_cram = item["source_cram"]
        cram_index = item["cram_index"]
        region_root = item["region_root"]
        region_root.mkdir(parents=True, exist_ok=True)
        cram_link = region_root / "reads.cram"
        crai_link = region_root / "reads.cram.crai"
        cram_link.symlink_to(source_cram)
        crai_link.symlink_to(cram_index)
        bam = region_root / "reads.bam"
        samtools_command = [cfg["samtools"], "view", "-b", "-T", cfg["reference"], "-o", str(bam), str(cram_link)]
        if evaluation_unit == "region":
            samtools_command.append(region)
        run(samtools_command,
            log=region_root / "samtools.log")
        run([cfg["samtools"], "index", str(bam)], log=region_root / "samtools_index.log")
        for model_id, bundle_path, model_manifest, _ in model_bundles:
            model_dir = region_root / model_id
            model_dir.mkdir()
            gvcf = model_dir / f"{safe_name(sample)}.g.vcf.gz"
            command = [singularity, "exec", "--nv", "--bind", bind, cfg["parabricks_image"],
                       "pbrun", "deepvariant", "--ref", cfg["parabricks_reference"], "--in-bam", str(bam)]
            if evaluation_unit == "sample":
                command.extend(["--interval-file", str(item["target_bed"]), "--use-wes-model"])
            else:
                command.extend(["-L", region])
            if caller_settings["disable_small_model"]:
                command.append("--disable-small-model")
            command.extend(["--gvcf", "--out-variants", str(gvcf),
                            "--num-gpus", str(caller_settings["num_gpus"]),
                            "--num-streams-per-gpu", str(caller_settings["num_streams_per_gpu"])])
            if model_id != "stock":
                command.extend(["--pb-model-file", model_manifest["_engine_path"]])
            run(command, log=model_dir / "parabricks.log")
            variant_candidates = [p for p in model_dir.glob("*.vcf.gz") if p != gvcf and not p.name.endswith(".g.vcf.gz")]
            if len(variant_candidates) != 1:
                raise SystemExit(f"Parabricks did not emit exactly one query VCF for {model_id}/{sample}/{region}")
            query_vcf = model_dir / f"{safe_name(sample)}.vcf.gz"
            variant_candidates[0].replace(query_vcf)
            # Parabricks may have already written a tabix index for its query
            # VCF; force regeneration so the manifest always refers to a
            # freshly verified index instead of failing on an existing file.
            run([cfg["bcftools"], "index", "-f", "-t", str(query_vcf)],
                log=model_dir / "bcftools_index.log")
            vcf_rows.append({
                "model_id": model_id, "checkpoint_id": model_manifest["checkpoint_id"],
                "checkpoint_bundle": str(bundle_path), "checkpoint_sha256": model_manifest["payload_sha256"],
                "schema_hash": schema_hash, "round_id": str(model_manifest["round_id"]),
                "sample_id": sample, "region_id": region, "reference_build": row["reference_build"],
                "query_vcf": str(query_vcf), "query_vcf_index": str(Path(str(query_vcf) + ".tbi")),
                "calling_mode": "per_sample", "caller_settings_hash": caller_settings_hash,
            })
        # Once both model calls for this sample are indexed, the large BAM and
        # gVCFs are reproducible intermediates. Keep the final query VCFs for
        # hap.py, but remove these files so multi-sample WES evaluation fits on
        # scratch volumes with limited free space.
        bam.unlink(missing_ok=True)
        for suffix in (".bai", ".csi"):
            Path(str(bam) + suffix).unlink(missing_ok=True)
        for model_id, *_ in model_bundles:
            gvcf = region_root / model_id / f"{safe_name(sample)}.g.vcf.gz"
            gvcf.unlink(missing_ok=True)
            for suffix in (".tbi", ".csi"):
                Path(str(gvcf) + suffix).unlink(missing_ok=True)
    model_vcfs = artifact_root / "model_vcfs" / f"final_round_{args.round_id:04d}.csv"
    model_vcfs.parent.mkdir(parents=True, exist_ok=True)
    with model_vcfs.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(vcf_rows[0]))
        writer.writeheader()
        writer.writerows(vcf_rows)
    happy_output = output_root / "hap.py"
    hap_command = [cfg["happy_python"], str(Path(__file__).with_name("run_server_evaluation.py")),
                   "--benchmark-manifest", cfg["benchmark_manifest"], "--model-vcfs", str(model_vcfs),
                   "--split", args.split, "--reference", cfg["reference"], "--reference-fai", cfg["reference_fai"],
                   "--reference-build", checkpoint_manifest["reference_build"], "--sdf", cfg["sdf"],
                   "--output-root", str(happy_output), "--artifact-allowlist-root", str(artifact_root),
                   "--benchmark-input-allowlist-root", str(input_root), "--hap-executable", cfg["hap_executable"],
                   "--hap-version", "0.3.14", "--config-hash", args.config_hash,
                   "--silo-assignments", cfg["silo_assignments"], "--relatedness-audit", cfg["relatedness_audit"],
                   "--silo-diagnostics", cfg["silo_diagnostics"], "--python-executable", cfg["happy_python"]]
    hap_command.extend(["--config", cfg["federation_config"], "--required-models", *required_models,
                        "--evaluation-unit", evaluation_unit])
    eval_log = run_root / "hap.py_controller.log"
    run(hap_command, log=eval_log)
    model_ids = [entry[0] for entry in model_bundles]
    metric_files = [path for model_id in model_ids
                    for path in sorted((happy_output / model_id).glob("*/*/metrics/metrics.csv"))]
    expected_metric_count = len(evaluation_items) * len(model_ids)
    if (len(metric_files) != expected_metric_count
            or any(not path.is_file() or not path.stat().st_size for path in metric_files)):
        raise SystemExit("hap.py normalized metrics were not produced for every model/evaluation unit")
    metrics_path = happy_output / "normalized_metrics.csv"
    with metrics_path.open("x", newline="", encoding="utf-8") as combined:
        writer = None
        for metric_file in metric_files:
            with metric_file.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                if writer is None:
                    writer = csv.DictWriter(combined, fieldnames=reader.fieldnames)
                    writer.writeheader()
                writer.writerows(reader)
    print(json.dumps({"status": "completed", "split": args.split, "evaluation_unit": evaluation_unit, "model_id": args.model_id,
                      "models_evaluated": model_ids,
                      "round_id": args.round_id, "metrics_path": str(metrics_path),
                      "model_vcfs": str(model_vcfs), "output_root": str(happy_output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
