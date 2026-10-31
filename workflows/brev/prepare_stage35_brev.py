#!/usr/bin/env python3
"""Create private Brev stage-35 roots/configs and finalize staged inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")
OWNERS = (*SITES, "SERVER_EVAL")
CHECKPOINT_ID = "official_deepvariant_1.10.0_wes_stage35_seed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(destination) != sha256_file(source):
            raise SystemExit(f"refusing to replace existing different file: {destination}")
        return
    shutil.copy2(source, destination)
    destination.chmod(0o440)


def run(command: list[str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def initialize(repo: Path, private: Path) -> None:
    source_config = repo / "workflows/deepvariant_federated/config/federation.stage35.yaml"
    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    if config.get("training", {}).get("freeze_through") != "mixed10":
        raise SystemExit("stage-35 Brev E2E must match centralized WES freeze_through=mixed10")
    roots = {}
    for owner in OWNERS:
        root = private / "roots" / owner / "inputs"
        root.mkdir(parents=True, exist_ok=True)
        root.chmod(0o2750)
        roots[owner] = str(root)
    runtime = private / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "images").mkdir(exist_ok=True)
    (runtime / "bin").mkdir(exist_ok=True)
    server_input = Path(roots["SERVER_EVAL"])
    experiment = private / "experiments" / config["experiment"]["id"]
    config["evaluation"]["validation_manifest"] = str(server_input / "validation" / "validation_summary.json")
    config["evaluation"]["test_manifest"] = str(server_input / "manifests/server_eval_test.csv")
    config["storage"]["experiment_root"] = str(experiment)
    config["storage"]["scratch_root"] = str(private / "scratch" / config["experiment"]["id"])
    private_config = server_input / "config/federation.stage35.yaml"
    private_config.parent.mkdir(parents=True, exist_ok=True)
    if private_config.exists():
        # Re-running initialize must not silently reset evidence-backed gates.
        existing = yaml.safe_load(private_config.read_text(encoding="utf-8"))
        if existing.get("experiment", {}).get("id") != config["experiment"]["id"]:
            raise SystemExit(f"existing private config belongs to a different experiment: {private_config}")
        expected_paths = {
            "evaluation": {
                "validation_manifest": str(server_input / "validation" / "validation_summary.json"),
                "test_manifest": str(server_input / "manifests/server_eval_test.csv"),
            },
            "storage": {
                "experiment_root": str(experiment),
                "scratch_root": str(private / "scratch" / config["experiment"]["id"]),
            },
        }
        for section, values in expected_paths.items():
            if any(existing.get(section, {}).get(key) != value for key, value in values.items()):
                raise SystemExit(f"existing private config paths differ from this Brev root; use a new private root: {private_config}")
        # Refresh only the algorithm setting carried by the new source config.
        # Keep the private evidence-backed gate statuses and all private paths.
        if existing.get("training", {}).get("freeze_through") != config["training"]["freeze_through"]:
            existing.setdefault("training", {})["freeze_through"] = config["training"]["freeze_through"]
            temp_config = private_config.with_name(private_config.name + ".tmp")
            temp_config.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
            temp_config.chmod(0o440)
            os.replace(temp_config, private_config)
        config = existing
    else:
        private_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        private_config.chmod(0o440)

    roots_path = private / "storage_input_roots.json"
    if roots_path.exists():
        existing = json.loads(roots_path.read_text(encoding="utf-8"))
        if existing != roots:
            raise SystemExit(f"existing root map differs; inspect before replacing: {roots_path}")
    else:
        roots_path.write_text(json.dumps(roots, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        roots_path.chmod(0o600)
    runtime_map = runtime / "storage_input_roots.json"
    if runtime_map.exists() and json.loads(runtime_map.read_text(encoding="utf-8")) != roots:
        raise SystemExit(f"existing runtime root map differs from private root map: {runtime_map}")
    if not runtime_map.exists():
        shutil.copyfile(roots_path, runtime_map)
        runtime_map.chmod(0o440)

    # The checkpoint gate must be runnable before finalize creates the client
    # and evaluation runtime configs. Keep its exact-key contract in sync with
    # validate_global_checkpoint.py.
    server_ckpt = server_input / "checkpoints/wes_pretrained"
    server_ckpt.mkdir(parents=True, exist_ok=True)
    bootstrap_checkpoint = private / "bootstrap/wes_pretrained"
    if bootstrap_checkpoint.is_dir():
        for name in ("deepvariant.wes.ckpt.index", "deepvariant.wes.ckpt.data-00000-of-00001",
                     "model.example_info.json", "dv_config.py"):
            source = bootstrap_checkpoint / name
            if source.is_file():
                copy_file(source, server_ckpt / name)

    training_image = runtime / "images/deepvariant_1.10.0-gpu.tar"
    wrapper = runtime / "bin/singularity_wrapper"
    model_root = private / "experiments" / config["experiment"]["id"] / "server/global_models"
    checkpoint_runtime = server_input / "checkpoint_validation_runtime.stage35.yaml"
    checkpoint_runtime_data = {
        "input_allowlist_root": str(server_input),
        "runtime_allowlist_root": str(runtime),
        "model_root": str(model_root),
        "scratch_root": str(private / "scratch" / config["experiment"]["id"] / "checkpoint_validation"),
        "example_info": str(server_ckpt / "model.example_info.json"),
        "dv_config": str(server_ckpt / "dv_config.py"),
        "base_checkpoint_index": str(server_ckpt / "deepvariant.wes.ckpt.index"),
        "base_checkpoint_data": str(server_ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
        "training_image": str(training_image),
        "singularity": str(wrapper),
    }
    if checkpoint_runtime.exists():
        existing_runtime = yaml.safe_load(checkpoint_runtime.read_text(encoding="utf-8"))
        if existing_runtime != checkpoint_runtime_data:
            raise SystemExit(f"existing checkpoint runtime config differs: {checkpoint_runtime}")
    else:
        checkpoint_runtime.write_text(yaml.safe_dump(checkpoint_runtime_data, sort_keys=False), encoding="utf-8")
        checkpoint_runtime.chmod(0o440)
    print(json.dumps({"private_root": str(private), "storage_input_roots": str(roots_path),
                      "federation_config": str(private_config), "roots": roots}, indent=2, sort_keys=True))


def make_tls(input_root: Path) -> dict[str, str]:
    tls = input_root / "tls"
    tls.mkdir(parents=True, exist_ok=True)
    key, cert = tls / "server.key", tls / "server.crt"
    if not key.exists() or not cert.exists():
        temp = tls / "openssl-san.cnf"
        temp.write_text("[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
                        "[dn]\nCN=localhost\n[v3]\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n",
                        encoding="utf-8")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:3072", "-nodes",
                        "-keyout", str(key), "-out", str(cert), "-days", "365",
                        "-config", str(temp), "-extensions", "v3"], check=True)
        temp.unlink()
        key.chmod(0o600)
        cert.chmod(0o440)
    return {"root_certificate": str(cert), "server_certificate": str(cert),
            "server_private_key": str(key)}


def prepare_audits_and_validate(repo: Path, private: Path, stage_out: Path, audit: Path) -> None:
    scripts = repo / "workflows/deepvariant_federated/scripts"
    fed_config = private / "roots/SERVER_EVAL/inputs/config/federation.stage35.yaml"
    root_map_path = private / "storage_input_roots.json"
    roots = json.loads(root_map_path.read_text(encoding="utf-8"))
    server = Path(roots["SERVER_EVAL"]).resolve(strict=True)
    stage_out = stage_out.expanduser().resolve(strict=True)
    audit = audit.expanduser().resolve(strict=True)
    if not (stage_out / "staging_audit.json").is_file():
        raise SystemExit(f"staging audit is missing: {stage_out}")
    if not (server / "manifests/server_eval_test.csv").is_file():
        raise SystemExit("run build_1kgp_manifests.py before validating the staged manifest set")

    global_audit = server / "audits/stage35"
    global_audit.mkdir(parents=True, exist_ok=True)
    global_names = {
        "cohort_assignments.tsv": "cohort_assignments.tsv",
        "relatedness_audit.tsv": "relatedness_audit.tsv",
        "cohort_diagnostics.json": "cohort_diagnostics.json",
    }
    for source_name, destination_name in global_names.items():
        copy_file(audit / source_name, global_audit / destination_name)
    for path in global_audit.iterdir():
        path.chmod(0o440)
    global_audit.chmod(0o2750)

    client_samples = set()
    test_samples = set()
    for site in SITES:
        site_root = Path(roots[site]).resolve(strict=True)
        local_audit = site_root / "audits/stage35_site_local"
        if not local_audit.exists():
            run([sys.executable, str(scripts / "filter_site_cohort_audits.py"),
                 "--site-id", site, "--assignments", str(audit / "cohort_assignments.tsv"),
                 "--relatedness-audit", str(audit / "relatedness_audit.tsv"),
                 "--diagnostics", str(audit / "cohort_diagnostics.json"),
                 "--config", str(fed_config), "--output-dir", str(local_audit)])
        for path in local_audit.iterdir():
            path.chmod(0o440)
        local_audit.chmod(0o2750)
        for role in ("train", "validation"):
            manifest = site_root / f"manifests/{site}_{role}.csv"
            run([sys.executable, str(scripts / "validate_manifest.py"), str(manifest),
                 "--fai", str(site_root / "reference/GRCh38_full.fa.fai"), "--purpose", "client",
                 "--expected-site-id", site,
                 "--silo-assignments", str(local_audit / "cohort_assignments.site_local.tsv"),
                 "--relatedness-audit", str(local_audit / "relatedness_audit.site_local.tsv"),
                 "--silo-diagnostics", str(local_audit / "cohort_diagnostics.site_local.json"),
                 "--input-allowlist-root", str(site_root), "--reference-build", "GRCh38",
                 "--config", str(fed_config)])
            import csv
            with manifest.open(newline="", encoding="utf-8-sig") as stream:
                client_samples.update(row["sample_id"] for row in csv.DictReader(stream))
    server_manifest = server / "manifests/server_eval_test.csv"
    run([sys.executable, str(scripts / "validate_manifest.py"), str(server_manifest),
         "--fai", str(server / "reference/GRCh38_full.fa.fai"), "--purpose", "server",
         "--silo-assignments", str(global_audit / "cohort_assignments.tsv"),
         "--relatedness-audit", str(global_audit / "relatedness_audit.tsv"),
         "--silo-diagnostics", str(global_audit / "cohort_diagnostics.json"),
         "--input-allowlist-root", str(server), "--reference-build", "GRCh38",
         "--config", str(fed_config)])
    import csv
    with server_manifest.open(newline="", encoding="utf-8-sig") as stream:
        test_samples = {row["sample_id"] for row in csv.DictReader(stream)}
    overlap = sorted(client_samples & test_samples)
    if overlap:
        raise SystemExit(f"locked test samples appear in client manifests: {overlap}")
    if len(test_samples) != 5:
        raise SystemExit(f"expected five locked-test sample IDs, found {len(test_samples)}")
    print(json.dumps({"status": "manifests_validated", "client_manifest_count": 10,
                      "locked_test_manifest_count": 1, "client_sample_count": len(client_samples),
                      "test_sample_count": len(test_samples), "test_absent_from_clients": True,
                      "family_audit_status": "NOT_AUDITED"}, indent=2, sort_keys=True))


def finalize(repo: Path, private: Path, stage_out: Path, audit: Path,
             checkpoint_source: Path, schema_source: Path) -> None:
    fed_scripts = repo / "workflows/deepvariant_federated/scripts"
    private_config = private / "roots/SERVER_EVAL/inputs/config/federation.stage35.yaml"
    config = yaml.safe_load(private_config.read_text(encoding="utf-8"))
    if config["checkpoint"]["gate_status"] != "validated" or config["training"]["fedprox_hook_status"] != "validated":
        raise SystemExit("run the evidence-backed checkpoint and FedProx validations/promotions before finalize")

    root_map = json.loads((private / "storage_input_roots.json").read_text(encoding="utf-8"))
    inputs = {owner: Path(value).resolve(strict=True) for owner, value in root_map.items()}
    runtime = (private / "runtime").resolve(strict=True)
    image_dir = runtime / "images"
    image_paths = {
        "training": image_dir / "deepvariant_1.10.0-gpu.tar",
        "make_examples": image_dir / "pb_train_4.3.2-1.tar",
        "parabricks": image_dir / "parabricks_4.7.1-1.tar",
        "tensorrt": image_dir / "tensorrt_10.14.tar",
    }
    for label, path in image_paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"runtime Docker archive is missing: {label}: {path}")
    wrapper = runtime / "bin/singularity_wrapper"
    required_runtime_files = (wrapper, runtime / "bin/samtools", runtime / "bin/bcftools",
                             runtime / "bin/trtexec", runtime / "dv_shuffle/bin/python",
                             runtime / "dv_onnx/bin/python", runtime / "happy_eval/bin/python",
                             runtime / "bin/hap.py", runtime / "happy_hap/bin/hap.py",
                             runtime / "happy_hap/bin/rtg",
                             runtime / "deepvariant/r1.10/shuffle_tfrecords_beam.py")
    for path in required_runtime_files:
        if not path.is_file():
            raise SystemExit(f"runtime prerequisite is missing: {path}")

    server = inputs["SERVER_EVAL"]
    stage_out = stage_out.expanduser().resolve(strict=True)
    audit = audit.expanduser().resolve(strict=True)
    global_audit = server / "audits/stage35"
    global_audit.mkdir(parents=True, exist_ok=True)
    for name in ("cohort_assignments.tsv", "relatedness_audit.tsv", "cohort_diagnostics.json"):
        copy_file(audit / name, global_audit / name)
    global_manifest = server / "manifests/server_eval_test.csv"
    if not global_manifest.is_file():
        raise SystemExit(f"locked test manifest missing; run build_1kgp_manifests.py first: {global_manifest}")
    if not (stage_out / "staging_audit.json").is_file():
        raise SystemExit(f"stage inventory audit is missing: {stage_out}")

    for site in SITES:
        site_root = inputs[site]
        if not (site_root / f"manifests/{site}_train.csv").is_file() or not (site_root / f"manifests/{site}_validation.csv").is_file():
            raise SystemExit(f"build the ten site manifests before finalize; missing {site} manifests")
        local_audit = site_root / "audits/stage35_site_local"
        if not local_audit.exists():
            run([sys.executable, str(fed_scripts / "filter_site_cohort_audits.py"),
                 "--site-id", site, "--assignments", str(audit / "cohort_assignments.tsv"),
                 "--relatedness-audit", str(audit / "relatedness_audit.tsv"),
                 "--diagnostics", str(audit / "cohort_diagnostics.json"),
                 "--config", str(private_config), "--output-dir", str(local_audit)])
        for path in local_audit.iterdir():
            path.chmod(0o440)
        local_audit.chmod(0o2750)

    server_ckpt = server / "checkpoints/wes_pretrained"
    server_ckpt.mkdir(parents=True, exist_ok=True)
    for name in ("deepvariant.wes.ckpt.index", "deepvariant.wes.ckpt.data-00000-of-00001",
                 "model.example_info.json", "dv_config.py"):
        source_dir = checkpoint_source.expanduser().resolve(strict=True)
        source = source_dir / name
        if not source.is_file():
            raise SystemExit(f"missing initial WES checkpoint input: {source}")
        copy_file(source, server_ckpt / name)
    schema_source = schema_source.expanduser().resolve(strict=True)
    schema = json.loads(schema_source.read_text(encoding="utf-8"))
    if schema.get("compatibility_gate", {}).get("status") != "passed":
        raise SystemExit("checkpoint schema must have evidence-backed passed gate")
    server_schema = server_ckpt / "federated_schema.json"
    copy_file(schema_source, server_schema)
    actual_training_archive_sha = sha256_file(image_paths["training"])
    if schema.get("container_image_digest") != f"sha256:{actual_training_archive_sha}":
        raise SystemExit("checkpoint schema digest differs from the Brev DeepVariant Docker archive")

    # The seed bundle binds the official TensorFlow WES seed to this exact
    # Brev experiment config and the same tensor schema used by all clients.
    provenance = server_ckpt / "seed_provenance.json"
    if not provenance.exists():
        run([sys.executable, str(fed_scripts / "make_initial_checkpoint_provenance.py"),
             "--config", str(private_config), "--checkpoint-id", CHECKPOINT_ID,
             "--output", str(provenance)])
    stock_bundle = server_ckpt / "stock.bundle"
    if not stock_bundle.exists():
        run([str(wrapper), "exec", "--bind", f"{repo}:{repo},{private}:{private}",
             str(image_paths["training"]), "python3", str(fed_scripts / "export_checkpoint_bundle.py"),
             "--checkpoint-prefix", str(server_ckpt / "deepvariant.wes.ckpt"),
             "--schema", str(server_schema), "--provenance", str(provenance),
             "--output", str(stock_bundle), "--input-allowlist-root", str(server),
             "--checkpoint-allowlist-root", str(server), "--metadata-allowlist-root", str(server),
             "--output-allowlist-root", str(server)])

    for site in SITES:
        site_ckpt = inputs[site] / "checkpoints/wes_pretrained"
        site_ckpt.mkdir(parents=True, exist_ok=True)
        for name in ("deepvariant.wes.ckpt.index", "deepvariant.wes.ckpt.data-00000-of-00001",
                     "model.example_info.json", "dv_config.py", "federated_schema.json"):
            copy_file(server_ckpt / name, site_ckpt / name)
        # All immutable input files are read-only after checksumming.
        for path in site_ckpt.iterdir():
            path.chmod(0o440)

    # Runtime files are generated by setup_stage35_runtime.sh. This private
    # config is created only after manifest roots and runtime images exist.
    for site in SITES:
        site_root = inputs[site]
        site_ckpt = site_root / "checkpoints/wes_pretrained"
        site_exp = private / "experiments" / config["experiment"]["id"]
        runtime_cfg = {
            "site_id": site,
            "federation_config": str(private_config),
            "workflow_entrypoint": str(repo / "workflows/deepvariant_federated/dv_federated_pipeline.nf"),
            "nextflow_profile": "local", "nextflow_threads": 2,
            "allow_unisolated_brev_e2e": True,
            "input_allowlist_root": str(site_root), "runtime_allowlist_root": str(runtime),
            "storage_input_roots_file": str(runtime / "storage_input_roots.json"),
            "experiment_root": str(site_exp),
            "output_allowlist_root": str(site_exp / "sites" / site),
            "shared_checkpoint_root": str(private / "shared-global-models" / site),
            "train_manifest": str(site_root / f"manifests/{site}_train.csv"),
            "validation_manifest": str(site_root / f"manifests/{site}_validation.csv"),
            "skip_tfrecord_shuffle": True,
            "reuse_train_examples_dir": (
                str(site_root / "prepared_train_examples")
                if (site_root / "prepared_train_examples").is_dir() else None
            ),
            "reuse_validation_examples_dir": (
                str(site_root / "prepared_validation_examples")
                if (site_root / "prepared_validation_examples").is_dir() else None
            ),
            "reference": str(site_root / "reference/GRCh38_full.fa"),
            "parabricks_reference": str(site_root / "reference/GRCh38_pb.fa"),
            "reference_fai": str(site_root / "reference/GRCh38_full.fa.fai"),
            "example_info": str(site_ckpt / "model.example_info.json"),
            "dv_config": str(site_ckpt / "dv_config.py"),
            "base_checkpoint_index": str(site_ckpt / "deepvariant.wes.ckpt.index"),
            "base_checkpoint_data": str(site_ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
            "checkpoint_schema": str(site_ckpt / "federated_schema.json"),
            "silo_assignments": str(site_root / "audits/stage35_site_local/cohort_assignments.site_local.tsv"),
            "relatedness_audit": str(site_root / "audits/stage35_site_local/relatedness_audit.site_local.tsv"),
            "silo_diagnostics": str(site_root / "audits/stage35_site_local/cohort_diagnostics.site_local.json"),
            "runtime": {
                "make_examples_image": str(image_paths["make_examples"]),
                "training_image": str(image_paths["training"]),
                "samtools_executable": str(runtime / "bin/samtools"),
                "singularity_executable": str(wrapper),
                "shuffle_python": str(runtime / "dv_shuffle/bin/python"),
                "shuffle_script": str(runtime / "deepvariant/r1.10/shuffle_tfrecords_beam.py"),
            },
        }
        path = private / "site-configs" / f"{site}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(runtime_cfg, sort_keys=False), encoding="utf-8")
        path.chmod(0o600)

    server_runtime = runtime / "images"
    val_runtime = server / "checkpoint_validation_runtime.stage35.yaml"
    model_root = private / "experiments" / config["experiment"]["id"] / "server/global_models"
    server_out = private / "experiments" / config["experiment"]["id"] / "server"
    server_scratch = private / "scratch" / config["experiment"]["id"]
    val_data = {"input_allowlist_root": str(server), "runtime_allowlist_root": str(runtime),
                "model_root": str(model_root), "scratch_root": str(server_scratch / "checkpoint_validation"),
                "example_info": str(server_ckpt / "model.example_info.json"),
                "dv_config": str(server_ckpt / "dv_config.py"),
                "base_checkpoint_index": str(server_ckpt / "deepvariant.wes.ckpt.index"),
                "base_checkpoint_data": str(server_ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
                "training_image": str(image_paths["training"]), "singularity": str(wrapper)}
    val_runtime_text = yaml.safe_dump(val_data, sort_keys=False)
    if val_runtime.exists():
        existing_val_data = yaml.safe_load(val_runtime.read_text(encoding="utf-8"))
        if existing_val_data != val_data:
            raise SystemExit(f"existing checkpoint runtime config differs: {val_runtime}")
    else:
        val_runtime.write_text(val_runtime_text, encoding="utf-8")
        val_runtime.chmod(0o440)

    evaluation_runtime = server / "evaluation_runtime.stage35.yaml"
    eval_cfg = {
        "input_allowlist_root": str(server),
        # The evaluator reads the final federated bundle from server/global_models
        # and writes results under server/artifacts/evaluation. Allow both under
        # the central server root while keeping the output path itself fixed.
        "artifact_allowlist_root": str(server_out),
        "runtime_allowlist_root": str(runtime),
        "output_root": str(server_out / "artifacts/evaluation"),
        "models_to_evaluate": ["stock", "federated_final"],
        "evaluation_unit": "sample",
        "federation_config": str(private_config),
        "benchmark_manifest": str(global_manifest), "reference_build": "GRCh38",
        "reference": str(server / "reference/GRCh38_full.fa"),
        "parabricks_reference": str(server / "reference/GRCh38_pb.fa"),
        "reference_fai": str(server / "reference/GRCh38_full.fa.fai"),
        "sdf": str(server / "reference/GRCh38_full.sdf"),
        "example_info": str(server_ckpt / "model.example_info.json"),
        "checkpoint_schema": str(server_schema), "stock_bundle": str(stock_bundle),
        "base_checkpoint_index": str(server_ckpt / "deepvariant.wes.ckpt.index"),
        "base_checkpoint_data": str(server_ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
        "silo_assignments": str(global_audit / "cohort_assignments.tsv"),
        "relatedness_audit": str(global_audit / "relatedness_audit.tsv"),
        "silo_diagnostics": str(global_audit / "cohort_diagnostics.json"),
        "samtools": str(runtime / "bin/samtools"), "bcftools": str(runtime / "bin/bcftools"),
        "singularity": str(wrapper), "training_image": str(image_paths["training"]),
        "parabricks_image": str(image_paths["parabricks"]), "tensorrt_image": str(image_paths["tensorrt"]),
        "onnx_python": str(runtime / "dv_onnx/bin/python"),
        "happy_python": str(runtime / "happy_eval/bin/python"),
        "hap_executable": str(runtime / "bin/hap.py"),
        "trtexec": str(runtime / "bin/trtexec"),
        "caller_settings": {"disable_small_model": True, "num_gpus": 1, "num_streams_per_gpu": 1},
    }
    # `stage35_inputs` copies the centralized references. RTG's SDF is built
    # once by setup_stage35_runtime.sh and copied into the server input root.
    bootstrap_sdf = private / "bootstrap/reference/GRCh38_full.sdf"
    if bootstrap_sdf.is_dir():
        sdf_path = server / "reference/GRCh38_full.sdf"
        if not sdf_path.exists():
            shutil.copytree(bootstrap_sdf, sdf_path)
    if not Path(eval_cfg["sdf"]).is_dir():
        raise SystemExit(f"RTG reference template is missing: {eval_cfg['sdf']}")
    evaluation_runtime_text = yaml.safe_dump(eval_cfg, sort_keys=False)
    if evaluation_runtime.exists():
        existing_eval_cfg = yaml.safe_load(evaluation_runtime.read_text(encoding="utf-8"))
        if existing_eval_cfg != eval_cfg:
            raise SystemExit(f"existing evaluation runtime config differs: {evaluation_runtime}")
    else:
        evaluation_runtime.write_text(evaluation_runtime_text, encoding="utf-8")
        evaluation_runtime.chmod(0o440)

    roots = json.loads((private / "storage_input_roots.json").read_text(encoding="utf-8"))
    proxy_map = server / "audits/stage35/trusted_flower_proxy_site_map.json"
    if proxy_map.exists():
        if proxy_map.read_text(encoding="utf-8") != "{}\n":
            raise SystemExit(f"existing Brev proxy map differs from the untrusted single-host policy: {proxy_map}")
    else:
        proxy_map.write_text("{}\n", encoding="utf-8")
        proxy_map.chmod(0o440)
    tls = make_tls(server)
    repo_root = str(repo)
    private_root = str(private)
    validation_cmd = [str(wrapper), "exec", "--nv", "--bind", f"{repo_root}:{repo_root},{private_root}:{private_root}",
                      str(image_paths["training"]), "python3",
                      str(fed_scripts / "validate_global_checkpoint.py"), "--runtime-config", str(val_runtime)]
    evaluation_cmd = [str(runtime / "happy_eval/bin/python"), str(fed_scripts / "infer_global_checkpoint.py"),
                      "--runtime-config", str(evaluation_runtime)]
    server_config = {
        "federation_config": str(private_config), "checkpoint_schema": str(server_schema),
        "initial_bundle": str(stock_bundle), "model_root": str(model_root),
        "server_output_allowlist_root": str(server_out), "proxy_site_allowlist": str(proxy_map),
        "checkpoint_validation_command": validation_cmd, "final_evaluation_command": evaluation_cmd,
        "server_address": "127.0.0.1:8080", "input_allowlist_root": str(server),
        "allow_untrusted_site_claims": True, "tls": tls,
    }
    server_config_path = private / "server-config/server.stage35.json"
    server_config_path.parent.mkdir(parents=True, exist_ok=True)
    server_config_path.write_text(json.dumps(server_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    server_config_path.chmod(0o600)
    for path in (model_root, server_out, server_scratch):
        path.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"status": "prepared", "server_config": str(server_config_path),
                      "site_config_dir": str(private / "site-configs"),
                      "server_test_manifest": str(global_manifest),
                      "site_config_count": len(SITES), "privacy": "single host; NOT isolated"}, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("initialize", "audit", "finalize"))
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--private-root", required=True, type=Path)
    ap.add_argument("--stage-out", type=Path)
    ap.add_argument("--audit-dir", type=Path)
    ap.add_argument("--checkpoint-source", type=Path)
    ap.add_argument("--schema", type=Path)
    args = ap.parse_args()
    repo = args.repo.expanduser().resolve(strict=True)
    private = args.private_root.expanduser().resolve(strict=False)
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    if args.phase == "initialize":
        initialize(repo, private)
        return 0
    if args.phase == "audit":
        if args.stage_out is None or args.audit_dir is None:
            ap.error("audit requires --stage-out and --audit-dir")
        prepare_audits_and_validate(repo, private, args.stage_out, args.audit_dir)
        return 0
    required = (args.stage_out, args.audit_dir, args.checkpoint_source, args.schema)
    if any(value is None for value in required):
        ap.error("finalize requires --stage-out, --audit-dir, --checkpoint-source, and --schema")
    finalize(repo, private, args.stage_out, args.audit_dir, args.checkpoint_source, args.schema)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
