#!/usr/bin/env python3
"""Run checkpoint tensor round-trip and DeepVariant restore/inference smokes.

This runs on the server controller and invokes the pinned DeepVariant container.
It can validate an uncommitted candidate bundle; the result is evidence only.
Use promote_checkpoint_gate.py after review to mark the initial bundle usable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
from datetime import datetime, timezone

import numpy as np
import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def run(command: list[str], log_path: Path) -> subprocess.CompletedProcess:
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                check=False, text=True)
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise SystemExit(f"checkpoint validation command failed ({result.returncode}):\n{tail}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--evidence-output", type=Path)
    parser.add_argument("--inside-container", action="store_true",
                        help="run exporter and inference directly in the already-started pinned image")
    args = parser.parse_args()
    runtime_path = args.runtime_config.expanduser().resolve(strict=True)
    cfg = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    required = {
        "input_allowlist_root", "runtime_allowlist_root", "model_root", "scratch_root",
        "example_info", "dv_config", "base_checkpoint_index", "base_checkpoint_data", "training_image",
        "singularity",
    }
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise SystemExit(f"checkpoint validation runtime keys must be exactly {sorted(required)}")
    input_root = Path(cfg["input_allowlist_root"]).expanduser().resolve(strict=True)
    runtime_root = Path(cfg["runtime_allowlist_root"]).expanduser().resolve(strict=True)
    model_root = Path(cfg["model_root"]).expanduser().resolve(strict=True)
    scratch_root = Path(cfg["scratch_root"]).expanduser().resolve(strict=False)
    scratch_root.mkdir(parents=True, exist_ok=True)
    bundle = args.candidate_bundle.expanduser().resolve(strict=True)
    schema_path = args.schema.expanduser().resolve(strict=True)
    if not (within(bundle, model_root) or within(bundle, input_root)):
        raise SystemExit("candidate checkpoint bundle escapes server model/input storage")
    if not within(schema_path, input_root):
        raise SystemExit("checkpoint schema escapes server input storage")
    inputs = {}
    for name in ("example_info", "dv_config", "base_checkpoint_index", "base_checkpoint_data"):
        path = Path(cfg[name]).expanduser().resolve(strict=True)
        if not within(path, input_root):
            raise SystemExit(f"{name} escapes the server input allowlist")
        inputs[name] = path
    runtime_files = {}
    for name in ("training_image", "singularity"):
        path = Path(cfg[name]).expanduser().resolve(strict=True)
        if not within(path, runtime_root) or not path.is_file():
            raise SystemExit(f"{name} is missing or escapes the server runtime allowlist")
        runtime_files[name] = path

    actual_image_digest = f"sha256:{sha256(runtime_files['training_image'])}"

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if manifest.get("bundle_type") != "global_checkpoint" or manifest.get("status") not in {"candidate", "validated"}:
        raise SystemExit("validator accepts only global checkpoint candidates or committed checkpoints")
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    schema_hash = hashlib.sha256(json.dumps(material, sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
    if schema.get("schema_hash") != schema_hash or manifest.get("schema_hash") != schema_hash:
        raise SystemExit("candidate bundle and checkpoint schema hashes differ")
    if schema.get("container_image_digest") != actual_image_digest:
        raise SystemExit("checkpoint schema container digest does not match the pinned DeepVariant image")
    if schema.get("dv_config_sha256") != sha256(inputs["dv_config"]):
        raise SystemExit("checkpoint schema dv_config.py hash does not match the staged config")
    if schema.get("example_info_sha256") != sha256(inputs["example_info"]):
        raise SystemExit("checkpoint schema example_info.json hash does not match the staged file")
    actual_checkpoint_files = [
        {"name": path.name, "sha256": sha256(path)}
        for path in sorted((inputs["base_checkpoint_index"], inputs["base_checkpoint_data"]),
                           key=lambda value: value.name)
    ]
    if schema.get("initial_checkpoint_files") != actual_checkpoint_files:
        raise SystemExit("checkpoint schema base TensorFlow checkpoint files do not match staged bytes")
    if (manifest.get("deepvariant_version") != schema.get("deepvariant_version")
            or manifest.get("container_image_digest") != actual_image_digest
            or manifest.get("dv_config_sha256") != schema.get("dv_config_sha256")
            or manifest.get("example_info_sha256") != schema.get("example_info_sha256")
            or manifest.get("initial_checkpoint_files") != actual_checkpoint_files):
        raise SystemExit("candidate provenance differs from the staged model runtime or configuration")
    payload = (bundle / manifest.get("payload_file", "")).resolve(strict=True)
    if not within(payload, bundle) or sha256(payload) != manifest.get("payload_sha256"):
        raise SystemExit("candidate checkpoint payload is missing, escaped, or checksum-invalid")
    declared = schema.get("variables", [])
    bundled = manifest.get("variables", [])
    signature = lambda items: [(x.get("name"), x.get("model_variable_name"), x.get("shape"),
                               x.get("dtype"), x.get("variable_class"),
                               x.get("paired_trainable_name")) for x in items]
    if signature(declared) != signature(bundled):
        raise SystemExit("candidate tensor schema or ordering differs from checkpoint schema")
    archive = np.load(payload, allow_pickle=False)
    if set(archive.files) != {item.get("payload_key") for item in bundled}:
        raise SystemExit("candidate payload tensors differ from the complete declared schema")
    for item in bundled:
        array = np.asarray(archive[item["payload_key"]])
        if (list(array.shape) != item["shape"] or str(array.dtype) != item["dtype"]
                or array.dtype.kind != "f" or not np.isfinite(array).all()):
            raise SystemExit(f"candidate tensor is incompatible or non-finite: {item['name']}")
        expected_digest = manifest.get("tensor_sha256", {}).get(item["name"])
        actual_digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
        if expected_digest != actual_digest:
            raise SystemExit(f"candidate tensor checksum mismatch: {item['name']}")

    resolved_script = Path(__file__).resolve()
    mounted_project_root = resolved_script.parents[1]
    if mounted_project_root == Path("/workspace") and (mounted_project_root / "flower_app").is_dir():
        project_root = mounted_project_root
    else:
        project_root = resolved_script.parents[3]
    exporter = Path(__file__).with_name("export_global_model.py").resolve(strict=True)
    # Cannon scratch can be backed by a shared filesystem where directory
    # entries may remain visible briefly after the container process exits.
    # A cleanup race must not discard completed validation evidence. Keep
    # cleanup best-effort, and report the path if the temporary files remain.
    work_path: Path | None = None
    with tempfile.TemporaryDirectory(
        prefix="dv-checkpoint-gate-", dir=scratch_root, ignore_cleanup_errors=True
    ) as name:
        work = Path(name).resolve(strict=True)
        work_path = work
        train_zip = work / "train.zip"
        saved_model = work / "saved_model"
        source_root = work / "deepvariant_source"
        roundtrip_npz = work / "roundtrip.npz"
        bind_paths = (project_root, input_root, runtime_root, model_root, work)
        bind = ",".join(f"{path}:{path}" for path in bind_paths)
        singularity = str(runtime_files["singularity"])
        image = str(runtime_files["training_image"])
        if args.inside_container:
            shutil.copyfile("/opt/deepvariant/bin/train.zip", train_zip)
            export_command = [sys.executable, str(exporter)]
        else:
            with train_zip.open("wb") as stream:
                result = subprocess.run(
                    [singularity, "exec", "--bind", bind, image,
                     "cat", "/opt/deepvariant/bin/train.zip"],
                    stdout=stream, stderr=subprocess.PIPE, check=False,
                )
            if result.returncode or not train_zip.is_file() or not train_zip.stat().st_size:
                raise SystemExit("could not extract train.zip from the pinned DeepVariant image: "
                                 + result.stderr.decode(errors="replace")[-2000:])
            export_command = [singularity, "exec", "--nv", "--bind", bind, image,
                              "python3", str(exporter)]
        export_command.extend([
            "--bundle", str(bundle), "--schema", str(schema_path),
            "--example-info", str(inputs["example_info"]),
            "--base-checkpoint-prefix", str(inputs["base_checkpoint_index"]).removesuffix(".index"),
            "--train-zip", str(train_zip), "--source-root", str(source_root),
            "--output", str(saved_model), "--roundtrip-output-npz", str(roundtrip_npz),
        ])
        if manifest.get("status") == "candidate":
            export_command.append("--allow-candidate")
        run(export_command, work / "restore.log")

        roundtrip = np.load(roundtrip_npz, allow_pickle=False)
        if set(roundtrip.files) != set(archive.files):
            raise SystemExit("DeepVariant reconstruction emitted a different tensor key set")
        for key in archive.files:
            if not np.array_equal(np.asarray(archive[key]), np.asarray(roundtrip[key])):
                raise SystemExit(f"TensorFlow model reconstruction did not round-trip tensor {key}")

        smoke_script = work / "savedmodel_smoke.py"
        smoke_script.write_text(
            """import hashlib, json, sys
import numpy as np
import tensorflow as tf
model_path, info_path = sys.argv[1:]
info = json.load(open(info_path, encoding='utf-8'))
signature_name = 'serving_default'
first = tf.saved_model.load(model_path)
signature = first.signatures[signature_name]
_, kwargs = signature.structured_input_signature
if len(kwargs) != 1: raise SystemExit('expected one DeepVariant model input')
input_name, spec = next(iter(kwargs.items()))
shape = [2] + list(info['shape'])
values = tf.random.stateless_uniform(shape, seed=[17, 23], minval=0.0, maxval=255.0, dtype=tf.float32)
out1 = signature(**{input_name: values})
second = tf.saved_model.load(model_path)
out2 = second.signatures[signature_name](**{input_name: values})
if set(out1) != set(out2): raise SystemExit('reloaded SavedModel output set differs')
checks = {}
for key in sorted(out1):
  a = np.asarray(out1[key].numpy()); b = np.asarray(out2[key].numpy())
  if a.shape[0] != 2 or not np.isfinite(a).all(): raise SystemExit('invalid DeepVariant inference output')
  np.testing.assert_array_equal(a, b)
  checks[key] = {'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}
print(json.dumps({'input_name': input_name, 'input_shape': spec.shape.as_list(), 'outputs': checks}, sort_keys=True))
""",
            encoding="utf-8",
        )
        smoke_command = ([sys.executable, str(smoke_script), str(saved_model), str(inputs["example_info"])]
                         if args.inside_container else
                         [singularity, "exec", "--nv", "--bind", bind, image,
                          "python3", str(smoke_script), str(saved_model), str(inputs["example_info"])])
        smoke = run(smoke_command, work / "inference.log")
        smoke_record = json.loads((work / "inference.log").read_text(encoding="utf-8").strip().splitlines()[-1])

        proof_time = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        evidence = {
            "status": "passed", "validated_at": proof_time,
            "schema_hash": schema_hash,
            "checkpoint_id": manifest.get("model_id") or manifest.get("checkpoint_id"),
            "payload_sha256": manifest["payload_sha256"],
            "training_image_sha256": sha256(runtime_files["training_image"]),
            "dv_config_sha256": sha256(inputs["dv_config"]),
            "base_checkpoint_index_sha256": sha256(inputs["base_checkpoint_index"]),
            "base_checkpoint_data_sha256": sha256(inputs["base_checkpoint_data"]),
            "round_trip": {"status": "passed", "evidence_sha256": sha256_json({
                "schema_hash": schema_hash, "payload_sha256": manifest["payload_sha256"],
                "tensor_hashes": manifest["tensor_sha256"], "roundtrip_equal": True,
            })},
            "restore_smoke": {"status": "passed", "evidence_sha256": sha256_json({
                "model_id": manifest.get("model_id") or manifest.get("checkpoint_id"),
                "schema_hash": schema_hash,
                "base_checkpoint_index_sha256": sha256(inputs["base_checkpoint_index"]),
                "base_checkpoint_data_sha256": sha256(inputs["base_checkpoint_data"]),
                "dv_config_sha256": sha256(inputs["dv_config"]),
                "training_image_sha256": sha256(runtime_files["training_image"]),
                "exporter_exit_status": 0,
            })},
            "inference_smoke": {"status": "passed", "evidence_sha256": sha256_json({
                "savedmodel_smoke": smoke_record, "inference_log_sha256": sha256(work / "inference.log"),
            })},
        }

    if work_path is not None and work_path.exists():
        print(
            f"WARNING: checkpoint checks completed, but temporary files remain at {work_path}; "
            "remove them after confirming the evidence record was written.",
            file=sys.stderr,
        )

    evidence_path = args.evidence_output.expanduser().resolve(strict=False) if args.evidence_output else (
        scratch_root / "checkpoint_gate_evidence" / f"{manifest.get('checkpoint_id', 'candidate')}-{manifest['payload_sha256'][:16]}.json"
    )
    if not within(evidence_path, scratch_root):
        raise SystemExit("checkpoint evidence output escapes scratch storage")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    if evidence_path.exists():
        existing = json.loads(evidence_path.read_text(encoding="utf-8"))
        proofs = ("round_trip", "restore_smoke", "inference_smoke")
        bindings = ("schema_hash", "checkpoint_id", "payload_sha256", "training_image_sha256",
                    "dv_config_sha256", "base_checkpoint_index_sha256", "base_checkpoint_data_sha256")
        if (any(existing.get(name) != evidence.get(name) for name in proofs)
                or any(existing.get(name) != evidence.get(name) for name in bindings)):
            raise SystemExit("immutable checkpoint evidence path conflicts with new evidence")
        evidence = existing
    else:
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    evidence["evidence_path"] = str(evidence_path)
    print(json.dumps(evidence, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
