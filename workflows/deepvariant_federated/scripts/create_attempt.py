#!/usr/bin/env python3
"""Create a fresh immutable site/round/attempt directory after path checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.rounds import create_attempt
from federated_variant_calling.deepvariant_federated.proximal import validate_mu
from federated_variant_calling.schemas import ContractError, path_is_within


def fingerprint(path: Path, allowed_root: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    if not path.is_dir():
        raise ContractError(f"request input is not a regular file or directory: {path}")
    files = sorted(path.rglob("*"))
    for child in files:
        resolved = child.resolve(strict=False)
        if not path_is_within(resolved, allowed_root):
            raise ContractError(f"input tree contains a symlink/path escape: {child}")
        if child.is_file():
            digest.update(child.relative_to(path).as_posix().encode())
            digest.update(b"\0")
            with child.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def validate_role_disjointness(manifest_inputs: list[tuple[str, Path]]) -> None:
    seen_rows = set()
    individuals: dict[str, set[str]] = {}
    families: dict[str, set[str]] = {}
    found_train = False
    for role, path in manifest_inputs:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            for line_no, row in enumerate(reader, 2):
                split = (row.get("split") or "").strip()
                expected = "train" if role == "train_manifest" else "validation"
                if split != expected:
                    raise ContractError(f"{role} contains unexpected split {split!r} at {path}:{line_no}")
                found_train |= split == "train"
                sample, individual = (row.get("sample_id") or "").strip(), (row.get("individual_id") or "").strip()
                region = (row.get("region") or "").strip()
                if not sample or not individual or not region:
                    raise ContractError(f"missing sample/individual/region at {path}:{line_no}")
                duplicate_key = (sample, region, split)
                if duplicate_key in seen_rows:
                    raise ContractError(f"duplicate sample-region-split across client manifests: {duplicate_key}")
                seen_rows.add(duplicate_key)
                individuals.setdefault(individual, set()).add(split)
                family = (row.get("family_id") or "").strip()
                if family not in {"", "NA", "."}:
                    families.setdefault(family, set()).add(split)
    if not found_train:
        raise ContractError("site request must contain at least one train manifest row")
    if any(len(splits) > 1 for splits in individuals.values()):
        raise ContractError("an individual is present in both client train and validation manifests")
    if any(len(splits) > 1 for splits in families.values()):
        raise ContractError("a family is present in both client train and validation manifests")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-root", required=True, type=Path)
    ap.add_argument("--site-id", required=True)
    ap.add_argument("--round-id", required=True, type=int)
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--site-allowlist-root", required=True, type=Path)
    ap.add_argument("--input-allowlist-root", required=True, type=Path)
    ap.add_argument("--shared-checkpoint-root", required=True, type=Path)
    ap.add_argument("--reference-fai", required=True, type=Path)
    ap.add_argument("--reference-build", required=True)
    ap.add_argument("--silo-assignments", required=True, type=Path)
    ap.add_argument("--relatedness-audit", required=True, type=Path)
    ap.add_argument("--silo-diagnostics", required=True, type=Path)
    ap.add_argument("--request", required=True, type=Path, help="local controller JSON; never sent in Flower messages")
    args = ap.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if request.get("site_id", args.site_id) != args.site_id:
        raise ContractError("request site_id does not match the site-local controller identity")
    for key in ("experiment_id", "config_hash", "round_start_checkpoint_id", "mu",
                "local_epochs", "optimizer", "learning_rate"):
        if key not in request:
            raise SystemExit(f"request is missing required field: {key}")
    config_hash = request["config_hash"]
    if not isinstance(config_hash, str) or len(config_hash) != 64 or any(ch not in "0123456789abcdef" for ch in config_hash):
        raise SystemExit("request.config_hash must be a lowercase SHA-256 digest")
    if not isinstance(request["experiment_id"], str) or not request["experiment_id"].strip():
        raise SystemExit("request.experiment_id must be a non-empty string")
    if not isinstance(request["round_start_checkpoint_id"], str) or not request["round_start_checkpoint_id"].strip():
        raise SystemExit("request.round_start_checkpoint_id must be a non-empty model ID")
    try:
        request["mu"] = validate_mu(request["mu"])
    except ContractError as exc:
        raise SystemExit(str(exc)) from exc
    if (not isinstance(request["local_epochs"], int) or isinstance(request["local_epochs"], bool)
            or request["local_epochs"] < 1):
        raise SystemExit("request.local_epochs must be a positive integer")
    if request["optimizer"] not in {"adam", "sgd", "rmsprop"}:
        raise SystemExit("request.optimizer must be adam, sgd, or rmsprop")
    try:
        learning_rate = float(request["learning_rate"])
    except (TypeError, ValueError) as exc:
        raise SystemExit("request.learning_rate must be finite and positive") from exc
    if isinstance(request["learning_rate"], bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise SystemExit("request.learning_rate must be finite and positive")
    request["learning_rate"] = learning_rate
    inputs = request.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise SystemExit("request.inputs must list the site-local inputs and round-start global bundle")
    local_root = args.input_allowlist_root.resolve(strict=False)
    shared_root = args.shared_checkpoint_root.resolve(strict=False)
    reference_fai = args.reference_fai.resolve(strict=False)
    if not path_is_within(reference_fai, local_root) or not reference_fai.is_file():
        raise ContractError("reference FAI must exist beneath the site input allowlist")
    audit_paths = [args.silo_assignments.resolve(strict=False), args.relatedness_audit.resolve(strict=False),
                   args.silo_diagnostics.resolve(strict=False)]
    if any(not path_is_within(path, local_root) or not path.is_file() for path in audit_paths):
        raise ContractError("population assignment audit inputs must exist beneath the site input allowlist")
    manifest_validator = Path(__file__).with_name("validate_manifest.py")
    input_hashes = {}
    client_manifests = []
    for item in inputs:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise SystemExit("every request input must contain a path and role")
        role = item.get("role")
        if role not in {"train_manifest", "validation_manifest", "read", "read_index", "truth", "truth_index", "confident_bed", "reference", "round_start_bundle"}:
            raise SystemExit(f"client request contains forbidden input role: {role}")
        path = Path(item["path"]).expanduser().resolve(strict=False)
        allowed_root = shared_root if role == "round_start_bundle" else local_root
        if not path_is_within(path, allowed_root):
            raise ContractError(f"request input escapes its allowlisted root: {role}")
        if not path.exists():
            raise ContractError(f"request input does not exist: {role}")
        input_hashes[f"{len(input_hashes):03d}:{role}"] = fingerprint(path, allowed_root)
        if role in {"train_manifest", "validation_manifest"}:
            client_manifests.append((role, path))
            validation = subprocess.run([
                sys.executable, str(manifest_validator), str(path), "--purpose", "client",
                "--fai", str(reference_fai), "--reference-build", args.reference_build,
                "--expected-site-id", args.site_id,
                "--silo-assignments", str(audit_paths[0]), "--relatedness-audit", str(audit_paths[1]),
                "--silo-diagnostics", str(audit_paths[2]), "--input-allowlist-root", str(local_root),
            ], check=False, capture_output=True, text=True)
            if validation.returncode:
                raise ContractError(validation.stderr.strip() or f"invalid client manifest: {path}")
    validate_role_disjointness(client_manifests)
    if any(item.get("role") == "server_eval_test" for item in inputs):
        raise ContractError("locked server test data is forbidden in client requests")
    request["input_hashes"] = input_hashes
    attempt = create_attempt(args.experiment_root, args.site_id, args.round_id, args.attempt_id,
                             site_allowlist_root=args.site_allowlist_root, request=request)
    print(attempt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
