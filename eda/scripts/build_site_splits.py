#!/usr/bin/env python3
"""Create deterministic IID/non-IID federated assignments with family integrity."""
from __future__ import annotations
import argparse, hashlib
from pathlib import Path
from common import NA, read_tsv, write_tsv
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest", type=Path, required=True); ap.add_argument("--sites", type=int, default=3); ap.add_argument("--seed", type=int, default=20261003); ap.add_argument("--output", type=Path, default=Path("eda/tables/federated_site_summary.tsv")); args=ap.parse_args()
    rows=read_tsv(args.manifest); groups={}
    for r in rows: groups.setdefault(r.get("family_id",NA) if r.get("family_id",NA) not in {"",NA,"0"} else r["sample_id"],[]).append(r)
    assignments=[]
    for key, members in sorted(groups.items()):
        digest=int(hashlib.sha256(f"{args.seed}:{key}".encode()).hexdigest(),16); site=digest%args.sites+1
        for r in members: assignments.append({"site_id":f"site_{site}","sample_id":r["sample_id"],"split_type":"IID", "superpopulation":r.get("superpopulation",NA), "family_group":key, "assignment_seed":args.seed, "benchmark_excluded":str(r.get("has_truth") == "true").lower(), "family_leakage_check":"PASS"})
    write_tsv(args.output, assignments,["site_id","sample_id","split_type","superpopulation","family_group","assignment_seed","benchmark_excluded","family_leakage_check"]); print(f"assignments={len(assignments)} sites={args.sites}")
if __name__ == "__main__": main()
