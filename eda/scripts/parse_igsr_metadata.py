#!/usr/bin/env python3
"""Normalize IGSR/sample and pedigree TSVs without discarding unknown values."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import NA, first, norm, read_tsv, write_tsv

SUPER = {"ACB":"AFR", "ASW":"AFR", "ESN":"AFR", "GWD":"AFR", "LWK":"AFR", "MSL":"AFR", "YRI":"AFR",
         "CLM":"AMR", "MXL":"AMR", "PEL":"AMR", "PUR":"AMR", "BOL":"AMR", "MEL":"AMR",
         "CDX":"EAS", "CHB":"EAS", "CHS":"EAS", "JPT":"EAS", "KHV":"EAS", "PJL":"SAS",
         "STU":"SAS", "BEB":"SAS", "GIH":"SAS", "ITU":"SAS", "CEU":"EUR", "FIN":"EUR",
         "GBR":"EUR", "IBS":"EUR", "TSI":"EUR", "GNA":"EUR"}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--pedigree", type=Path)
    ap.add_argument("--population-output", type=Path, default=Path("eda/data/processed/population_metadata.tsv"))
    ap.add_argument("--family-output", type=Path, default=Path("eda/data/processed/family_membership.tsv"))
    args = ap.parse_args()
    samples = read_tsv(args.samples)
    populations = []
    for row in samples:
        population = first(row, "population", "Population", "pop", "Population code")
        populations.append({"sample_id": first(row, "sample_id", "Sample", "sample", "sample name"),
                            "population": population, "superpopulation": first(row, "superpopulation", "Superpopulation", default=SUPER.get(population, NA)),
                            "sex": first(row, "sex", "Sex"), "cohort": first(row, "cohort", "Cohort", default="1000G"),
                            "source_dataset": first(row, "source_dataset", default="IGSR")})
    pedigree = {r.get("sample_id", ""): r for r in read_tsv(args.pedigree)} if args.pedigree else {}
    families = []
    for row in populations:
        ped = pedigree.get(row["sample_id"], {})
        father = first(ped, "father_id", "father", "paternal_id", default="0")
        mother = first(ped, "mother_id", "mother", "maternal_id", default="0")
        family = first(ped, "family_id", "family", "Family ID", default=NA)
        families.append({**row, "family_id": family, "father_id": father, "mother_id": mother,
                         "is_trio_child": str(father not in {"0", NA} and mother not in {"0", NA}).lower(),
                         "is_related": str(family not in {NA, "0"}).lower()})
    write_tsv(args.population_output, populations, ["sample_id", "cohort", "source_dataset", "population", "superpopulation", "sex"])
    write_tsv(args.family_output, families, ["sample_id", "family_id", "father_id", "mother_id", "is_trio_child", "is_related"])
    print(f"samples={len(populations)}")

if __name__ == "__main__": main()
