#!/usr/bin/env python3
"""Stream a VCF/VCF.GZ into sample, population, and AF-spectrum tables."""
from __future__ import annotations
import argparse, csv, gzip, math
from collections import defaultdict
from pathlib import Path
from common import NA, read_tsv, write_tsv

AF_BINS = [("0", 0.0, 0.0), ("0-0.001", 0.0, 0.001), ("0.001-0.01", 0.001, 0.01), ("0.01-0.05", 0.01, 0.05), ("0.05-0.5", 0.05, 0.5), ("0.5-1", 0.5, 1.0)]

def opener(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else path.open()

def genotype(value: str) -> tuple[int, int] | None:
    token = value.split(":", 1)[0].replace("|", "/")
    if token in {".", "./.", ".|."}: return None
    try:
        a, b = token.split("/")[:2]
        if "." in {a, b}: return None
        return int(a), int(b)
    except (ValueError, IndexError): return None

def variant_class(ref: str, alts: list[str]) -> str:
    if len(alts) > 1: return "multiallelic"
    alt = alts[0]
    if len(ref) == len(alt) == 1: return "SNV"
    return "insertion" if len(alt) > len(ref) else "deletion"

def genotype_class(gt: tuple[int, int] | None) -> str:
    """Collapse diploid GT values into classes useful for class-balance checks."""
    if gt is None:
        return "missing"
    a, b = gt
    if a == 0 and b == 0:
        return "hom_ref"
    if a == b and a > 0:
        return "hom_alt"
    if a == 0 or b == 0:
        return "het_ref_alt"
    return "het_alt_alt"

def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--vcf", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True); ap.add_argument("--sample-output", type=Path, default=Path("eda/tables/sample_variant_metrics.tsv")); ap.add_argument("--population-output", type=Path, default=Path("eda/tables/population_variant_metrics.tsv")); ap.add_argument("--af-output", type=Path, default=Path("eda/tables/allele_frequency_spectrum.tsv")); args=ap.parse_args()
    manifest=read_tsv(args.manifest); meta={r.get("sample_id",""):r for r in manifest}; samples=[]
    sample_stats=defaultdict(lambda: {"total":0,"snvs":0,"insertions":0,"deletions":0,"multi":0,"het":0,"hom_alt":0,"ti":0,"tv":0})
    genotype_stats=defaultdict(lambda: {"hom_ref":0,"het_ref_alt":0,"het_alt_alt":0,"hom_alt":0,"missing":0})
    pop_stats=defaultdict(lambda: {"samples":set(),"total":0,"snvs":0,"indels":0,"het":0,"hom_alt":0,"private":0,"ti":0,"tv":0})
    af_counts=defaultdict(lambda: {"variants":0,"singletons":0,"private":0}); pop_order=[]
    with opener(args.vcf) as handle:
        for line in handle:
            if line.startswith("#CHROM"):
                fields=line.rstrip("\n").split("\t"); vcf_samples=fields[9:]; sample_indices=[i for i,s in enumerate(vcf_samples) if s in meta]; samples=[vcf_samples[i] for i in sample_indices]; pop_order=sorted({meta.get(s,{}).get("superpopulation",NA) for s in samples})
                continue
            if line.startswith("#") or not samples: continue
            f=line.rstrip("\n").split("\t"); ref=f[3]; alts=f[4].split(","); kind=variant_class(ref,alts); calls=[genotype(f[9+i]) for i in sample_indices]; site_pops=defaultdict(lambda:[0,0,0])
            for sample, gt in zip(samples,calls):
                pop=meta.get(sample,{}).get("superpopulation",NA)
                genotype_stats[("overall", "ALL")][genotype_class(gt)] += 1
                genotype_stats[("population", pop)][genotype_class(gt)] += 1
                if gt is None: continue
                a,b=gt; nonref=(a>0 or b>0); hom_alt=(a>0 and b>0); het=(a != b)
                if not nonref: continue
                st=sample_stats[sample]; st["total"]+=1; st["snvs"]+=kind=="SNV"; st["insertions"]+=kind=="insertion"; st["deletions"]+=kind=="deletion"; st["multi"]+=kind=="multiallelic"; st["het"]+=het; st["hom_alt"]+=hom_alt
                pop_stats[pop]["het"]+=het; pop_stats[pop]["hom_alt"]+=hom_alt
                if kind=="SNV":
                    base=alts[0][0]; transition={ref+base,base+ref} <= {"AG","GA","CT","TC"}; st["ti"]+=transition; st["tv"]+=not transition; pop_stats[pop]["ti"]+=transition; pop_stats[pop]["tv"]+=not transition
                site_pops[pop][0]+=a+b; site_pops[pop][1]+=2; site_pops[pop][2]+=1; pop_stats[pop]["samples"].add(sample); pop_stats[pop]["total"]+=1; pop_stats[pop]["snvs"]+=kind=="SNV"; pop_stats[pop]["indels"]+=kind in {"insertion","deletion"};
            present=[p for p,v in site_pops.items() if v[0]>0]
            if len(present)==1: pop_stats[present[0]]["private"]+=1
            for pop,(ac,an,carriers) in site_pops.items():
                af=ac/an if an else None
                if af is None: continue
                label="NA"
                for name, lo, hi in AF_BINS:
                    if (name == "0" and af == 0) or (name != "0" and lo < af <= hi):
                        label=name
                        break
                key=(pop,label); af_counts[key]["variants"]+=1; af_counts[key]["singletons"]+=ac==1; af_counts[key]["private"]+=len(present)==1
    sample_rows=[]
    for sample in samples:
        st=sample_stats[sample]; sample_rows.append({"sample_id":sample,"total_variants":st["total"],"snvs":st["snvs"],"insertions":st["insertions"],"deletions":st["deletions"],"multiallelic_sites":st["multi"],"heterozygous_calls":st["het"],"homozygous_alt_calls":st["hom_alt"],"het_hom_ratio":(st["het"]/st["hom_alt"] if st["hom_alt"] else NA),"ti_tv":(st["ti"]/st["tv"] if st["tv"] else NA),"snp_indel_ratio":(st["snvs"]/(st["insertions"]+st["deletions"]) if st["insertions"]+st["deletions"] else NA)})
    pop_rows=[]
    for pop,st in sorted(pop_stats.items()): pop_rows.append({"superpopulation":pop,"sample_count":len(st["samples"]),"total_variants":st["total"],"snvs":st["snvs"],"indels":st["indels"],"heterozygous_calls":st["het"],"homozygous_alt_calls":st["hom_alt"],"het_hom_ratio":(st["het"]/st["hom_alt"] if st["hom_alt"] else NA),"private_variant_count":st["private"],"private_variant_ratio":(st["private"]/st["total"] if st["total"] else NA),"ti_tv":(st["ti"]/st["tv"] if st["tv"] else NA)})
    af_rows=[{"population":pop,"af_bin":bin_name,"variant_count":v["variants"],"singleton_count":v["singletons"],"private_variant_count":v["private"],"private_variant_ratio":(v["private"]/v["variants"] if v["variants"] else NA)} for (pop,bin_name),v in sorted(af_counts.items())]
    genotype_rows=[]
    for (scope, population), counts in sorted(genotype_stats.items()):
        all_calls=sum(counts.values()); called=all_calls-counts["missing"]
        for label in ("hom_ref", "het_ref_alt", "het_alt_alt", "hom_alt", "missing"):
            count=counts[label]
            genotype_rows.append({"scope":scope,"population":population,"genotype_class":label,"genotype_count":count,"percent_all_calls":(100*count/all_calls if all_calls else NA),"percent_called_genotypes":(100*count/called if called else NA)})
    write_tsv(args.sample_output,sample_rows,["sample_id","total_variants","snvs","insertions","deletions","multiallelic_sites","heterozygous_calls","homozygous_alt_calls","het_hom_ratio","ti_tv","snp_indel_ratio"])
    write_tsv(args.population_output,pop_rows,["superpopulation","sample_count","total_variants","snvs","indels","heterozygous_calls","homozygous_alt_calls","het_hom_ratio","private_variant_count","private_variant_ratio","ti_tv"])
    write_tsv(args.af_output,af_rows,["population","af_bin","variant_count","singleton_count","private_variant_count","private_variant_ratio"])
    genotype_output=args.af_output.parent / "genotype_class_balance.tsv"
    write_tsv(genotype_output,genotype_rows,["scope","population","genotype_class","genotype_count","percent_all_calls","percent_called_genotypes"])
    print(f"vcf_samples={len(samples)} sample_rows={len(sample_rows)} population_rows={len(pop_rows)} af_rows={len(af_rows)} genotype_rows={len(genotype_rows)}")
if __name__ == "__main__": main()
