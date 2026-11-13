import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

out = sys.argv[1]
d = pd.read_csv(f"{out}/qual_calls.tsv", sep="\t")
d = d[d["type"].isin(["SNP", "INDEL"])]
d["qual"] = pd.to_numeric(d["qual"], errors="coerce")

# quantiles and share below common cut-offs, by set / type / model / TP-FP
rows = []
for k, g in d.groupby(["set", "type", "model", "status"]):
    q = g["qual"]
    rows.append(dict(zip(["set", "type", "model", "status"], k), n=len(q),
        p10=q.quantile(.1), median=q.median(), p90=q.quantile(.9),
        **{f"pct_lt{c}": round(100 * (q < c).mean(), 1) for c in (5, 10, 15, 20)}))
s = pd.DataFrame(rows).round(1)
s.to_csv(f"{out}/qual_summary.csv", index=False)
print(s.to_string(index=False))

# what a QUAL >= cut-off filter would cost: recall and precision change vs no filter
rows = []
for k, g in d.groupby(["set", "type", "model"]):
    tp0, fp0 = (g.status == "TP").sum(), (g.status == "FP").sum()
    for c in (0, 5, 10, 15, 20):
        h = g[g.qual >= c]; tp, fp = (h.status == "TP").sum(), (h.status == "FP").sum()
        rows.append(dict(zip(["set", "type", "model"], k), cutoff=c,
            tp_kept_pct=round(100 * tp / tp0, 1), fp_kept_pct=round(100 * fp / max(fp0, 1), 1),
            precision=round(tp / max(tp + fp, 1), 4)))
f = pd.DataFrame(rows)
f.to_csv(f"{out}/qual_filter_effect.csv", index=False)
print(f.to_string(index=False))

# histograms: stock vs fine-tuned, TP and FP, per set and type
bins = np.arange(0, 61, 1)
fig, ax = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
for i, st in enumerate(["1KGP", "GIAB"]):
    for j, (ty, sta) in enumerate([("SNP", "TP"), ("SNP", "FP"), ("INDEL", "TP"), ("INDEL", "FP")]):
        a = ax[i, j]
        for m, col in [("stock", "#E8663A"), ("finetuned", "#2B78D6")]:
            q = d[(d.set == st) & (d.type == ty) & (d.status == sta) & (d.model == m)].qual.clip(upper=60)
            a.hist(q, bins=bins, density=True, histtype="step", lw=1.8, color=col, label=f"{m} (n={len(q):,})")
        a.axvline(10, ls="--", c="grey", lw=1)
        a.set_title(f"{st} {ty} {sta}"); a.legend(fontsize=8)
        if j == 0: a.set_ylabel("share of calls")
        if i == 1: a.set_xlabel("QUAL (capped at 60)")
fig.suptitle("QUAL distribution of PASS calls inside the evaluation regions; dashed line = QUAL 10")
fig.tight_layout(); fig.savefig(f"{out}/qual_hist_run600.png", dpi=150)