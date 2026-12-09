"""Compare several fine-tuning runs with the stock model on the test sets (Finding 1).

Usage (conda env 'plots'), from training_evaluation_results/:
    python compare_runs.py OUT_DIR run600 run600_decay run600_longdecay_mixed9

Reads <run>/<run>_pooled.csv for each run (columns: run,test,type,model,samples,tp,fn,fp,recall,precision,f1).
Writes to OUT_DIR:
    pooled_all_runs.csv     every model x test set x type, with tp/fn/fp/recall/precision/f1
    delta_vs_stock.csv      fine-tuned minus stock, per run (metrics and tp/fp counts)
    compare_runs.png        recall / precision / F1 bars, stock + each run, per test set and type
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, runs = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
METRICS = ["recall", "precision", "f1"]
KEY = ["set", "type"]

# ---- load ----
frames = []
for r in runs:
    d = pd.read_csv(f"{r}/{r}_pooled.csv").rename(columns={"run": "set"})
    d["set"] = d["set"].str.replace(" test", "", regex=False)  # "1KGP test" -> "1KGP"
    d["label"] = d["model"].map(lambda m: "stock" if m == "stock" else r)
    frames.append(d)
d = pd.concat(frames, ignore_index=True)

# stock calls don't depend on training, so stock must be identical in every run
stock = d[d.model == "stock"]
check = stock.groupby(KEY)[["tp", "fn", "fp"]].nunique()
if (check > 1).any().any():
    print("WARNING: stock counts differ between runs:\n", stock.sort_values(KEY).to_string(index=False))
stock = stock.drop_duplicates(KEY)
ft = d[d.model == "finetuned"]
allm = pd.concat([stock, ft], ignore_index=True)
order = ["stock"] + runs
allm["label"] = pd.Categorical(allm["label"], order, ordered=True)
allm = allm.sort_values(KEY + ["label"])
allm[KEY + ["label", "samples", "tp", "fn", "fp"] + METRICS].to_csv(f"{out}/pooled_all_runs.csv", index=False)

# ---- fine-tuned minus stock ----
s = stock.set_index(KEY)
rows = []
for _, x in ft.iterrows():
    b = s.loc[(x["set"], x["type"])]
    row = {"set": x["set"], "type": x["type"], "run": x["label"]}
    for m in METRICS:
        row[m] = round(x[m], 4)
        row[f"d_{m}"] = round(x[m] - b[m], 4)
    for c in ["tp", "fp"]:
        row[f"d_{c}"] = int(x[c] - b[c])
        row[f"d_{c}_pct"] = round(100 * (x[c] - b[c]) / b[c], 1)
    rows.append(row)
delta = pd.DataFrame(rows)
delta["run"] = pd.Categorical(delta["run"], runs, ordered=True)
delta = delta.sort_values(["set", "type", "run"])
delta.to_csv(f"{out}/delta_vs_stock.csv", index=False)
pd.set_option("display.width", 200)
print(delta.to_string(index=False))

# ---- figure: rows = test set, columns = variant type; bars = metric x model ----
colors = ["#E8663A"] + ["#9DC3F0", "#5A9BE6", "#1F5FAD", "#0B2F5E"][: len(runs)]
sets, types = ["GIAB", "1KGP"], ["SNP", "INDEL"]
fig, ax = plt.subplots(2, 2, figsize=(15, 9), sharey=True)   # same y axis everywhere, 0 to 1
w = 0.8 / len(order)
for i, st in enumerate(sets):
    for j, ty in enumerate(types):
        a = ax[i, j]
        g = allm[(allm["set"] == st) & (allm["type"] == ty)].set_index("label")
        for k, lab in enumerate(order):
            if lab not in g.index:
                continue
            vals = [g.loc[lab, m] for m in METRICS]
            xs = [n + (k - (len(order) - 1) / 2) * w for n in range(len(METRICS))]
            bars = a.bar(xs, vals, w, color=colors[k], label=lab)
            a.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=7, rotation=90,
                        label_type="edge", padding=-30, color="black")   # inside the bar top, so labels stay under 1.0
        a.set_xticks(range(len(METRICS)), ["Recall", "Precision", "F1"])
        a.set_ylim(0, 1.0)
        truth = "NIST truth" if st == "GIAB" else "1000G labels"
        a.set_title(f"{st} {ty} ({truth})")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=len(order), frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Pooled hap.py results on the test sets: stock vs each fine-tuned run (whole exome, per-sample VCFs)")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{out}/compare_runs.png", dpi=150)
print(f"wrote {out}/pooled_all_runs.csv, delta_vs_stock.csv, compare_runs.png")

# ======================================================================================
# Validation during training (Finding 2): reads <run>/tune_<run>.csv for each run
#   columns: step,f1_weighted,precision_het,precision_homalt,recall_het,recall_homalt,recall_homref
# Writes tune_all_runs.csv, tune_summary.csv, compare_tune.png
# ======================================================================================
TUNE = [("f1_weighted", "Weighted F1"), ("recall_het", "Het recall"),
        ("recall_homalt", "Hom-alt recall"), ("recall_homref", "Hom-ref recall")]
tf = []
for r in runs:
    f = f"{r}/tune_{r}.csv"
    if not os.path.exists(f):
        print(f"skipping validation for {r}: {f} not found")
        continue
    t = pd.read_csv(f)
    t["run"] = r
    tf.append(t)

if tf:
    t = pd.concat(tf, ignore_index=True)
    t.to_csv(f"{out}/tune_all_runs.csv", index=False)

    # first / exported (best weighted F1) / last checkpoint per run
    rows = []
    for r, g in t.groupby("run", sort=False):
        g = g.sort_values("step")
        for what, x in [("first", g.iloc[0]), ("exported (best F1)", g.loc[g.f1_weighted.idxmax()]), ("last", g.iloc[-1])]:
            rows.append({"run": r, "checkpoint": what, "step": int(x.step),
                         **{m: round(x[m], 4) for m, _ in TUNE}})
    ts = pd.DataFrame(rows)
    ts.to_csv(f"{out}/tune_summary.csv", index=False)
    print(ts.to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    for a, (m, name) in zip(ax.flat, TUNE):
        for k, r in enumerate(runs):
            g = t[t.run == r].sort_values("step")
            if g.empty:
                continue
            c = colors[k + 1]
            a.plot(g.step, g[m], "-o", ms=3, color=c, label=r)
            b = g.loc[g.f1_weighted.idxmax()]            # the exported checkpoint
            a.plot(b.step, b[m], marker="*", ms=13, color=c, mec="black", mew=0.6, ls="none")
        a.set_title(name)
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[1]:
        a.set_xlabel("training step")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(runs), frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Validation metrics during training (50 1KGP validation exomes); star = exported checkpoint")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{out}/compare_tune.png", dpi=150)
    print(f"wrote {out}/tune_all_runs.csv, tune_summary.csv, compare_tune.png")

# ======================================================================================
# Call confidence / QUAL (Finding 3). Per run, reads (each optional; missing files are skipped):
#   <run>/qual_<run>.csv                          per-sample PASS calls, % QUAL<10, median QUAL
#   <run>/qual_dist/qual_summary.csv              QUAL quantiles by set/type/model/TP-FP
#   <run>/qual_dist/qual_filter_effect.csv        share of TP/FP kept at QUAL cutoffs
#   <run>/qual_dist/qual_by_step_summary.csv      QUAL of validation calls at each checkpoint
# Writes qual_per_sample_summary.csv, qual_tp_fp_all_runs.csv, qual_filter_all_runs.csv,
#        compare_qual.png, compare_qual_by_step.png
# ======================================================================================
def read_opt(path, run):
    if not os.path.exists(path):
        print(f"skipping {path} (not found)")
        return None
    x = pd.read_csv(path)
    x["run"] = run
    return x

def collect(name):
    xs = [read_opt(name.format(r=r), r) for r in runs]
    xs = [x for x in xs if x is not None]
    return pd.concat(xs, ignore_index=True) if xs else None

qs = collect("{r}/qual_{r}.csv")
qt = collect("{r}/qual_dist/qual_summary.csv")
qf = collect("{r}/qual_dist/qual_filter_effect.csv")
qb = collect("{r}/qual_dist/qual_by_step_summary.csv")
labels = ["stock"] + runs

# ---- per-sample QUAL < 10 and median QUAL, by test set ----
if qs is not None:
    qs["set"] = qs["sample"].str.match(r"^HG00[1-7]$").map({True: "GIAB", False: "1KGP"})
    qs["label"] = qs.apply(lambda x: "stock" if x["model"] == "stock" else x["run"], axis=1)
    qs = qs.drop_duplicates(["sample", "label"])          # stock appears once per run
    ps = (qs.groupby(["label", "set"])
            .agg(samples=("sample", "size"), mean_pct_lt10=("pct_lt10", "mean"),
                 min_pct_lt10=("pct_lt10", "min"), max_pct_lt10=("pct_lt10", "max"),
                 median_qual=("median_qual", "median"))
            .round(1).reset_index())
    ps["label"] = pd.Categorical(ps["label"], labels, ordered=True)
    ps = ps.sort_values(["set", "label"])
    ps.to_csv(f"{out}/qual_per_sample_summary.csv", index=False)
    print(ps.to_string(index=False))

# ---- TP vs FP QUAL (hap.py status) and filter effect ----
if qt is not None:
    qt["label"] = qt.apply(lambda x: "stock" if x["model"] == "stock" else x["run"], axis=1)
    qt = qt.drop_duplicates(["set", "type", "status", "label"])
    qt[["set", "type", "label", "status", "n", "p10", "median", "p90", "pct_lt5", "pct_lt10"]] \
        .to_csv(f"{out}/qual_tp_fp_all_runs.csv", index=False)
if qf is not None:
    qf["label"] = qf.apply(lambda x: "stock" if x["model"] == "stock" else x["run"], axis=1)
    qf = qf.drop_duplicates(["set", "type", "cutoff", "label"])
    qf[qf.cutoff.isin([5, 10])][["set", "type", "label", "cutoff", "tp_kept_pct", "fp_kept_pct", "precision"]] \
        .sort_values(["set", "type", "cutoff", "label"]).to_csv(f"{out}/qual_filter_all_runs.csv", index=False)

# ---- figure 1: per-sample % QUAL<10 (left) and TP vs FP median QUAL on GIAB (right) ----
if qs is not None or qt is not None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    if qs is not None:
        a = ax[0]
        for i, st in enumerate(["GIAB", "1KGP"]):
            for k, lab in enumerate(labels):
                v = qs[(qs.set == st) & (qs.label == lab)].pct_lt10
                if v.empty:
                    continue
                x = i * (len(labels) + 1) + k
                a.boxplot(v, positions=[x], widths=0.7, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor=colors[k], alpha=0.6), medianprops=dict(color="black"))
                a.scatter([x] * len(v), v, s=8, color=colors[k], zorder=3)
        a.set_xticks([(len(labels) - 1) / 2, len(labels) + 1 + (len(labels) - 1) / 2], ["GIAB (7)", "1KGP (50)"])
        a.set_ylabel("% of PASS calls with QUAL < 10, per sample")
        a.set_title("Low-QUAL calls per sample")
    for a, ty in zip(ax[1:], ["SNP", "INDEL"]):
        if qt is None:
            a.set_visible(False)
            continue
        g = qt[(qt.set == "GIAB") & (qt.type == ty)]
        for k, lab in enumerate(labels):
            for j, stt in enumerate(["TP", "FP"]):
                r = g[(g.label == lab) & (g.status == stt)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = j * (len(labels) + 1) + k
                a.bar(x, r["median"], 0.8, color=colors[k], hatch="" if stt == "TP" else "//", edgecolor="white")
                a.errorbar(x, r["median"], yerr=[[r["median"] - r["p10"]], [r["p90"] - r["median"]]],
                           color="black", capsize=3, lw=1)
        a.axhline(10, ls="--", c="grey", lw=1)
        a.set_xticks([(len(labels) - 1) / 2, len(labels) + 1 + (len(labels) - 1) / 2], ["true calls (TP)", "false calls (FP)"])
        a.set_title(f"GIAB {ty}: median QUAL (bars: 10th-90th pct)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
    h = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in range(len(labels))]
    fig.legend(h, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("Call confidence (QUAL) on the test sets; dashed line = QUAL 10")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(f"{out}/compare_qual.png", dpi=150)
    print(f"wrote {out}/compare_qual.png")

# ---- figure 2: QUAL of validation calls over training, all runs ----
if qb is not None:
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for a, stt in zip(ax, ["TP", "FP"]):
        for k, r in enumerate(runs):
            g = qb[(qb.run == r) & (qb.status == stt)].sort_values("step")
            if g.empty:
                continue
            c = colors[k + 1]
            a.fill_between(g.step, g.p10, g.p90, color=c, alpha=0.15, lw=0)
            a.plot(g.step, g["median"], "-o", ms=3, color=c, label=r)
        a.axhline(10, ls="--", c="grey", lw=1)
        a.set_title(f"{stt}-like calls (label = {'variant' if stt == 'TP' else 'hom-ref'})")
        a.set_xlabel("training step (0 = stock)")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("QUAL: median (line), 10th-90th pct (band)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(runs), frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("QUAL of the same 100k validation examples at each checkpoint; dashed line = QUAL 10")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{out}/compare_qual_by_step.png", dpi=150)
    print(f"wrote {out}/compare_qual_by_step.png")


