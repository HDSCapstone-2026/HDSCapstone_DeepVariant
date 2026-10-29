# Compare fine-tuning runs: pooled hap.py recall (stock vs fine-tuned) and tune-set recall curves.
# Usage: python compare_runs.py --run "<label>|<happy.csv>|<tune.csv>|<test set>" [--run ...] [--out compare] [--region "whole exome"]
#   happy.csv: sample,model,type,truth_total,tp,fn,query_total,fp,recall,precision,f1 (mentor_evidence loop)
#   tune.csv:  the <out>.csv written by plot_tune.py (step,recall_het,recall_homalt,...)
import argparse
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", action="append", required=True)
p.add_argument("--out", default="compare")
p.add_argument("--region", default="chr20 exome", help="test region, shown in the recall panel titles")
a = p.parse_args()
runs = [dict(zip(["label", "happy", "tune", "test"], r.split("|"))) for r in a.run]

# Fixed colors per entity (palette slots 1-3); text stays in neutral ink.
MODEL_COLOR = {"stock": "#eb6834", "finetuned": "#2a78d6"}
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e3de"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- pooled hap.py table ----
rows = []
for r in runs:
    h = pd.read_csv(r["happy"])
    h = h[h.model.isin(["stock", "finetuned"])]
    for (t, m), g in h.groupby(["type", "model"]):
        tp, fn, fp = g.tp.sum(), g.fn.sum(), g.fp.sum()
        rec, prec = tp / (tp + fn), (tp / (tp + fp) if tp + fp else 0)
        rows.append(dict(run=r["label"], test=r["test"], type=t, model=m, samples=g["sample"].nunique(),
                         tp=tp, fn=fn, fp=fp, recall=rec, precision=prec,
                         f1=(2 * rec * prec / (rec + prec) if rec + prec else 0)))
pooled = pd.DataFrame(rows)
pooled.to_csv(f"{a.out}_pooled.csv", index=False, float_format="%.4f")
print(pooled.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---- figure 1: pooled recall, stock vs fine-tuned, one panel per variant type ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
w = 0.36
for ax, t in zip(axes, ["SNP", "INDEL"]):
    for j, m in enumerate(["stock", "finetuned"]):
        for i, r in enumerate(runs):
            s = pooled[(pooled.run == r["label"]) & (pooled.type == t) & (pooled.model == m)]
            if s.empty:
                continue
            s = s.iloc[0]
            x = i + (j - 0.5) * (w + 0.02)
            ax.bar(x, s.recall, w, color=MODEL_COLOR[m], label=("Stock" if m == "stock" else "Fine-tuned") if i == 0 else None)
            ax.text(x, s.recall + 0.015, f"{s.recall:.3f}\n{int(s.tp)}/{int(s.tp + s.fn)}",
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(runs)), [f"{r['label']}\n{r['test']}" for r in runs], fontsize=8)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{t} recall, {a.region} (pooled over test samples)", loc="left", fontsize=10)
    ax.set_ylabel("Recall")
axes[1].legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(f"{a.out}_recall.png", dpi=200)

# ---- figure 2: tune recall curves, one panel per class ----
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (col, name) in zip(axes, [("recall_het", "Het recall"), ("recall_homalt", "Hom-alt recall")]):
    for i, r in enumerate(runs):
        if not r.get("tune"):
            continue
        d = pd.read_csv(r["tune"]).sort_values("step")
        d = d[d.step > 0]
        ax.plot(d.step, d[col], color=RUN_COLORS[i], lw=2, marker="o", ms=4, label=r["label"])
        ax.text(d.step.iloc[-1], d[col].iloc[-1], f"  {d[col].iloc[-1]:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_title(f"{name} on the validation set during fine-tuning", loc="left", fontsize=10)
    ax.set_xlabel("Training step"); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Recall")
axes[1].legend(frameon=False, loc="lower right")
fig.text(0.01, 0.01, "Validation sets differ between runs (see --run labels): compare curve shapes, not levels.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{a.out}_tune.png", dpi=200)
print(f"wrote {a.out}_pooled.csv, {a.out}_recall.png, {a.out}_tune.png")
