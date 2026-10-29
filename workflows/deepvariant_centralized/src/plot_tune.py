# Per-class tune recall from a DeepVariant Train log extract (tune_per_class*.txt).
# Usage: python plot_tune.py <tune_per_class.txt> --out <prefix> --labels "<label source>" [--set "<validation set>"] [--label-recall 0.905]
import argparse, re
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("txt")
p.add_argument("--out", default="tune_per_class")
p.add_argument("--labels", default="1000G labels", help="training label source, shown in the title")
p.add_argument("--set", default="GIAB tune set (HG002, HG005 chr21-22)", help="validation set, shown on the y axis")
p.add_argument("--label-recall", type=float, help="draw a dashed line at the labels' recall vs NIST")
a = p.parse_args()

rows = []
for line in open(a.txt):
    m = re.match(r"^(\d+) (.*)", line)
    if not m or m.group(1) == "0":          # skip the step-0 placeholder and the echo lines
        continue
    vals = dict(re.findall(r"tune/(\w+)=([0-9.eE-]+)", m.group(2)))
    rows.append({"step": int(m.group(1)), **{k: float(v) for k, v in vals.items()}})
df = pd.DataFrame(rows).sort_values("step")
df.to_csv(f"{a.out}.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
for col, lab in [("recall_het", "Het recall"), ("recall_homalt", "Hom-alt recall"), ("recall_homref", "Hom-ref recall")]:
    ax.plot(df.step, df[col], marker="o", ms=3, label=lab)
lo = min(df[["recall_het", "recall_homalt", "recall_homref"]].min().min(), a.label_recall or 1) - 0.02
if a.label_recall:
    ax.axhline(a.label_recall, ls="--", c="gray", lw=1)
    ax.text(df.step.max(), a.label_recall - 0.002, f"Label recall vs NIST: {a.label_recall:.3f}", ha="right", va="top", fontsize=8, color="gray")
ax.set(xlabel="Training step", ylabel=f"Recall on {a.set}",
       title=f"Per-class tune recall during fine-tuning on {a.labels}", ylim=(lo, 1.005))
ax.legend(loc="center right"); fig.tight_layout(); fig.savefig(f"{a.out}_recall.png", dpi=200)
print(df[["step", "recall_het", "recall_homalt", "recall_homref"]].to_string(index=False))
