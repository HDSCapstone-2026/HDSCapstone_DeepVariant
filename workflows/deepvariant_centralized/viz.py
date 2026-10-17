#!/usr/bin/env python

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re, sys

h = pd.read_csv("./ft_pilot/happy_pilot.csv") # output of hap.py on GIAB
c = pd.read_csv("./ft_pilot/training_curve.csv") # weighted F1 over training steps


# precision/recall over training
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
for i, t in enumerate(["SNP", "INDEL"]):
    h[h.type == t].pivot(index="sample", columns="model", values="recall").plot.bar(ax=ax[i], title=f"{t} recall, chr20 exome", ylim=(0, 1.05))
ax[2].plot(c.step, c.tune_metric, marker="o"); ax[2].set(title="Weighted F1 v. Training Steps", xlabel="step")
plt.tight_layout()
plt.savefig("./ft_pilot/pilot_summary.png", dpi=200)

# per-class performance
path = sys.argv[1] if len(sys.argv) > 1 else "./ft_pilot/tune_per_class.txt"
rows = []
for line in open(path):
    m = re.match(r"^(\d+) (.*)", line)
    if not m or m.group(1) == "0":          # skip the step-0 placeholder and the echo lines
        continue
    vals = dict(re.findall(r"tune/(\w+)=([0-9.eE-]+)", m.group(2)))
    rows.append({"step": int(m.group(1)), **{k: float(v) for k, v in vals.items()}})
df = pd.DataFrame(rows).sort_values("step")
df.to_csv("./ft_pilot/tune_per_class.csv", index=False)
 
fig, ax = plt.subplots(figsize=(7, 4))
for col, lab in [("recall_het", "Het recall"), ("recall_homalt", "Hom-alt recall"), ("recall_homref", "Hom-ref recall")]:
    ax.plot(df.step, df[col], marker="o", ms=3, label=lab)
ax.axhline(0.905, ls="--", c="gray", lw=1)
ax.text(df.step.max(), 0.903, "1000G label recall vs NIST: 804/888 = 0.905", ha="right", va="top", fontsize=8, color="gray")
ax.set(xlabel="Training step", ylabel="Recall on GIAB tune set (HG002 chr21-22)",
       title="Per-class tune recall during fine-tuning on 1000G labels", ylim=(0.88, 1.005))
ax.legend(loc="center right"); fig.tight_layout(); fig.savefig("./ft_pilot/tune_per_class_recall.png", dpi=200)
print(df[["step", "recall_het", "recall_homalt", "recall_homref"]].to_string(index=False))
