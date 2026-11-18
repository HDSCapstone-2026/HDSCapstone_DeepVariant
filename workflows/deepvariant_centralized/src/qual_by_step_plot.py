import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
title = sys.argv[2] if len(sys.argv) > 2 else ""
d = pd.read_csv(f"{out}/qual_by_step.tsv.gz", sep="\t")

fig, ax = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for a, st in zip(ax, ["TP", "FP"]):
    g = d[d.status == st]
    steps = sorted(g.step.unique())
    a.boxplot([g[g.step == s].qual for s in steps],
              tick_labels=[f"{s // 1000}k" if s else "stock" for s in steps],
              showfliers=False, whis=(10, 90))
    a.axhline(10, ls="--", c="grey")
    a.set_title(f"{st}-like calls (1000G labels)")
    a.set_xlabel("training step")
    a.tick_params(axis="x", rotation=45)
ax[0].set_ylabel("QUAL (boxes: quartiles, whiskers: 10th-90th pct)")
if title:
    fig.suptitle(title)
fig.tight_layout()
fig.savefig(f"{out}/qual_by_step.png", dpi=150)
print(f"wrote {out}/qual_by_step.png")
