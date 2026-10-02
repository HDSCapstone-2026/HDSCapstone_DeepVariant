import matplotlib
matplotlib.use('Agg')  # non-interactive backend

import pandas as pd
import matplotlib.pyplot as plt
import sys

roc_file = sys.argv[1]   # e.g. NA12878_happy_eval.roc.all.csv.gz
output_png = sys.argv[2]

df = pd.read_csv(roc_file)
# keep only overall (unstratified) curve by variant type
df = df[(df['Filter'] == 'PASS') & (df['Subtype'] == '*') & (df['Subset'] == '*')]

fig, ax = plt.subplots(figsize=(6,6))
for vtype, group in df.groupby('Type'):
    group = group.sort_values('QQ') # sort by quality threshold before plotting
    ax.plot(group['METRIC.Recall'], group['METRIC.Precision'], label=vtype)

ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('DeepVariant ROC (precision-recall)')
ax.legend()
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
fig.savefig(output_png, dpi=150, bbox_inches='tight')