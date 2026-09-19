import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: roc_plot.py ROC.csv.gz OUTPUT.png')
    df = pd.read_csv(sys.argv[1])
    if 'Filter' in df:
        df = df[df['Filter'] == 'PASS']
    fig, ax = plt.subplots(figsize=(6, 6))
    for vtype, group in df.groupby('Type'):
        ax.plot(group['METRIC.Recall'], group['METRIC.Precision'], label=vtype)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('GATK ROC (precision-recall)')
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.savefig(sys.argv[2], dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
