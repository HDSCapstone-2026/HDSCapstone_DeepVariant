# DeepVariant held-out comparison status

## Available comparison

The checked-in hap.py summaries contain stock and centralized fine-tuned
DeepVariant results for the same HG001/NA12878 chr20 1,000,000–2,000,000
region. They are WGS-style baseline results, not WES or federated results.
PASS rows are the primary metrics.

| Model | Variant | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Stock | SNP | 1.0000 | 0.9794 | 0.9896 |
| Centralized fine-tuned | SNP | 1.0000 | 0.9733 | 0.9865 |
| Stock | INDEL | 0.9947 | 0.9686 | 0.9814 |
| Centralized fine-tuned | INDEL | 0.9835 | 0.9319 | 0.9570 |

The existing fine-tuned summary has lower PASS recall and F1 than stock for
both variant types in this single region. This is a descriptive comparison of
the checked-in baseline files, not evidence of a cohort-level model effect.

Sources: [stock hap.py summary](NA12878_stock_happy_eval.summary.csv) and
[centralized fine-tuned hap.py summary](NA12878_finetuned_happy_eval.summary.csv).

## Federated comparison

Federated global model metrics are **not available**. The workflow now includes
the DeepVariant FedProx training hook and Flower client dispatch, plus a server
controller that generates calls from a committed global bundle and runs
hap.py. These paths have not been executed on Cannon. WES inputs and manifests
are not yet staged/audited, and the tensor, EMA, and inference compatibility
gate remains blocked. The three-model WES comparison has not been run. Once
those gates pass, evaluate stock, the centralized checkpoint, and the final
federated model on one locked server WES manifest and report per sample and
region; do not pool metrics by a simple arithmetic mean.
