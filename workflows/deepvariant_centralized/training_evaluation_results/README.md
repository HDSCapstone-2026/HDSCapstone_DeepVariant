# Fine-tuning Results (WES): Three runs over 1000-exome training set

- DeepVariant 1.10 WES model was fine-tuned on 1000Genomes exomes (1KGP labels) three times, on the same data, and compared each run with the stock model
- **Only the training setup changed between runs:**
    - *run600*: classifier head only, constant learning rate, 2 epochs
    - *run600_decay*: head only, learning-rate warmup + decay, 2 epochs
    - *run600_longdecay_mixed9*: last Inception block (mixed10) + head, longer warmup + decay, 3 epochs

All three runs were tested on the same 50 held-out 1KGP exomes (1KGP labels, 10 per superpopulation) and on GIAB HG001–HG007 (NIST truth). GIAB labels represent the gold-standard benchmark calls, as the 1KGP labels likely miss many real variants (est. ~50% of exome indels).

## Run Summary

*Table 1: F1 per test set and call confidence (QUAL)*
| | Stock | Constant LR | Short Decay, Classifier Head | Long Decay, 6M params. |
|---|---|---|---|---|
| GIAB SNP F1 | 0.9888 | 0.9885 | 0.9887 | 0.9685 |
| GIAB INDEL F1 | 0.9567 | 0.9574 | 0.9579 | 0.7356 |
| 1KGP SNP F1 | 0.8994 | 0.9019 | 0.9014 | 0.9255 |
| 1KGP INDEL F1 | 0.4860 | 0.4892 | 0.4879 | 0.5742 |
| Median QUAL of PASS calls | 24.8 | ~10 | ~10 | ~14 |
| PASS Calls with QUAL <10 (GIAB/1KGP) | 0.5% / 0.5% | 19% / 45% | 26% / 54% | 21% / 17% |

**Tradeoffs:**
- Training only the classifier head preserves stock model performance, though QUAL scores degrade substantially v. the stock model
- Unfreezing more layers and increasing warm up time improved performance on 1KGP labels, but degraded performance on GIAB samples
- QUAL scores improved when more layers were unfrozen and training and warm-up time increased, yet there was still a substantial drop v. the stock model

## Setup

**Model**: DeepVariant 1.10 WES checkpoint, fine-tuned with some layers frozen (`train_frozen.py`). Batch 1024, SGD with momentum 0.9, EMA weights, peak learning rate 1e-4. The exported checkpoint is the one with the best validation F1. Calling used Parabricks 4.7.1.

*Table 2: Run Comparison*
| | Constant LR | Short Decay, Classifier Head | Long Decay, 6M params. |
|---|---|---|---|
| Trainable layers | head-only | head-only | head + mixed10 |
| Trainable params. | 6,147 | 6,147 | 6.08M |
| Epochs (steps) | 2 (48,256) | 2 (48,256) | 3 (72,448) |
| Warmup | none | 2,000 steps (1e-05 --> 1e-04) | 7,000 steps (1e-05 --> 1e-04) |
| Decay | none | 0.7 per 0.25 epoch (final ~8e-06) | 0.7 per 0.375 epoch (final ~8e-06) |
| Exported checkpoint (validation F1) | 43,520 (0.8907) | 43,520 (0.8898) | 72,448 (0.9368) |

**Data**: 1KGP exomes with 1KGP phase 2 GRCh38 labels on the exome targets, split by sample and balanced by superpopulation. All three runs used the same examples

*Table 3: Data Split*
| Set | Samples | Region | Truth | Examples |
|---|---|---|---|---|
| Train | 1,000 (200 each AFR/AMR/EAS/EUR/SAS) | whole exome | 1KGP labels | ~24.74M |
| Validation | 50 (10 per superpopulation) | whole exome | 1KGP labels | ~1.23M |
| Test, 1KGP | 50 (10 per superpopulation) | whole exome | 1KGP labels | – |
| Test, GIAB | HG001–HG007 | whole exome | NIST v4.2.1 | – |

**Scoring**: hap.py on each sample's own VCF across the whole exome (no joint genotyping), pooled over samples. Validation metrics during training are per-example genotype-class recall against the 1KGP labels, so they measure agreement with the labels, not with the benchmark results.

**Hardware**: 4xL40S GPUs

## Findings

### 1. Stock vs fine-tuned on the test sets

*Figure 1: pooled recall, precision and F1, stock vs each run (hap.py, whole exome, per-sample VCFs)* 
![](./comparison/compare_runs.png)

*Table 4: Per-run Comparison (fine-tuned models v. stock)*
| Test Set | Run | Recall | Precision | F1 | True Calls (TP) | False Calls (FP) |
|---|---|---|---|---|---|---|
| GIAB SNP | Constant LR, head-only | −0.0011 | +0.0004 | −0.0003 | −161 (−0.1%) | −56 (−16%) |
| | Short Decay, head-only | −0.0007 | +0.0005 | −0.0001 | −106 (−0.1%) | −70 (−20%) |
| | Long Decay, mixed10 + head | **−0.0295** | −0.0106 | **−0.0203** | −4,630 (−3.0%) | +1,598 (+457%) |
| GIAB INDEL | Constant LR, head-only | −0.0027 | +0.0045 | +0.0007 | −10 (−0.3%) | −16 (−39%) |
| | Short Decay, head-only |  −0.0014 | +0.0039 | +0.0012 | −5 (−0.1%) | −14 (−34%) |
| | Long Decay, mixed10 + head | **−0.3277** | −0.0366 | **−0.2211** | −1,231 (−35%) | +73 (+178%) |
| 1KGP SNP | Constant LR, head-only | −0.0023 | +0.0072 | +0.0025 | −2,292 (−0.3%) | −8,263 (−7.5%) |
| | Short Decay, head-only | −0.0019 | +0.0058 | +0.0020 | −1,928 (−0.2%) | −6,706 (−6.1%) |
| | Long Decay, mixed10 + head | +0.0049 | **+0.0475** | **+0.0261** | +4,707 (+0.5%) | −50,217 (−46%) |
| 1KGP INDEL | Constant LR, head-only | −0.0079 | +0.0116 | +0.0032 | −106 (−1.5%) | −518 (−6.0%) |
| | Short Decay, head-only | −0.0070 | +0.0086 | +0.0019 | −94 (−1.3%) | −405 (−4.7%) |
| | Long Decay, mixed10 + head |  −0.0524 | **+0.2769** | **+0.0882** | −704 (−9.9%) | −6,224 (−72%) |

(from [`delta_vs_stock.csv`](./comparison/delta_vs_stock.csv); absolute values in [`pooled_all_runs.csv`](./comparison/pooled_all_runs.csv))

**Head-only runs**: almost no change in performance, and the two LR schedules achieve nearly the same results
- On GIAB, every F1 is within +/-0.0012 of the stock model
- On 1KGP, F1 rises by 0.002–0.003, because the model drops a few true calls and more false ones
- Recall is slightly lower and precision slightly higher

**Mixed10 + Head run**: Diverging model performance on 1KGP and GIAB samples
- Against the 1KGP labels, the fine-tuned model clearly outperforms the stock model (SNP F1 +0.026, INDEL F1 +0.088), with almost all of the gain is precision (46% fewer false SNPs, 72% fewer false indels) 
- SNP recall also rises slightly on 1KGP samples (+0.005), but indel recall falls (−0.052)
- Against GIAB samples, the fine-tuned model is clearly worse, missing 4,630 more true SNPs (recall −0.030), a third of true indels (recall 0.927 --> 0.599), and adding about 1,600 false SNPs

### 2. Validation during Training

*Figure 2: Validation over Training by run (50 1KGP validation exomes, 1000G labels)*
![](./comparison/compare_tune.png)

*Table 5: Validation metrics at the first v. exported checkpoints*
| Run | Checkpoint (step) | Weighted F1 | Het recall | Hom-alt recall | Hom-ref recall |
|---|---|---|---|---|---|
| Constant LR, head-only | first (2,560) | 0.8875 | 0.9686 | 0.9852 | 0.6491 |
| | exported (43,520) | 0.8907 | 0.9652 | 0.9864 | 0.6604 |
| Short Decay, head-only | first (2,560) | 0.8871 | 0.9691 | 0.9849 | 0.6479 |
| | exported (43,520) | 0.8898 | 0.9666 | 0.9860 | 0.6558 |
| Long Decay, mixed10 + head | first (2,560) | 0.9104 | 0.9577 | 0.9758 | 0.7502 |
| | exported = last (72,448) | 0.9368 | 0.9769 | 0.9861 | 0.8085 |

(from [tune_summary.csv](./comparison/tune_summary.csv))

- **Head-only runs:** flat curves, with little to no change from stock
- Weighted F1 rises only from about 0.887 to 0.890 over 48k steps 
- Het recall drifts down slightly (0.969 --> 0.965–0.967), and hom-ref recall rises slightly (0.65 --> 0.66)
- The two schedules give nearly the same curves and both pick step 43,520. With only 6,147 trainable parameters
- The head settles within the first few checkpoint and moves little after that


**Mixed10 + Head run**: steady improvements in performance on 1KGP
- Weighted F1 rises from 0.910 to 0.937, and the best checkpoint is the last one, meaning longer training would likely improve performance further
- Most of the gain is hom-ref recall (0.750 --> 0.808), and the model learns to call more of the sites that the 1KGP labels mark hom-ref
- Het and hom-alt recall start below the head-only runs (0.958 and 0.976 at step 2,560) and then climb back to slightly above them (0.977 and 0.986)

### 3. Call Quality (QUAL) on Test Sets

*Figure 3: QUAL on the Test Sets*
![](./comparison/compare_qual.png)
*Left: % of each sample's PASS calls with QUAL < 10. Middle and right: median QUAL of true (TP) and false (FP) calls on GIAB, with 10th–90th percentile bars; dashed line = QUAL 10*

*Table 6: QUAL of PASS calls per test sample* 
| | Stock | Constant LR, head-only | Short Decay, head-only | Long Decay, mixed10 + head |
|---|---|---|---|---|
| Median QUAL per sample | 24.8 | 9.5–11.0 | 9.4–10.5 | 13.9–14.4 |
| % QUAL < 10, GIAB: mean (range) | 0.5% (0.5-0.6) | 19% (18–21) | 26% (25–29) | 21% (20–21) |
| % QUAL < 10, 1KGP: mean (range) | 0.5% (0.2–0.7) | 45% (32–63) | 54% (43–68) | 17% (15–18) |

(from [qual_per_sample_summary.csv](./comparison/qual_per_sample_summary.csv))

*Table 7: GIAB, true vs false calls: median QUAL, and the share kept by a QUAL cutoff* 
| Type | Model | Median QUAL, TP / FP | TP kept at QUAL >= 5 | TP kept at QUAL >= 10 | FP kept at QUAL >= 10 |
|---|---|---|---|---|---|
| SNP | stock | 24.8 / 24.3 | 100% | 100% | 93% |
| | Constant LR, head-only | 11.0 / 6.1 | 99.8% | 86.5% | 2.7% |
| | Short Decay, head-only | 10.5 / 6.6 | 99.9% | 79.0% | 3.2% |
| | Long Decay, mixed10 + head | 14.7 / 6.7 | 98.3% | 84.3% | 25.3% |
| INDEL | stock | 24.8 / 24.6 | 100% | 99.9% | 93% |
| | Constant LR, head-only | 10.5 / 5.4 | 98.7% | 64.7% | 4.0% |
| | Short Decay, head-only | 10.3 / 6.1 | 99.3% | 61.3% | 3.7% |
| | Long Decay, mixed10 + head | 8.6 / 5.7 | 81.0% | 39.6% | 26.3% |

(from [qual_tp_fp_all_runs.csv](./comparison/qual_tp_fp_all_runs.csv) and [qual_filter_all_runs.csv](./comparison/qual_filter_all_runs.csv))

- **Every fine-tuned run gives much lower QUAL than stock** (24.8), so a standard QUAL 10 filter, or GLnexus's DeepVariant preset, removes many real calls
- **Head-only: QUAL is compressed but well ranked**
     - QUAL range is approximately 4–13
     - On GIAB, false calls sit clearly lower than true ones (median about 6 vs 10.5–11)
     - At QUAL threshold 10, the filter removes about 97% of false calls but also 14–21% of true SNPs and 35–39% of true indels 
     - A cutoff of 5 keeps 99–100% of true calls and still removes about a quarter of false ones
     - The 2K-step warmup and decay schedule makes QUAL slightly lowe for the head-only (GIAB 26% vs 19% of calls below 10), 
- **`mixed10` + head : QUAL is less compressed, but the ranking is not improved on the test sets**
     - QUAL scores for true SNPs increased (median 14.7) and far fewer 1KGP calls fall below 10 (17% vs 45–54%).
     - But its false calls spread higher (90th percentile 14.6 for SNPs vs 9.0 for the head-only runs), and its true indels sit lower (median 8.6, 19% below 5)
     - A fixed cutoff would therefore degrade performance further; QUAL 10 keeps a quarter of its false calls, and even QUAL 5 drops 19% of its true indels.

*Figure 4: QUAL at each checkpoint (stock = step 0); TP-like/FP-like = the 1KGP label is a variant/hom-ref; line = median, band = 10th–90th percentile*
![](./comparison/compare_qual_by_step.png)

*NOTE: Not all samples are represented; the same 100k validation examples were used for this evaluation to conserve resources*

- **The drop happens before the first checkpoint in every run**; median QUAL of TP-like calls falls from 24.8 to 9.8–12.0 by step 2,560, even with a 2,000- or 7,000-step warmup
- **Head only: QUAL immediately drops then stays flat at about 10** for the rest of training, and the two schedules give approximately the same curve
- **`mixed10` + head: true and false calls drift apart.** TP-like calls rise from 12.0 to 14.5 while FP-like calls fall from 11.2 to 8.3. On the validation set, which uses the same labels as training, this looks like better separation; on GIAB, it doesn't translate into a better cutoff (Table 7)

## Next Steps
1. **Evaluate results with extended warmup/decay time on classifier head only** (priority; ~6-10 GPU-hours)
2. **Assess single-silo performance for comparison** (stretch goal; ~15-20 GPU-hours)

