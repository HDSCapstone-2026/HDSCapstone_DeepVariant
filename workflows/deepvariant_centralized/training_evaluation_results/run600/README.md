# Fine-tuning Results (WES): (1000-exome run) head-only

-  The DeepVariant 1.10 WES model was finetuned on 1000Genomes exomes (1KGP labels), training only the final classification layer, and tested it against stock on 50 held-out 1KGP exomes (1KGP truth; 10 samples per superpopulation) and on GIAB HG001–HG007 (NIST truth). 
-  **Staging run summary:** 
     -  1000 training exomes (200 per superpopulation), 48,256 steps (2 epochs); the exported checkpoint is from step 43,520 (best validation F1)
     -  Head-only finetuning does not substantively impact model performance, even with 6x the training data and steps of the 150-exome run; GIAB F1 is unchanged (SNP 0.9885 v. 0.9888, INDEL 0.9574 v. 0.9567)
     -  On 1KGP, the finetuned model makes ~1% fewer calls, primarily dropping false calls (SNP F1 rises slightly 0.9009 v. 0.8994). Unlike training all layers, there was no meaningful recall loss (SNP recall -0.0002). 
-  However, the finetuned model is **still much less confident in its calls** (median QUAL 24.8 v. ~10)
     -  About 45% of of its 1KGP PASS calls and 19% of its GIAB PASS calls have QUAL <10, compared with 54% and 41% in the 150-exome run 
     -  Standard joint genotyping with GLnexus would still drop about half of calls, however evidence from the extended training run may suggest that this issue starts to diminish after the warm-up stage
-  The pipeline runs end to end on  40xL40S GPUs in 22h40min
     -  Downloads for this run were conducted on a CPU-only instance nearer to the EBI servers, substantially increasing download speeds (total ~884G for 630 exomes; transferring this data took ~10 hours)
     - Example generation (for the new exomes) took the majority of the time, but will not need to be repeated

## Setup

**Model:** DeepVariant 1.10 WES checkpoint, classifier head only trainable (frozen through `mixed10`, ~6,000 params out of 21.8M total params), lr 1e-4, batch 1024, 2 epochs, EMA, best checkpoint by validation F1. Calling with Parabricks 4.7.1.

**Data (1KGP exomes, phase 3 GRCh38 labels, exome targets), split 90/5/5 by superpopulation:**

| Set | Samples | Region | Truth | Examples |
|---|---|---|---|---|
| Train | 1,000 (200 each AFR/AMR/EAS/EUR/SAS) | whole exome | 1KGP labels | ~24.74M |
| Validation | 50 (10 per superpopulation) | whole exome | 1KGP labels | ~1.23M |
| Test, 1KGP | 50 (10 per superpopulation) | whole exome | 1KGP labels | – |
| Test, GIAB | HG001–HG007 | whole exome | NIST v4.2.1 | – |

**Scoring:** hap.py on each sample's own VCF (no joint genotyping), pooled over samples.

## Findings

### 1. Stock vs fine-tuned on the test sets

*Figure 1: pooled recall, stock vs fine-tuned (1KGP test and GIAB)*
![](./run600_recall.png)

*Table 1: pooled results, stock v. fine-tuned* (from [run600_pooled.csv](./run600_pooled.csv))

| Test set (truth) | SNP recall | SNP precision | SNP F1 | INDEL recall | INDEL precision | INDEL F1 |
|---|---|---|---|---|---|---|
| 1KGP (50 exomes, 1KGP) | -0.0023 | +0.0072 | +0.0025 | -0.0079 | +0.0116 | +0.0032 |
| GIAB HG001–007 (NIST) | -0.0011 | +0.0004 | -0.0003 | -0.0027 | +0.0045 | +0.0007 |

-  **Head-only fine-tuning barely changes the model** 
     - On GIAB (NIST truth), the change is F1 is not meaningfully different for SNPs (0.9885 v. 0.9888) and indels (0.9574 v. 0.9567). 
     - On the 1KGP test exomes it is the same or very slightly higher (SNP 0.9019 v. 0.8994, INDEL 0.4892 v. 0.4860).
-  The fine-tuned model drops a few true calls and more false ones:
     -  **1KGP**: 2,292 fewer true SNPs and 8,263 fewer false SNPs; 106 fewer true indels and 518 fewer false indels; slightly lower recall and slightly higher precision
     -  **GIAB**: 161 fewer true SNPs and 56 fewer false SNPs; 10 fewer true indels and 16 fewer false indels. Both are under 0.1% of calls, within sample-to-sample noise; F1 is effectively unchanged
-  Compared with the 150-exome run, the shift is in the same direction, only slightly larger: (+0.0025 v. +0.0015)
-  The 1KGP labels are incomplete (expected) 
     -  Stock indel precision is 0.45 against 1KGP labels but 0.99 against NIST
     -  Most "false" indels on 1KGP are likely real variants missing from the labels, **absolute 1KGP numbers understate both models**
- Per-sample values: [happy_run600_1kgp.csv](./happy_run600_1kgp.csv), [happy_run600_giab.csv](./happy_run600_giab.csv).

### 2. Validation during training

*Figure 2: validation recall per class at each checkpoint*
![](./tune_run600_recall.png)

- The curves are essentially flat for the whole run, indicating very little change from the stock model even after 48K steps
     - Het recall slightly decreases from 0.969 at step 2,560 to 0.965 at step 48,256
     - Hom-alt recall stays the same at ~0.985-0.986
     - Hom-ref recall increases slightly, from 0.649 --> 0.660
     - Weighted F1 increases from 0.8875 to 0.8907, with the highest value being exported at step 43,520
- Note: validation uses 1KGP labels, so hom-ref recall is understated; (compare the shape, not the level)
- Numbers: [tune_run600.csv](./tune_run600.csv).

Hardware: Brev, 4xL40S GPU

### 3. Call confidence and joint genotyping

*Table 3: PASS calls and their QUAL, per-sample VCFs (57 test samples: 50 1KGP + GIAB HG001–HG007)*

| Model | PASS calls per sample| PASS calls with QUAL < 10 | Median QUAL |
|---|---|---|---|
| Stock | 17,300–28,000 | 66–181 per sample (0.2–0.7%) | 24.8 |
| Finetuned | 17,100–27,600 | 4,600–14,600 per sample (18–63%) | 9.5–11.0 |

-  The finetuned model calls almost exactly the same variants as stock (Finding 1), but its median QUAL drops from 24.8 to about 10, and **nearly half its PASS calls fall below QUAL 10**, which has implications for joint genotyping
- GIAB samples are much less impacted by this drop in confidence (18-21% QUAL scores < 10) as compared to 1KGP samples (32-63% QUAL scores < 10)
-  GLnexus' standard DeepVariant preset discards alleles below a quality ~10, meaning it would drop almost half of the finetuned model's real calls 
- More training reduced the drop in QUAL score but did not completely prevent it
     -  In the 150-exome run, the means were 41% for GIAB and 54% for 1KGP
-  **This may be due to real variants missing from the 1KGP labels are trained as hom-ref, pushing the model to be less certain about every variant call**
- Per-sample values: [qual_run600.csv](./qual_run600.csv)

### 4. QUAL Distribution

*Figure 3: QUAL of PASS calls inside the evaluation regions, split by hap.py status (TP/FP), stock v. fine-tuned; dashed line = QUAL 10*
![](./qual_dist/qual_hist_run600.png)

*Table 4: median QUAL, and share of true calls a QUAL >= 10 filter would remove* 
(from [qual_summary.csv](./qual_dist/qual_summary.csv) and [qual_filter_effect.csv](./qual_dist/qual_filter_effect.csv))

| Test set, type | Stock median QUAL, TP/FP| Fine-tuned median QUAL, TP / FP | True calls lost at QUAL 10, stock/fine-tuned | False calls removed at QUAL 10, stock/fine-tuned |
|---|---|---|---|---|
| GIAB SNP | 24.8/24.3 | 11.0/6.1 | 0.0% / 13.5% | 6.6% / 97.3% |
| GIAB INDEL | 24.8/24.6 | 10.5 / 5.4 | 0.1% / 35.3% | 7.3% / 96.0% |
| 1KGP SNP | 24.8/24.8 | 10.3 / 9.3 | 0.1% / 40.0% | 2.1% / 64.9% |
| 1KGP INDEL | 24.8/24.8 | 9.7 / 8.9 | 0.5% / 55.8% | 2.1% / 69.2% |

- The fine-tuned QUAL is miscalibrated, but it ranks calls more meaningfully than the stock model
     - Stock gives almost every call QUAL ~25, true or false, so quality scores barely differentiate errors from real variants
     - The fine-tuned model compresses QUAL into a narrow band, (~4–13), with almost no calls above 15
     - Within that band, false calls sit clearly lower: on GIAB, the median is 5-6 for false calls vs 10.5–11 for true ones.
- At a fixed QUAL 10 cutoff, (the usual default and roughly what GLnexus DeepVariant preset applies): 
     - Removes almost all fine-tuned false calls on GIAB
     - Also removes 13.5% of real SNPs and 35% of real indels
     - On 1KGP, where the labels are incomplete, the separation is weaker.
- At QUAL == 5, the fine-tuned model keeps 99.8% of true GIAB SNPs and 98.7% of true indels, and s**till removes about a quarter of its false calls**
- The drop happens at the very start of training. We scored the same validation examples with every saved checkpoint and computed QUAL from the predicted probabilities (this is a preliminary trial on 2,000 examples; the 100k-example run is pending)
- The median QUAL of correctly called variants f**alls from 24.8 for stock to 9.5 at the first checkpoint (step 2,560)**
     - Quality scores then increase gradually over training, to about 10.0 by step 48,256, as **the share below 10 falls from 62% to 49% for 1KGP**

## Interpretation

1.  Training only the classifier head on 1KGP labels does not reproduce the recall loss seen when all layers train
2.  Scaling up the cohort size and training steps did not meaningfully change the outcome of previous experiments. 
     -  48K training steps achieved essentially the same results as previous runs; model performance neither improved nor degraded the stock model
     -  Further training with only the classifier head unfrozen may not yield improved performance, but may improve the QUAL scores (to be determined)
3.  The shift towards fewer, more precise calls is consistent with 1KGP labels, which under-call real variants
4.  Fine-tuned calls are usable per-sample, but joint genotyping needs either a GLnexus preset without a quality filter or a recalibrated QUAL

## Next steps

1.  Unfreeze one more block (`mixed9`) on this same split
     -  More training did not alter performance, and we may see more gains from allowing more parameters to change
2.  Centralized v. Federated Comparison
3. Joint genotyping
     -  Explore drop in QUAL score; longer training may be needed
     -  Run GLnexus with the `DeepVariant` and `DeepVariant_unfiltered` presets to measure the loss and confirm the unfiltered preset prevents the drop in performance
     -  Assess feasibiltiy of `DeepVariant_unfiltered` v. recalibrating the finetuned QUAL

## Files

- [run_notes.txt](./run_notes.txt): run name, git commit, task counts, freezing, example counts, exported checkpoint
- [happy_stage_brev.csv](./happy_run600.csv): hap.py per sample, both models, both test sets
- [stage_brev_pooled.csv](./run600_pooled.csv): pooled numbers behind Figure 1 and Table 1
- [tune_stage_brev.csv](./tune_run600.csv): validation metrics at each checkpoint
- [timing_stage_brev.csv](./timing_run600.csv): time and memory per step
