# Fine-tuning Results (WES): (150-exome run) head-only

-  The DeepVariant 1.10 WES model was finetuned on 1000Genomes exomes (1KGP labels), training only the final classification layer, and tested it against stock on 50 held-out 1KGP exomes (1KGP truth; 10 samples per superpopulation) and on GIAB HG001–HG007 (NIST truth). 
-  **Staging run summary:** 
     -  150 training exomes, 7,808 steps; the exported checkpoint is from step 7,680 (best validation F1)
     -  Head-only finetuning does not substantively impact model performance at this scale; GIAB F1 is unchanged (SNP 0.9888 for both models, INDEL 0.9573 v. 0.9567)
     -  On 1KGP, the finetuned model makes ~1% fewer calls, primarily dropping false calls (SNP F1 rises slightly 0.9009 v. 0.8994). Unlike training all layers, there was no recall loss. 
-  However, the finetuned model is much less confident in its calls (median QUAL 24.8 v. ~10), meaning standard joint genotyping with GLnexus would drop about half of them
-  The pipeline runs end to end on  40xL40S GPUs, with downloads and label extraction creating the greatest bottleneck in runtime

## Setup

**Model:** DeepVariant 1.10 WES checkpoint, classifier head only trainable (frozen through `mixed10`, {trainable params}), lr 1e-4, batch 1024, 2 epochs, EMA, best checkpoint by validation F1. Calling with Parabricks 4.7.1.

**Data (1KGP exomes, phase 3 GRCh38 labels, exome targets), split 90/5/5 by superpopulation:**

| Set | Samples | Region | Truth | Examples |
|---|---|---|---|---|
| Train | 150 (74 AFR, 73 AMR, 1 each EAS/EUR/SAS) | whole exome | 1KGP labels | ~4.021M |
| Validation | 50 (25 AFR, 25 AMR) | whole exome | 1KGP labels | ~1.315M |
| Test, 1KGP | 50 | whole exome | 1KGP labels | – |
| Test, GIAB | HG001–HG007 | whole exome | NIST v4.2.1 | – |

**Scoring:** hap.py on each sample's own VCF (no joint genotyping), pooled over samples.

## Findings

### 1. Stock vs fine-tuned on the test sets

*Figure 1: pooled recall, stock vs fine-tuned (1KGP test and GIAB)*
![](./small_150_recall.png)

*Table 1: pooled results, stock v. fine-tuned* (from [stage_brev_pooled.csv](./stage_brev_pooled.csv))

| Test set (truth) | SNP recall | SNP precision | SNP F1 | INDEL recall | INDEL precision | INDEL F1 |
|---|---|---|---|---|---|
| 1KGP (50 exomes, 1KGP) | -0.0020 | +0.0049 | +0.0015 | -0.0063 | +0.0080 | +0.0018 |
| GIAB HG001–007 (NIST) | -0.0002 | +0.0002 | 0.0000 | -0.0013 | +0.0028 | +0.0006 |

-  **Head-only fine-tuning barely changes the model** 
     - On GIAB (NIST truth), F1 is the same to three decimals for SNPs (0.9888 v. 0.9888) and indels (0.9573 v. 0.9567). 
     - On the 1KGP test exomes it is the same or very slightly higher (SNP 0.9009 v. 0.8994, INDEL 0.4878 v. 0.4860).
-  The fine-tuned model drops a few true calls and more false ones:
     -  **1KGP**: 1,942 fewer true SNPs and 5,674 fewer false SNPs; 85 fewer true indels and 374 fewer false indels; slightly lower recall and slightly higher precision
     -  **GIAB**: 84 fewer true SNPs and 68 fewer false SNPs; 5 fewer true indels and 10 fewer false indels. Both are under 0.1% of calls, within sample-to-sample noise; F1 is effectively unchanged
-  The 1KGP labels are incomplete (expected) 
     -  Stock indel precision is 0.45 against 1KGP labels but 0.99 against NIST
     -  Most "false" indels on 1KGP are likely real variants missing from the labels, **absolute 1KGP numbers understate both models**
- Per-sample values: [happy_stage_brev_1kgp.csv](./happy_stage_brev_1kgp.csv), [happy_stage_brev_giab.csv](./happy_stage_brev_giab.csv).

### 2. Validation during training

*Figure 2: validation recall per class at each checkpoint*
![](./tune_small_150_recall.png)

- The curves are essentially flat for the whole run, indicating very little change from the stock model
     - Het recall slightly decreases from 0.970 at step 512 to 0.968 at step 7,808
     - Hom-alt recall stays the same at ~0.985-0.986
     - Hom-ref recall increases slightly, from 0.640 --> 0.653
     - Weighted F1 increases from 0.8890 to 0.8914, with the highest value being exported at step 7,680
- Note: validation uses 1000G labels, so hom-ref recall is understated; compare the shape, not the level.
- Numbers: [tune_small_150.csv](./tune_small_150.csv).

Hardware: Brev, 4xL40S GPU

### 3. Call confidence and joint genotyping

*Table 3: PASS calls and their QUAL, per-sample VCFs (57 test samples: 50 1KGP + GIAB HG001–HG007)*

| Model | PASS calls per sample| PASS calls with QUAL < 10 | Median QUAL |
|---|---|---|---|
| Stock | 17,300–28,000 | 66–181 per sample (0.2–0.7%) | 24.8 |
| Finetuned | 17,100–27,700 | 9,500–15,400 per sample (39–64%) | 9.5–10.3 |

-  The finetuned model calls almost exactly the same variants as stock (Finding 1), but its median QUAL drops from 24.8 to about 10, and **approximately half its PASS calls fall below QUAL 10**, which has implications for joint genotyping
- GIAB samples are less impacted by this drop in confidence (39-46% QUAL scores < 10) as compared to 1KGP samples (44-46% QUAL scores < 10)
-  GLnexus' standard DeepVariant preset discards alleles below a quality ~10, meaning it would drop about half of the finetuned model's real calls 
-  **This may be due to real variants missing from the 1KGP labels are trained as hom-ref, pushing the model to be less certain about every variant call**
- Per-sample values: [qual_small_150.csv](./qual_small_150.csv)

## Interpretation

1.  Training only the classifier head on 1KGP labels does not reproduce the recall loss seen when all layers train
2.  At this scale (150 training exomes, 7,808 steps, 2 epochs)  finetuning neither improves nor degrards the stock model 
3.  The shift towards fewer, more precise calls is consistent with 1KGP labels, which under-call real variants
4.  Fine-tuned calls are usable per-sample, but joint genotyping needs either a GLnexus preset without a quality filter or a recalibrated QUAL

## Next steps

1.  Full-cohort run (~2,375 training exomes) on a 4-GPU Brev instance in Seoul (est. runtime ~2 additional days)
     -  Since the head-only training stayed flat at this scale, we may try unfreezing one more block (mixed9), which moved SNP precision slightly in earlier tests
2.  Move CRAM downloads to cheaper, CPU-only instance in Europe (minimize download time from EBI servers in UK), and then transfer downloaded CRAMS to 4-GPU instance
3. Joint genotyping
     -  Run GLnexus with the `DeepVariant` and `DeepVariant_unfiltered` presets to measure the loss and confirm the unfiltered preset prevents the drop in performance
     -  Assess feasibiltiy of `DeepVariant_unfiltered` v. recalibrating the finetuned QUAL

## Files

- [run_notes.txt](./run_notes.txt): run name, git commit, task counts, freezing, example counts, exported checkpoint
- [happy_stage_brev.csv](./happy_small_150.csv): hap.py per sample, both models, both test sets
- [stage_brev_pooled.csv](./small_150_pooled.csv): pooled numbers behind Figure 1 and Table 1
- [tune_stage_brev.csv](./tune_small_150.csv): validation metrics at each checkpoint
- [timing_stage_brev.csv](./timing_small_150.csv): time and memory per step
