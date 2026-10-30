# Fine-tuning Results (WES): (staging test) head-only

-  The DeepVariant 1.10 WES model was finetuned on 1000Genomes exomes (1KGP labels), training only the final classification layer, and tested it against stock on 5 held-out 1KGP exomes (1KGP truth) and on GIAB HG001–HG007 (NIST truth). 
-  **Staging run summary:** 
     -  25 training exomes, ~950 steps 
     -  Head-only finetuning neither does not substantively impact model performance at this scale; GIAB F1 is unchanged (SNP 0.989, INDEL 0.957 for both models)
     -  On 1KGP, the finetuned model makes slightly fewer calls, primarily dropping false calls (SNP F1 0.9206 v. 0.9211). Unlike training all layers, there was no recall loss. 
-  However, the finetuned model is much less confident in its calls (median QUAL 24.8 v. ~10), meaning standard joint genotyping with GLnexus would drop about half of them
-  The pipeline runs end to end on one L40S GPU, with downloads and label extraction creating the greatest bottleneck in runtime

## Setup

**Model:** DeepVariant 1.10 WES checkpoint, classifier head only trainable (frozen through `mixed10`, {trainable params}), lr 1e-4, batch 1024, 2 epochs, EMA, best checkpoint by validation F1. Calling with Parabricks 4.7.1.

**Data (1KGP exomes, phase 3 GRCh38 labels, exome targets), split 90/5/5 by superpopulation:**

| Set | Samples | Region | Truth | Examples |
|---|---|---|---|---|
| Train | 25 | whole exome | 1KGP labels | 485,866 |
| Validation | 5 | whole exome | 1KGP labels | 124,931 |
| Test, 1KGP | 5 | whole exome | 1KGP labels | – |
| Test, GIAB | HG001–HG007 | whole exome | NIST v4.2.1 | – |

**Scoring:** hap.py on each sample's own VCF (no joint genotyping), pooled over samples.

## Findings

### 1. Stock vs fine-tuned on the test sets

*Figure 1: pooled recall, stock vs fine-tuned (1KGP test and GIAB)*
![](./stage_brev/stage_brev_recall.png)

*Table 1: pooled results, stock v. fine-tuned* (from [stage_brev_pooled.csv](./stage_brev_pooled.csv))

| Test set (truth) | SNP recall | SNP precision | INDEL recall | INDEL precision |
|---|---|---|---|---|
| 1KGP (5 exomes, 1KGP) | -0.0010 | +0.0019 | -0.0045 | +0.0039 |
| GIAB HG001–007 (NIST) | -0.0002 | +0.0002 | -0.0014 | +0.0011 |

-  **Head-only fine-tuning barely changes the model.** On GIAB (NIST truth), F1 is the same to three decimals for SNPs (0.9888 v. 0.9888) and indels (0.9567 v. 0.9565). On the 1KGP test exomes it is the same or very slightly higher (SNP 0.9206 v. 0.9211, INDEL 0.4956 v. 0.4964).
-  The fine-tuned model drops a few true calls and more false ones:
     -  **1KGP**: 101 fewer true SNPs and 234 fewer false SNPs; 6 fewer true indels and 23 fewer false indels.
     -  **GIAB**: 33 fewer true SNPs and 29 fewer false SNPs; 5 fewer true indels and 4 fewer false indels. These are about 0.1% of calls, within sample-to-sample noise.
-  The 1KGP labels are incomplete (expected) 
     -  Stock indel precision is 0.44 against 1KGP labels but 0.99 against NIST
     -  Most "false" indels on 1KGP are likely real variants missing from the labels, **absolute 1KGP numbers understate both models**
- Per-sample values: [happy_stage_brev_1kgp.csv](./happy_stage_brev_1kgp.csv), [happy_stage_brev_giab.csv](./happy_stage_brev_giab.csv).

### 2. Validation during training

*Figure 2: validation recall per class at each checkpoint*
![](./stage_brev/tune_stage_brev_recall.png)

- Shape of the curve (flat / rising / falling), best step, and what het/hom-alt recall did.
- Note: validation uses 1000G labels, so hom-ref recall is understated; compare the shape, not the level.
- Numbers: [tune_stage_brev.csv](./tune_stage_brev.csv).

One line on hardware (Brev, 1× L40S) and wall-clock time.

### 3. Call confidence and joint genotyping

*Table 3: PASS calls and their QUAL, per-sample VCFs (12 test samples: 5 1KGP + GIAB HG001–HG007)*

| Model | PASS calls per sample| PASS calls with QUAL < 10 | Median QUAL |
|---|---|---|---|---|
| Stock | 22,100–27,700 | 77–146 per sample (0.3–0.6%) | 24.8 |
| Finetuned | 22,000–27,500 | 11,761–14,328 per sample (47–55%) | 9.9–10.0 |

-  The stock and finetuned models produce the same calls, but with much lower confidence 
-  The finetuned model calls almost exactly the same variants as stock (Finding 1), but its median QUAL drops from 24.8 to about 10, and **approximately half its PASS calls fall below QUAL 10**, which has implications for joint genotyping
-  GLnexus' standard DeepVariant preset discards alleles below a quality ~10, meaning it would drop about half of the finetuned model's real calls 
-  This may be due to real variants missing from the 1KGP labels are trained as hom-ref, pushing the model to be less certain about every variant call

## Interpretation

1.  Training only the classifier head on 1KGP labels does not reproduce the recall loss seen when all layers train
2.  On a small subsample (25 training exomes, ~950 steps, 2 epochs)  finetuning does not improve on stock model 
3.  The shift towards fewer, more precise calls is consistent with 1KGP labels, which under-call real variants
4.  Fine-tuned calls are usable per sample, but joint genotyping needs either a GLnexus preset without a quality filter or a recalibrated QUAL

## Next steps

1.  Full-cohort run (~2,375 training exomes, ~100× the staging data) on a 4-GPU Brev instance ( est. runtime ~2 days)
     -  If head-only stays flat at full scale, try unfreezing one more block (mixed9), which moved SNP precision slightly in earlier tests
2.  Speed up label extraction before scaling
     -  ExtractTruth (~14 min/sample) would take about 550 CPU-hours at full scale 
     -  Subsetting each chromosome's 1KGP VCF to the exome targets once, then pulling samples may decrease overall runtime
3. Joint genotyping
     -  Run GLnexus with the `DeepVariant` and `DeepVariant_unfiltered` presets to measure the loss and confirm the unfiltered preset prevents the drop in performance
     -  Assess feasibiltiy of `DeepVariant_unfiltered` v. recalibrating the finetuned QUAL

## Files

- [run_notes.txt](./run_notes.txt): run name, git commit, task counts, freezing, example counts, exported checkpoint
- [happy_<label>.csv](./happy_stage_brev.csv): hap.py per sample, both models, both test sets
- [<label>_pooled.csv](./stage_brev_pooled.csv): pooled numbers behind Figure 1 and Table 1
- [tune_<label>.csv](./tune_stage_brev.csv): validation metrics at each checkpoint
- [timing_<label>.csv](./timing_stage_brev.csv): time and memory per step
- [model/](./model/): best checkpoint, ONNX, TensorRT engine, dataset configs
- [logs/](./logs/): Nextflow traces, reports and log
