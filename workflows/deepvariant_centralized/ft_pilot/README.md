# Finetuning Results (WES)

Two experiments so far, both fine-tuning DeepVariant 1.10's WES model on 1000 Genomes (1KGP) labels:
- **Part 1, Pilot:** all layers trainable, tested on GIAB.
- **Part 2, Frozen layers:** most of the network frozen, with a 1KGP train/validation/test split.

With all layers trainable, fine-tuning on the 1KGP labels lowers recall, most of all for indels. Freezing most of the network removes almost all of that loss. Joint genotyping with GLnexus exaggerates the loss for every fine-tuned model, so models are compared on per-sample calls.

## Part 1: Pilot Setup (All layers trainable)

**Training:** 
- 5 1000 Genomes exomes, one per superpopulation (AFR, AMR, EAS, EUR, SAS), trained on chr1–19. 
- Labels come from the 1000G phase 3 GRCh38 callset (20190312 release), restricted to the [1000G exome targets](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/working/20190125_coords_exon_target/).

**Tuning (checkpoint selection):** GIAB HG002, chr21–22, NIST v4.2.1 truth.

**Testing:** 
- All seven GIAB samples (HG001–HG007), chr20 exome, scored with hap.py against NIST v4.2.1 GIAB samples.
- The model starts from the stock DeepVariant 1.10 WES checkpoint, with learning rate 1e-4, 20 epochs and EMA. 
- Calling uses Parabricks v4.7.1-1

## Findings

1. **The fine-tuned model has lower recall than stock on every test sample**

*Figure 1*
![./pilot_summary.png](./pilot_summary.png)

*Table 1: Stock v. Finetuned Recall*
|               | SNP Recall  | INDEL Recall |
| ------------- | ----------- | ------------ |
| **Stock**     | 0.985–0.995 | 0.910–1.00   |
| **Finetuned** | 0.940–0.980 | 0.210–0.560  |
| **Pooled (7 samples)** | stock 0.991 --> finetuned 0.955 | stock 0.963 --> finetuned 0.305 |


- Precision stays at about 1.0 for both models. 
- The *finetuned model makes fewer calls* (84 missing calls v. stock), so it is missing real variants rather than calling false ones. 
- Indel performance is poorest (3–5 indel calls per sample, v. 9-14 true indels). 
- See [happy_pilot.csv](./happy_pilot.csv) for full results.

2. **Training begins to drop from the first evaluation**

*Figure 2*
![./tune_per_class_recall.png](./tune_per_class_recall.png)

- The weighted F1 on validation data is highest at the first evaluation (0.981, step 128). 
- Weighted F1 decreased to about 0.94 by step ~700 and plateaus.
- In the [per-class validation metrics](./tune_per_class.csv), het recall drops from 0.968 to 0.907, and hom-alt recall from 0.979 to about 0.922, while precision stays at 0.99–1.0.

3. **The 1KGP labels miss many real variants, especially indels**

- NA12878 is both a 1KGP sample and GIAB HG001, so 1KGP variant calls were compared with GIAB truth on chr20 for this sample (within the 1KGP exome targets and the GIAB confident regions)
- Results: (see [label_qc_counts.csv](./label_qc_counts.csv))
    - SNPs: 774 of 840 NIST variants are in the labels (**recall = 0.92**).
    - Indels: 30 of 48 (**recall = 0.63**).
    - The 1KGP labels contain only 3 variants GIAB lacks (all indels), so label precision is high.
    - **Of the 84 missed variants, 76 are absent from the 1000G callset entirely, and 8 are present but genotyped 0|0 for NA12878**.

**Interpretation:** Since the SNP validation-set recall approaches and plateaus near the 1KGP VCF recall, and indel performance (where 1KGP differs most from GIAB calls) drops substantially, the model is learning to align with the 1KGP calls rather than improving performance.

## Limitations

- **This is a pilot:** 5 training samples, and only 1 chromosome for testing (~550 SNPs and only 9–14 indels per sample, so the indel metrics may be noisy).
- The 1KGP variant call quality check was based on the assessment of only 1 sample (NA12878 is the only GIAB sample in the 1KGP callset) on chr20, and therefore the **recall may not be representative of the true difference between 1KGP and GIAB variant calls**.

Next we tested whether limiting *how much* of the network trains would prevent the drop (Part 2).

## Part 2: Fine-tune with Frozen layers on 1KGP split

### Setup

**Data split (all 1KGP, 1000G labels, exome targets):**
- **Train:** 20 exomes, 4 per superpopulation, chr1–19.
- **Validation:** chr21–22 from 5 of the training samples, 1 per superpopulation.
- **Test:** 10 held-out exomes, 2 per superpopulation, chr20.

**Freezing:** DeepVariant's InceptionV3 is frozen up to a named block, using a small wrapper (`train_frozen.py`) around DeepVariant's own trainer.

| Run | Frozen through | Trainable parameters |
|---|---|---|
| Pilot (Part 1) | nothing | 21.8M (all) |
| mixed9 | mixed9 | 6.1M |
| mixed10 | mixed10 | ~6,000 (final classification layer only) |

Everything else is the same as Part 1: learning rate 1e-4, batch size 1024, EMA, best checkpoint by validation F1, Parabricks 4.7.1 calling.

**Two ways of scoring.** Every model is scored on its own per-sample VCF (straight from Parabricks) and on the VCF extracted after GLnexus joint genotyping. Per-sample scores measure the model. Finding 2 explains why the two differ.

## Findings

1. **Per sample, freezing removes most of the loss.**

*Figure 3: pooled recall, stock vs fine-tuned, per-sample VCFs*
![./persample_recall.png](./persample_recall.png)


*Table 2: pooled per-sample results, stock → fine-tuned*
| Run (test set, truth) | SNP recall | SNP precision | INDEL recall | INDEL precision |
|---|---|---|---|---|
| **Pilot**, all layers (7 GIAB, NIST) | 0.991 --> 0.982 | 0.999 --> 0.9995 | 0.963 --> 0.817 (79 --> 67 of 82) | 0.975 --> 0.985 |
| **mixed9** (10 1KGP, 1000G) | 0.940 --> 0.942 | 0.937 --> 0.945 | 0.573 --> 0.494 (51 --> 44 of 89) | 0.622 --> 0.677 |
| **mixed10** (10 1KGP, 1000G) | 0.940 --> 0.940 | 0.937 --> 0.938 | 0.573 --> 0.562 (51 --> 50 of 89) | 0.622 --> 0.625 |

- With all layers trainable, the model misses twice as many SNPs as stock (70 vs 34) and five times as many indels (15 vs 3), measured against NIST truth.
- With layers frozen through mixed9, SNP F1 is slightly *higher* than stock (0.944 vs 0.939): 10 more true positives and 42 fewer false positives. It finds 7 fewer indels but also makes 10 fewer false indel calls.
- Training the classifier head only, the model is effectively unchanged from stock.


2. **Joint genotyping (GLnexus) exaggerates the loss.**

*Figure 4: the same comparison after GLnexus*
![./compare_tune.png](./compare_tune.png)


| Fine-tuned recall, after GLnexus vs per sample | SNP | INDEL |
|---|---|---|
| Pilot | 0.955 vs 0.982 | 0.305 vs 0.817 |
| mixed9 | 0.895 vs 0.942 | 0.090 vs 0.494 |
| mixed10 | 0.030 vs 0.940 | 0.000 vs 0.562 |

- Stock scores the same both ways. Fine-tuned models make the same calls but with lower confidence: 
    - 470 of mixed10's 500 PASS calls on HG00120 have QUAL < 10 (mixed9: 76 of 500)
    - GLnexus' `DeepVariant` preset drops alleles below ~10, meaning those calls disappear from the joint VCF.
- The large drops reported for the pilot (Table 1) were partly real and partly due to filtering.

3. **Freezing also keeps the validation curve flat.**

*Figure 5: validation recall during training, all three runs*
![./compare_recall.png](./compare_recall.png)

- With all layers trainable, validation het recall fell from 0.968 to 0.907. Frozen, it stays flat at about 0.95 (mixed9) and 0.963 (mixed10).
- The validation sets differ (pilot: GIAB with NIST labels; frozen runs: 1KGP with 1000G labels), so compare curve shapes, not levels. The frozen runs' validation F1 (about 0.89) is lower mainly because the 1000G labels miss real variants, which then count against the model (hom-ref recall about 0.68).

**Interpretation:**
- With all layers trainable, fine-tuning on 1KGP labels really does lower recall, mostly for indels. That fits the label explanation in Part 1.
- Freezing most of the network prevents almost all of that loss. mixed9 even improves SNP precision slightly against the 1KGP labels.
- Fine-tuning also lowers call confidence, which has implications for joint-genotyping

## Limitations (Part 2)
- The 1KGP test uses 1KGP labels as truth, so both models are measured against incomplete labels, and stock's absolute numbers are understated (stock SNP recall 0.94 here vs 0.99 on GIAB/NIST). Compare models with each other, not with Part 1.
- Indel counts are small: 89 pooled over 10 samples, so differences of a few indels are within noise.
- The GLnexus confidence check (QUAL < 10) was done on one sample (HG00120). The per-sample vs joint comparison covers all samples.

## Next steps
1. **GIAB test (HG001–HG007, NIST truth) for mixed9**, scored both per sample and after GLnexus. This is the test that shows whether frozen fine-tuning improves on stock.
2. **Fix the confidence loss for joint genotyping:** either use GLnexus's `DeepVariant_unfiltered` preset, or recalibrate QUAL after fine-tuning.

## Additional Files 
- [happy_pilot.csv](./happy_pilot.csv): hap.py results for all 7 GIAB samples, with stock model and fine-tuned model results
- [tune_per_class.csv](./tune_per_class.csv): Validation set metrics at each checkpoint
- [label_qc_counts.csv](./label_qc_counts.csv): NA12878 1KGP labels vs GIAB by variant type
- [label_misses_gt_in_1000G.txt](./label_misses_gt_in_1000G.txt): how the 84 missed variants appear in the 1KGP callset (only 8/84 missing variants appeared in 1KGP labels)
- [train_samples_1kg.tsv](./train_samples_1kg.tsv), [train_manifest.csv](./train_manifest.csv), [manifest.csv](./manifest.csv): pilot training, validation, and test samples
- [happy_mixed9.csv](./happy_mixed9.csv), [happy_mixed10.csv](./happy_mixed10.csv): hap.py after GLnexus, 10 1KGP test samples
- [happy_pilot_ps.csv](./happy_pilot_ps.csv), [happy_mixed9_ps.csv](./happy_mixed9_ps.csv), [happy_mixed10_ps.csv](./happy_mixed10_ps.csv): hap.py on per-sample VCFs (no GLnexus)
- [compare_pooled.csv](./compare_pooled.csv), [persample_pooled.csv](./persample_pooled.csv): pooled numbers behind Figures 3 and 5
- [tune_run1.csv](./tune_run1.csv), [tune_mixed9.csv](./tune_mixed9.csv), [tune_mixed10.csv](./tune_mixed10.csv): validation metrics at each checkpoint
- [train_manifest_1kg.csv](./train_manifest_1kg.csv), [manifest_1kg_test.csv](./manifest_1kg_test.csv): Part 2 training/validation and test samples
- [train_frozen.py](./train_frozen.py), [compare_runs.py](./compare_runs.py), [persample_happy.sh](./persample_happy.sh): freezing wrapper, figure script, per-sample evaluation
