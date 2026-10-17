# Finetunning Pilot Results

## Pilot Setup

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


- Precision stays at about 1.0 for both models. 
- The *finetuned model makes fewer calls* (84 missing calls v. stock), so it is missing real variants rather than calling false ones. 
- Indel performance is poorest (3–5 indel calls per sample, v. 9-14 true indels). 
- See [happy_pilot.csv](./happy_pilot.csv) for full results.

2. **Training begins to drop from the first epoch**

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

## Potential next steps

1. Train using different labels, or restrict training to only the high coverage regions or SNPs
2. Explore hyperparameter tuning (e.g., lower learning rate, adjust batch size, etc.)

## Additional Files 
- [happy_pilot.csv](./happy_pilot.csv): hap.py results for all 7 GIAB samples, with stock model and fine-tuned model results
- [tune_per_class.csv](./tune_per_class.csv): Validation set metrics at each checkpoint
- [label_qc_counts.csv](./label_qc_counts.csv): NA12878 1KGP labels vs GIAB by variant type
- [label_misses_gt_in_1000G.txt](./label_misses_gt_in_1000G.txt): how the 84 missed variants appear in the 1KGP callset (only 8/84 missing variants appeared in 1KGP labels)
- [train_samples_1kg.tsv](./train_samples_1kg.tsv), [train_manifest.csv](./train_manifest.csv), [manifest.csv](./manifest.csv): pilot training, validation, and test samples
