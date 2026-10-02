# NA12878 Variant Calling Comparison: 

## chr20:1,000,000-2,000,000

Pipelines compared (all evaluated with hap.py against GIAB truth for NA12878/HG001):

- **DeepVariant, stock:** pretrained model (baseline)
- **DeepVariant, fine-tuned:** preliminary fine-tuning on a small sample
- **GATK + VQSR:** GATK best-practices pipeline with VQSR filtering

Truth set in region: 1,650 SNPs and 191 indels. Metrics below are for PASS records unless noted.

### SNPs

| Pipeline | TP | FN | FP | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| DeepVariant, stock | 1,616 | 34 | 0 | 0.979 | 1.000 | 0.990 |
| DeepVariant, fine-tuned | 1,606 | 44 | 0 | 0.973 | 1.000 | 0.986 |
| GATK + VQSR | 1,617 | 33 | 0 | 0.980 | 1.000 | 0.990 |

### Indels (PASS)

| Pipeline | TP | FN | FP | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| DeepVariant, stock | 185 | 6 | 1 | 0.969 | 0.995 | 0.981 |
| DeepVariant, fine-tuned | 178 | 13 | 3 | 0.932 | 0.984 | 0.957 |
| GATK + VQSR | 183 | 8 | 0 | 0.958 | 1.000 | 0.979 |

### Indels (ALL, before filtering)

| Pipeline | TP | FN | FP | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| DeepVariant, stock | 186 | 5 | 1 | 0.974 | 0.995 | 0.984 |
| DeepVariant, fine-tuned | 179 | 12 | 3 | 0.937 | 0.984 | 0.960 |
| GATK, unfiltered | 188 | 3 | 0 | 0.984 | 1.000 | 0.992 |

### Key observations

- **Stock DeepVariant and GATK are essentially tied.** SNP TPs differ by one variant (1,616 vs. 1,617) and indel TPs by two. At this sample size these differences are within noise.
- **The fine-tuned model is slightly worse so far** (10 fewer SNP TPs, 7 fewer indel TPs, 2 more indel FPs than stock). This is a preliminary result from a small training sample; a larger fine-tuning run is in progress.
- **VQSR lowered indel performance in this region.** Unfiltered GATK recovered 188 of 191 truth indels with no FPs. VQSR removed 21 calls, including 5 true positives and no false positives, dropping F1 from 0.992 to 0.979. VQSR is designed for large cohorts, so a single-sample 1 Mb run is a weak setting for it.
- **SNP precision is 1.000 for every pipeline**, and SNP ALL and PASS rows are identical, so the SNP comparison is entirely about recall.
- **Composition checks are similar across pipelines.** SNP Ti/Tv is 2.21-2.23 (truth 2.30) and het/hom is 1.95-2.00 (truth 1.86). These include calls outside confident regions, so they are rough sanity checks only.

*NOTE:* Results described above are based on one sample, one 1 Mb region. With 191 truth indels, each FN shifts recall by ~0.5 points, so small differences are not statistically meaningful. Next steps include repeating for the larger fine-tuning run and additional regions or samples.
