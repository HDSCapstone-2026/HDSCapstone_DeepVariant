# Federated Variant Calling EDA Report — Reader’s Guide

The companion report, [`EDA_REPORT.html`](reports/EDA_REPORT.html), is generated from the Cannon-produced tables under `eda/tables/`. It is a descriptive data-quality and cohort-readiness report; it does not replace variant-calling validation or statistical inference.

## Executive interpretation

Read the report in this order:

1. Validation status and warnings
2. Dataset inventory and sample manifest
3. Population and family summaries
4. Callable-region and benchmark sections
5. Variant metrics and allele-frequency spectrum

Treat `NA` as “not available or not computable from the supplied inputs,” not as zero. Empty tables indicate that the corresponding upstream resource or analysis was not supplied.

## Section guide

### Dataset inventory

Summarizes discovered files by asset type, including file count, total bytes, and unique candidate samples. This describes what was found in the inventory; it does not prove that every file is reachable or header-compatible.

### Sample manifest

The canonical one-row-per-biological-sample table. Resource flags such as `has_cram`, `has_vcf`, `has_gvcf`, `has_truth`, and `has_callable_region` describe availability, not data quality.

The manifest should match the intended cohort release. For this project, use the 1000 Genomes high-coverage 3,202-sample metadata release rather than the older 2,504-sample Phase 3 panel.

### Population summary

Reports sample counts by superpopulation and sex. Unknown values should be investigated as metadata-join or identifier-mapping issues; they should not be silently assigned to a population.

### Family summary

Reports trio children, related samples, and unrelated/unknown samples. Family-connected samples should remain together during federated site assignment to avoid pedigree leakage.

### File-size summary

Reports median file size and interquartile range by asset type. Large variation can reflect different file types, chromosomes, compression settings, or partial versus whole-genome resources.

### Callable-region summary

Reports interval count, callable base pairs, interval lengths, and callable fraction for the chr20–22 analysis scope. Always check the denominator. A chr20–22 BED compared with a whole-GRCh38 `.fai` produces a genome-scale fraction that should not be interpreted as the callable fraction of chr20–22.

### Benchmark overlap

Compares callable and benchmark regions using base-pair overlap and Jaccard similarity. The callable BED and benchmark BED must use the same genome build, contig naming convention, and coordinate convention. Restrict both files to chr20–22 before comparison.

### Benchmark accuracy

Summarizes hap.py-derived precision, recall, F1, true positives, false positives, and false negatives. Interpret these metrics only with the query VCF, truth VCF, GIAB release, benchmark BED, and sample ID recorded in the pipeline provenance.

### Sample variant metrics

Reports per-sample total variant sites, SNVs, insertions, deletions, multiallelic sites, heterozygous calls, homozygous-alternate calls, Het/Hom ratio, Ti/Tv, and SNP/indel ratio.

- Higher Het/Hom can reflect population variation or calling characteristics.
- Ti/Tv is meaningful primarily for SNVs and should be compared across samples processed with the same filters.
- SNP/indel ratio is undefined when no indels are present and should remain `NA`.

### Population variant metrics

Aggregates variant burden, heterozygous and homozygous-alternate calls, the Het/Hom ratio, private-variant count, private-variant ratio, and Ti/Tv by superpopulation. The private-variant ratio is private variants divided by total variants for that superpopulation. These values are only comparable when populations have comparable sample sizes, callability, filters, and missingness.

### Allele-frequency spectrum

Reports explicit, non-overlapping allele-frequency bins, singleton counts, private-variant counts, and `private_variant_ratio` (`private_variant_count / variant_count` within each population and AF bin). Frequency spectra are sensitive to sample size and missing genotypes; a population with fewer callable samples will not be directly comparable without accounting for that difference.

### Genotype class balance

Reports counts and percentages of observed diploid genotype calls as `hom_ref` (0/0), `het_ref_alt` (one reference and one alternate allele, such as 0/1), `het_alt_alt` (two different alternate alleles, such as 1/2), `hom_alt` (same non-reference allele on both chromosomes), and `missing`. Use `percent_called_genotypes` to assess imbalance among called genotype classes; use `percent_all_calls` to also show missingness. The table includes an overall cohort view and one row set per superpopulation.

Federated-site assignments remain available in `eda/tables/federated_site_summary.tsv` for downstream modeling, but are intentionally excluded from the presentation report.

## Current scope caveats

- The Cannon tables are generated from the resources and VCFs supplied through environment variables at submission time.
- A 3,202-sample metadata manifest does not mean that 3,202 samples have local or indexed VCF/CRAM resources in the current inventory.
- The target analysis scope is chr20–22; variant and AF results are regional rather than whole-genome results unless the supplied VCF covers the full genome.
- Benchmark results are sample- and region-specific; they should not be generalized to the full cohort.
- Validation warnings should be resolved or explicitly documented before using the report for final scientific conclusions.

## Reproducibility

The report is generated by:

```bash
python3 eda/scripts/render_eda_report.py
```

The source tables are under `eda/tables/`, while validation and provenance metadata are under `eda/data/processed/`.
