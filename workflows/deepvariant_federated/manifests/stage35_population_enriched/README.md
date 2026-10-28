# Provisional 35-sample population-enriched stage allocation

This allocation implements five training and one validation individual per superpopulation silo (AFR, AMR, EAS, EUR, SAS), plus the five unchanged held-out test individuals from `workflows/deepvariant_centralized/src/wes/manifest_stage_test.csv`. Total: 25 train, 5 validation, 5 test.

The existing 20 train and 5 tune rows were retained. One additional sample per superpopulation was selected from `train_manifest_cohort.csv` rows with `split=train`, required to exist in `1kg_exome_crams.tsv`, and chosen by the lexicographically smallest SHA-256 of `stage35-v1|20261028|<superpopulation>|<sample_id>`. Additions: `AFR=NA20412`, `AMR=HG01052`, `EAS=HG00701`, `EUR=NA20813`, `SAS=HG04029`. The central WES manifest uses `tune` for its validation role because that Nextflow process expects `train`/`tune`; client lists use `validation`.

Files here are sample/region assignments, not execution-ready path-bearing manifests. They do not establish WES/WGS identity, local file availability, family-safe splits, or OS-level silo isolation. Before training, attach the relatedness/pedigree audit, verify sample and label matches, stage independent per-site and central input snapshots, and run the path/checksum/reference/target validators. Keep `server_eval_test.csv` central-only.
