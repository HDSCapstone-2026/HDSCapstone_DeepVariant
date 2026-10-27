#!/bin/bash
set -euo pipefail

P=./1kg_trainable_pops.tsv

# 
for sp in AFR AMR EAS EUR SAS; do
  awk -v s=$sp -F'\t' '$3==s' $P | shuf --random-source=<(yes 7) \
  | awk -F'\t' -v OFS='\t' '{r[NR]=$0} END{t=int(NR*0.90+0.5); v=int(NR*0.05+0.5)
        for(i=1;i<=NR;i++) print r[i], (i<=t ? "train" : (i<=t+v ? "tune" : "test"))}'
done > cohort_split_1kg.tsv

cut -f3,4 ./cohort_split_1kg.tsv | sort | uniq -c        # per superpopulation × split
cut -f4   ./cohort_split_1kg.tsv | sort | uniq -c        # about 2,290 / 130 / 130

# manifests
S=./cohort_split_1kg.tsv
{ echo "sample,region,split"
  awk -F'\t' '$4=="train"{print $1",exome,train"}' $S
  awk -F'\t' '$4=="tune"{print $1",exome,tune"}' $S
} > src/wes/train_manifest_cohort.csv

{ echo "sample,region"; awk -F'\t' '$4=="test"{print $1",exome"}' $S; } > manifest_cohort_test.csv
{ echo "sample,region"; for i in 1 2 3 4 5 6 7; do echo "HG00$i,exome"; done; } > manifest_giab_exome.csv

# staging batch
{ echo "sample,region,split"
  for sp in AFR AMR EAS EUR SAS; do awk -v s=$sp -F'\t' '$3==s && $4=="train"' $S | head -4; done | awk -F'\t' '{print $1",exome,train"}'
  for sp in AFR AMR EAS EUR SAS; do grep -w -F -f ./cohort_tune_eval_ids.txt $S | awk -v s=$sp -F'\t' '$3==s' | head -1; done | awk -F'\t' '{print $1",exome,tune"}'
} > src/wes/train_manifest_stage.csv
{ echo "sample,region"
  for sp in AFR AMR EAS EUR SAS; do awk -v s=$sp -F'\t' '$3==s && $4=="test"' $S | head -1; done | awk -F'\t' '{print $1",exome"}'
} > manifest_stage_test.csv