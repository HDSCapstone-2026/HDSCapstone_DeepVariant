# DeepVariant WES fine-tuning on the small-150 cohort: methods and results

**Run date:** 6 November 2026

**Starting model:** DeepVariant 1.10.0 WES checkpoint

## Abstract

We compared central fine-tuning with a one-round, two-client federated training run on the small-150 WES cohort. Both models used the same 150 training samples and 50 validation samples. Evaluation used 50 held-out 1KGP exomes and seven GIAB samples. The training procedure updated only the final classification head. The federated run completed local training at both clients, combined their updates, and generated calls for all 57 test samples. Mean per-sample F1 scores for the federated and central models were 0.8976 and 0.8984 for 1KGP SNPs, 0.4893 and 0.4901 for 1KGP indels, 0.9888 and 0.9888 for GIAB SNPs, and 0.9559 and 0.9567 for GIAB indels. These are descriptive results from a small pilot. Both clients ran on one Brev host, so the run provides no evidence of protection between independent sites.

## Stand-up summary: completed scaled run

The completed small-150 run is separate from the earlier 25-training/5-test stage-35 plan. The stage-35 manifests allocate five training samples to each of AFR, AMR, EAS, EUR, and SAS, with one centrally held-out test sample from each population. The completed scaled run instead used 150 training samples, 50 tune samples, and 50 held-out 1KGP test samples plus seven GIAB samples.

| Question | Completed small-150 run |
|---|---|
| How were client updates weighted? | By eligible DeepVariant training-example count. AFR contributed 2,073,921 examples (51.57% of the total); the mixed AMR client contributed 1,947,537 (48.43%). The aggregation method was a weighted mean. |
| Which model values were averaged? | Trainable model weights, their exponential-moving-average inference copies, and model non-trainable state. Optimizer slots, global step, training metrics, and checkpoint bookkeeping were excluded. With layers frozen through `mixed10`, the trainable weights were the final classification head. |
| How were samples assigned? | AFR client: 74 AFR training and 25 AFR tune samples. Mixed client: 76 training samples (73 AMR plus one each from EAS, EUR, SAS) and 25 AMR tune samples. The central 1KGP test set had ten samples per superpopulation; seven GIAB samples were evaluated separately. |
| What do the reported F1 values summarize? | The direct centralized-versus-federated comparison reports the arithmetic mean of per-sample F1 values. The centralized pooled scores are also shown separately. A pooled federated score was not reported. |
| How much local training occurred? | One aggregation round; two local epochs per client. AFR completed 4,050 optimizer steps and the mixed client completed 3,802. Tune metrics were recorded every 500 steps. |
| Were random seeds repeated? | No multi-seed repetition is documented. The checked-in federated template specifies seed 42, but the private effective run configuration is unavailable here, so the runtime seed cannot be independently verified. |

The checked-in small-150 template records seed 42 and one aggregation round. The central run notes do not record a seed, and the private federated runtime configuration is not in the repository. The completed results therefore do not establish a seed-matched or multi-seed comparison.

## Study design and cohort

The study tested whether the existing DeepVariant WES model could be fine-tuned at two clients, aggregated, and evaluated on a held-out set. We also compared the resulting scores with those from central fine-tuning on the same development cohort.

The 1KGP cohort contained 150 training samples, 50 validation samples, and 50 test samples. The test set included ten people from each of AFR, AMR, EAS, EUR, and SAS. Seven GIAB samples, HG001–HG007, formed a separate test group. The full prepared cohort therefore contained 257 sample records.

| Set | Number | Composition | Purpose |
|---|---:|---|---|
| Training | 150 | 74 AFR, 73 AMR, one each EAS, EUR, SAS | Model fitting |
| Validation | 50 | 25 AFR, 25 AMR | Training monitoring and checkpoint selection |
| 1KGP test | 50 | Ten per superpopulation | Held-out evaluation against 1KGP labels |
| GIAB test | 7 | HG001–HG007 | Separate evaluation against NIST truth |

The central model used all 150 training and 50 validation samples. The federated run assigned 74 training and 25 validation samples to the AFR client. The second client, configured as AMR, held 73 AMR training samples and the EAS, EUR, and SAS singleton training samples, for 76 training samples total. It held the 25 AMR validation samples. This second client was therefore a mixed-population group. The test samples were kept out of both client inputs.

## Data and example preparation

All study reads were WES data. The centralized workflow restricted examples and calls to its exome target regions. Training, validation, and 1KGP test labels came from phased GRCh38 1KGP variant files. GIAB evaluation used NIST v4.2.1 truth and confident regions. The small-150 configuration used autosomes 1–22 and excluded sex chromosomes.

DeepVariant's example-generation step converted each sample's reads and labels into training or tune examples. The central run recorded 4,021,458 training examples and 1,315,352 validation examples. The federated run recorded 2,073,921 training examples at AFR and 1,947,537 at the mixed AMR client. The two client counts sum to the central training count.

The run used the centralized WES capture-target default. The available records do not confirm each sample's capture kit, so the target choice remains an assumption. The 1KGP truth set also omits some real variants. A real call missing from the truth file can be counted as a false positive, which affects interpretation of 1KGP precision, especially for indels.

## Model training and aggregation

Both models began from the official DeepVariant 1.10.0 WES checkpoint. The central workflow froze layers through `mixed10` and trained the final classification head. Its run notes report three trainable layers out of 314 and 6,147 trainable variables out of 21,810,083. Central training used a learning rate of 0.0001, batch size 1,024, two epochs, and exponential moving average (EMA) weights. The run completed 7,808 steps and exported the EMA checkpoint at step 7,680, selected by validation weighted F1.

Each federated client used the same freeze boundary, learning rate, batch size, and two local epochs. The federated configuration used stochastic gradient descent with momentum 0.9, EMA momentum 0.99, and tune evaluation every 500 steps. AFR completed 4,050 local steps; the mixed AMR client completed 3,802. Their final tune losses were 0.3624 and 0.3693.

The federated run used FedProx with coefficient 0.01 and one global round. The server required one valid update from each client and weighted their contributions by training-example count. The resulting checkpoint was `fedprox-round-0001-1f5edf690524de0c`. The recorded payload hash begins `1f5edf690524de0c` and ends `ae582472`. The run documents one successful update and aggregation round. Multi-round behavior remains unmeasured.

## Evaluation and results

We evaluated calls per sample with hap.py. Calls were not jointly genotyped before scoring. Both models were evaluated on the same 50 1KGP samples and seven GIAB samples. We calculated precision, recall, and F1 for SNPs and indels separately.

The following table gives the arithmetic mean of each sample's metric. Every sample contributes equally within its test group. F1 differences are federated minus central fine-tuned, in percentage points.

| Test group | Variant class | Central fine-tuned mean P / R / F1 | Federated mean P / R / F1 | F1 difference |
|---|---|---|---|---:|
| 1KGP (50) | SNP | 0.8937 / 0.9055 / 0.8984 | 0.8913 / 0.9062 / 0.8976 | −0.085 pp |
| 1KGP (50) | Indel | 0.4663 / 0.5231 / 0.4901 | 0.4634 / 0.5249 / 0.4893 | −0.077 pp |
| GIAB (7) | SNP | 0.9982 / 0.9795 / 0.9888 | 0.9979 / 0.9798 / 0.9888 | +0.003 pp |
| GIAB (7) | Indel | 0.9913 / 0.9247 / 0.9567 | 0.9893 / 0.9248 / 0.9559 | −0.081 pp |

The four F1 differences are all smaller than one tenth of a percentage point. The federated model's mean recall was slightly higher on both 1KGP classes. Its mean precision was slightly lower in those groups. GIAB SNP F1 was equal to four decimal places; GIAB indel F1 differed by 0.0008. The run did not calculate confidence intervals or paired significance tests, so these scores support a descriptive comparison only.

The centralized README also reports pooled metrics calculated from total true-positive, false-negative, and false-positive counts. These values summarize all calls together and use a different weighting method from the per-sample means above. The report contains no pooled federated summary.

| Test group | Variant class | Central pooled precision | Central pooled recall | Central pooled F1 |
|---|---|---:|---:|---:|
| 1KGP (50) | SNP | 0.8946 | 0.9074 | 0.9009 |
| 1KGP (50) | Indel | 0.4595 | 0.5198 | 0.4878 |
| GIAB (7) | SNP | 0.9982 | 0.9795 | 0.9888 |
| GIAB (7) | Indel | 0.9912 | 0.9257 | 0.9573 |

The 1KGP SNP recall of 0.9055 in the first table is the mean of 50 sample-level recalls. The pooled central recall is 0.9074, derived from 886,052 true positives and 90,470 false negatives. These values differ because the first gives every sample equal weight and the second gives greater influence to samples with more evaluated variants. The pooled metrics file reports 0.9074.

## Run completion and limitations

The federated process completed after two recovery steps. The first server attempt rejected the proposed checkpoint save location. The team reused both completed client updates, avoiding a repeat of local training. The first evaluation attempt rejected the test manifest's audit split label. After that label was corrected, evaluation exited successfully. The final output covered all 57 test samples and included indexed call VCFs.

The clients ran on one Brev host under one account. The site names came from client claims; the server did not verify them through separate site credentials. Run records confirm training, update receipt, aggregation, checkpoint writing, and evaluation. Site-level access separation was not tested. The relatedness review was waived, and sample-specific capture details were not confirmed.

The test set supports a pilot comparison. Seven GIAB samples and 50 1KGP samples provide limited precision for subgroup conclusions. The experiment used one random seed and one aggregation round, with no uncertainty intervals or paired statistical test. The 1KGP truth incompleteness also limits interpretation of false-positive counts.

The checked-in `federation.small150.yaml` is a template. Its checkpoint gate is `blocked` and its FedProx status is `implemented`; it does not contain the private evidence-backed runtime state for the completed Brev run. Reproduction requires the private effective configuration, manifests, logs, checkpoint manifest, and metric files, each retained with its hash.

## Source records

- Central setup and findings: [`small_150/README.md`](../workflows/deepvariant_centralized/training_evaluation_results/small_150/README.md)
- Central pooled metrics: [`small_150_pooled.csv`](../workflows/deepvariant_centralized/training_evaluation_results/small_150/small_150_pooled.csv)
- Central per-sample metrics: [`happy_small_150.csv`](../workflows/deepvariant_centralized/training_evaluation_results/small_150/happy_small_150.csv)
- Central run record: [`run_notes.txt`](../workflows/deepvariant_centralized/training_evaluation_results/small_150/run_notes.txt)
- Cohort split: [`split_small_150.csv`](../workflows/deepvariant_centralized/src/wes/split_small_150.csv)
- Federated run summary: [`small150_federated_e2e_report_2026-11-06.html`](small150_federated_e2e_report_2026-11-06.html)
- Federated runner and template: [`run_small150_brev.py`](../workflows/deepvariant_federated/brev/run_small150_brev.py), [`federation.small150.yaml`](../workflows/deepvariant_federated/config/federation.small150.yaml)
