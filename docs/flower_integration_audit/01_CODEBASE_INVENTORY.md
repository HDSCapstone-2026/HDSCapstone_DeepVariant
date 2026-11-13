# 01 — Codebase inventory

## Audit scope

This is a read-only inspection of the repository at:

- branch: `alex/silo_creation`
- HEAD: `c8328c7` — `feat:silo_creation-v2`
- parent: `c6ef0ab` — `patch: family info`

No source code, workflow, configuration, or training file was changed for this audit. The only intended outputs are the audit documents under `docs/flower_integration_audit/`.

## Relevant recent history

| Commit | Subject | Relevance |
|---|---|---|
| `c8328c7` | `feat:silo_creation-v2` | Adds deterministic cross-population mixing to the silo builder. |
| `c6ef0ab` | `patch: family info` | Extends assignment groups with family information. |
| `360e7e4` | `Moved the siloing implementation into federated_variant_calling` | Moves silo construction out of the EDA area. |
| `599af80` | `Merge branch 'dv-training'` | Integrates the current centralized DeepVariant training workflow. |
| `a5affa3` | `adjust training batch size and gpu` | Adjusts the DeepVariant training process/resource configuration. |
| `364cafb` | `fine-tuning and evaluation pipeline` | Adds the main fine-tuning, inference, joint genotyping, and evaluation graph. |
| `d8a00f3` | `feat: FlowerSkeleton` | Adds the synthetic Flower/PyTorch proof of concept. |

## Top-level components

| Path | Role | Current status |
|---|---|---|
| `workflows/deepvariant_centralized/` | Nextflow + SLURM DeepVariant baseline and fine-tuning pipeline | Most complete training implementation. |
| `workflows/deepvariant_federated/flower_app/` | Flower smoke harness, model adapter boundary, silo builder | Federated infrastructure proof of concept; genomic adapter not implemented. |
| `eda/` | EDA and metadata/variant summary generation | Descriptive analysis, not a training orchestrator. |
| `workflows/gatk_centralized/` | GATK baseline | Separate from DeepVariant/Flower integration. |
| `workflows/gatk_joint_vqsr/` | GATK joint genotyping and VQSR scripts | Separate variant-calling workflow. |
| `slurm/`, `tests/` | Root-level scheduler utilities and tests | Mostly GATK/Nextflow validation infrastructure. |

## DeepVariant workflow files

| File | Evidence |
|---|---|
| `workflows/deepvariant_centralized/dv_central_pipeline.nf` | DSL2 processes for CRAM streaming, BAM indexing, cohort truth extraction, training-example generation, shuffling, training, inference, GLnexus, and hap.py evaluation. |
| `workflows/deepvariant_centralized/nextflow.config` | SLURM executor, Singularity settings, queues, CPU, memory, GPU, and wall-time resources. |
| `workflows/deepvariant_centralized/dv_central_nextflow.sbatch` | Outer SLURM controller job; loads JDK and launches Nextflow with `-resume`. |
| `workflows/deepvariant_centralized/environment_setup.sh` | Pulls containers, installs Nextflow/conda environments, downloads references, truth resources, DeepVariant config artifacts, and WGS checkpoint files. |
| `workflows/deepvariant_centralized/src/train_manifest.csv` | Current training/tune/test region manifest. It contains one training sample (`NA12878`) and representative regions. |
| `workflows/deepvariant_centralized/src/manifest.csv` | Current six-sample inference/joint-genotyping manifest for the chr20 smoke region. |
| `workflows/deepvariant_centralized/README.md` | Human-facing workflow, training, checkpoint, resource, output, and troubleshooting documentation. |

## Flower files

| File | Role | Limitation |
|---|---|---|
| `workflows/deepvariant_federated/flower_app/pyproject.toml` | Declares Python >=3.10 and Flower simulation, PyTorch, NumPy, pandas, scikit-learn, and PyYAML dependencies. | Does not define production deployment or DeepVariant dependencies. |
| `workflows/deepvariant_federated/flower_app/configs/test.yaml` | Three-client, three-round synthetic FedAvg configuration. | `data.mode` is `synthetic`; no genomic paths or five-silo configuration. |
| `src/.../adapters/base.py` | Abstract `get_parameters`, `set_parameters`, `train`, and `evaluate` boundary. | No DeepVariant implementation. |
| `src/.../adapters/toy_model.py` | PyTorch binary-classifier adapter. | State dict is not a DeepVariant TensorFlow checkpoint. |
| `src/.../client_app.py` | Optional Flower `NumPyClient` and empty `ClientApp` placeholder. | No registered production ClientApp behavior or job runner. |
| `src/.../server_app.py` | Local sequential FedAvg test loop plus optional Flower strategy constructor. | The main path directly calls local Python functions rather than a networked Flower ServerApp/SuperLink. |
| `src/.../train.py` | Synthetic client update, weighted FedAvg, and metric aggregation. | No checkpoint transaction or SLURM integration. |
| `tests/` | Tests for synthetic data isolation, parameter changes, FedAvg, and multiple rounds. | No DeepVariant, Nextflow, SLURM, or checkpoint compatibility tests. |
| `slurm/flower_test.sbatch` | Runs the synthetic local test harness inside one SLURM job. | It is not a five-client distributed deployment. |
| `docs/DEEPVARIANT_ADAPTER_BOUNDARY.md` | States the intended future adapter boundary. | Descriptive only; adapter is not implemented. |

## Siloing files

| File | Role |
|---|---|
| `workflows/deepvariant_federated/flower_app/scripts/build_population_silos.py` | Deterministic population-enriched assignment with family/relatedness grouping, 20% default cross-population mixing, role overrides, diagnostics, and summaries. |
| `workflows/deepvariant_federated/flower_app/POPULATION_SILOING_README.md` | Assignment criteria, controlled metrics, evaluation matrix, and output contracts. |

The silo builder produces assignment metadata; it does not create BAM/CRAM layouts, copy genomic data, launch training, or enforce filesystem permissions.

## Containers, environments, and references

The DeepVariant setup script pulls:

- `samtools:1.22.1` container;
- `google/deepvariant:1.10.0-gpu` container;
- `bedtools:2.31.1` container;
- `bcftools:1.24` container;
- `happy_eval` conda environment with `hap.py=0.3.14`, RTG Tools, and matplotlib;
- `dv_shuffle` conda environment with Python 3.10, TensorFlow CPU, and Apache Beam.

These are defined in `workflows/deepvariant_centralized/environment_setup.sh:6-60` and referenced by `nextflow.config:15-24` and the process-specific blocks at `nextflow.config:26-112`.

Read-only validation found a current setup blocker: `bash -n workflows/deepvariant_centralized/environment_setup.sh` returns an unexpected-end-of-file syntax error. In addition, line 118 uses a spaced Bash assignment (`WGS_CKPT_IDX = ...`), lines 159-168 do not close the two `if` blocks, and the script downloads the WGS checkpoint index and example-info file but no `deepvariant.wgs.ckpt.data-00000-of-00001` shard. The Nextflow workflow nevertheless requires that data shard at `dv_central_pipeline.nf:421`. This should be repaired before any Flower integration testing.

The workflow references external resources rather than storing all of them in Git:

- 1000 Genomes DRAGEN CRAMs and cohort truth VCFs in AWS S3, referenced in `dv_central_pipeline.nf:24-28` and `:58-64`;
- GRCh38 reference, GIAB truth, and callable regions downloaded by `environment_setup.sh:62-105` and `:148-155`;
- DeepVariant r1.10 configuration/proto/shuffle code and WGS checkpoint artifacts downloaded by `environment_setup.sh:110-169`;
- FASRC/Cannon modules and paths such as JDK and Miniforge paths.

The audit cannot verify the contents, permissions, network reachability, or version drift of these external paths from the repository alone.

## Dataset and output contracts

The centralized workflow currently assumes:

- six inference samples in `src/manifest.csv`;
- one training sample and train/tune/test genomic regions in `src/train_manifest.csv`;
- project-local `refs/`, `containers/`, `training_config/`, `checkpoints/`, `training/`, and `results/` directories;
- `results/joint/<model_tag>/` for GLnexus and hap.py outputs;
- `training/experiment_<sample_id>/checkpoints/` for the fine-tuned checkpoint.

The Flower harness uses `workflows/deepvariant_federated/flower_app/data/site_<id>/{train.npz,test.npz,metadata.json}` and `outputs/{clients,rounds,summary}`. This is a synthetic contract, not a genomic one.
