# Brev workflows

This directory has two separate paths:

- **Stage-35 WES E2E:** the repository's real DeepVariant 1.10 WES staging,
  five FedProx clients, two Flower aggregation rounds, and evaluation of the
  stock WES seed and final federated checkpoint on the same five locked test
  samples.
- **Synthetic smoke:** a quick Flower/PyTorch check with generated toy data.
  It is not a WES, DeepVariant, FedProx, or genomic evaluation.

## Stage-35 E2E: scope and limits

The experiment has 25 training samples (five in each of AFR, AMR, EAS, EUR,
and SAS), five validation samples (one per site), and five held-out test
samples. Each of the five site clients runs the existing DeepVariant FedProx
workflow for two rounds. The server evaluates the unmodified DeepVariant 1.10
WES seed and the final aggregated checkpoint against the same locked-test
manifest. It does not train a centralized fine-tuned comparator.

The Brev version is a **single-host software/GPU E2E**, not a private or
isolated federation. One account can read all six site/test input roots. The
server also assigns site names from client claims because this one-host setup
does not have Cannon's trusted Flower identity mapping. Both exceptions are
explicit opt-ins, and the final checkpoints and report record them. Do not
present this run as a privacy-preserving deployment or as independent-silo
evidence. Family relationships remain `NOT_AUDITED`; the centralized Agilent
and 1KGP exome BED defaults remain unverified assumptions.

The run needs Docker with GPU support, NVIDIA Container Toolkit, Java 17,
network access to the public 1KGP/DeepVariant files, and NGC access for NVIDIA
images. The 22 whole-genome label VCFs, 35 WES CRAMs, model/runtime images,
references, and generated examples use substantial disk. Check `df -h` before
starting; the earlier Brev VM had only about 226 GB free, which may not be
enough for the full run. Expand its volume if needed. Keep all generated data
outside the Git checkout.

## 0. Update the Brev checkout

Run these commands on the Brev VM after the implementation has been pushed to
GitHub, or transfer an updated source archive from your Mac. The earlier
`dvfed-source-06d265e.tar.gz` does not contain these Brev scripts.

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
git pull --ff-only origin main
git log -1 --oneline
```

If Brev cannot authenticate to the private GitHub repository, transfer the
updated source tarball from the Mac with `scp`, unpack it into a new directory,
and set `REPO` to that path. No GitHub password is accepted; use SSH or a
GitHub token if cloning directly.

## 1. Install runtime and fetch data

On Brev:

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
export REPO="$HOME/workspace/HDSCapstone_DeepVariant"
export PRIVATE_ROOT="$HOME/workspace/dvfed-stage35"
df -h "$HOME"
nvidia-smi
```

If NGC images require login, set an NGC API key in the shell and run the
bootstrap. The script sends the key to `docker login` over stdin and does not
put it in the command line:

```bash
read -s -p 'NGC API key: ' NGC_API_KEY; echo
export NGC_API_KEY
bash "$REPO/workflows/brev/setup_stage35_runtime.sh"
unset NGC_API_KEY
df -h "$PRIVATE_ROOT"
```

The bootstrap installs a controller Python environment, Flower, Nextflow,
hap.py 0.3.14 with RTG in its Python 2.7 environment, a separate Python 3.10
evaluation/plotting environment, Docker image archives, a pinned TensorFlow CPU tool environment,
the official WES checkpoint, GRCh38 references, the two centralized-profile
BEDs, the 22 1KGP label VCFs/indexes, and the DeepVariant 1.10 source files.
It verifies the known `dv_config.py` SHA-256. NVIDIA images may require NGC
entitlement. Do not proceed if image pulls failed, any chromosome label file
or index is missing, or disk space is nearly exhausted.

## 2. Stage the 35 people and validate manifests

This step downloads each assigned WES CRAM from the URL map in the repository,
extracts each sample's labels from the 1KGP VCFs, places files under six
separate paths, builds ten client manifests and one locked-test manifest, and
validates all 11. The six directories have restrictive Unix mode bits but
share the same Brev account, so they do not isolate the clients from one
another.

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
export REPO="$HOME/workspace/HDSCapstone_DeepVariant"
export PRIVATE_ROOT="$HOME/workspace/dvfed-stage35"
bash "$REPO/workflows/brev/stage_stage35_brev.sh"
```

The command uses Nextflow's local executor inside the VM (no `-profile slurm`).
Federated training clients also load the Brev-only
[`nextflow.config`](nextflow.config), which lowers per-task CPU and memory
requests for a single 16-vCPU/64-GB host. The shared GPU wrapper serializes
GPU container commands across clients.
It retains the fixed 25/5/5 allocation and explicitly skips the family audit,
leaving the diagnostics marked `NOT_AUDITED`. It also records the centralized
Agilent and 1KGP exome BEDs as assumptions, not sample-specific evidence.

## 3. Revalidate the WES seed and FedProx hook on Brev

The prior Cannon checkpoint evidence was tied to a different container image.
This step drafts the tensor schema against the Brev Docker archive, creates an
initial checkpoint candidate, runs DeepVariant restore/inference checks, then
tests and promotes the FedProx training hook against that same exact image.
The checkpoint gate remains unchanged. The FedProx check is rerun against the
current patched trainer and configured `freeze_through` policy; if that gate
was already `validated`, the refresh records versioned evidence while leaving
its status unchanged.

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
export REPO="$HOME/workspace/HDSCapstone_DeepVariant"
export PRIVATE_ROOT="$HOME/workspace/dvfed-stage35"
bash "$REPO/workflows/brev/validate_stage35_compatibility.sh"
```

These commands use the Brev GPU. They can take several minutes. Stage-35
requires `freeze_through: mixed10`, matching centralized WES head-only
finetuning. A successful ending prints both gate status values; refreshing
FedProx evidence does not change an already-validated status.

## 4. Finalize and run the two-round federation and test evaluation

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
export REPO="$HOME/workspace/HDSCapstone_DeepVariant"
export PRIVATE_ROOT="$HOME/workspace/dvfed-stage35"
export DVFED_BREV_MAX_HOURS=36
bash "$REPO/workflows/brev/run_stage35_e2e.sh"
```

The runner starts one Flower server and five real site clients, performs the
configured two rounds of DeepVariant FedProx training/weighted aggregation,
validates every global checkpoint, and runs the server-side comparison of the
stock and final federated models on the same five test samples. GPU container
commands are serialized because all clients share one L40S. Logs and a final
`e2e_result.json` are written under:

```text
~/workspace/dvfed-stage35/runs/stage35_brev_<UTC timestamp>/
```

Inspect the run:

```bash
RUN="$(find "$PRIVATE_ROOT/runs" -mindepth 1 -maxdepth 1 -type d -name 'stage35_brev_*' -printf '%T@ %p\n' | sort -nr | head -n1 | cut -d' ' -f2-)"
cat "$RUN/e2e_result.json"
tail -n 80 "$RUN/server.log"
for site in AFR AMR EAS EUR SAS; do tail -n 40 "$RUN/client_${site}.log"; done
```

The result is accepted only if all five sites contributed to round 2, the
round-2 checkpoint is validated, and normalized hap.py metrics exist for both
models on the locked test manifest. The report carries these explicit labels:
`NOT_ISOLATED_SINGLE_HOST`, `UNTRUSTED_CLIENT_CLAIMS`, `NOT_AUDITED`, and
`CENTRALIZED_DEFAULTS_UNVERIFIED`.

## Synthetic Flower/GPU smoke

Use this only to check Docker GPU access and the toy Flower app. It does not
need the stage-35 data, checkpoint, runtime gates, or server evaluation.

```bash
cd "$HOME/workspace/HDSCapstone_DeepVariant"
docker build -f workflows/brev/Dockerfile -t dvfed-brev-smoke:0.1 .
docker run --rm --gpus all --shm-size=2g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/runs/.home -e FLWR_HOME=/runs/.flwr \
  -v "$PWD:/repo:ro" -v "$PWD/workflows/brev/runs:/runs" \
  dvfed-brev-smoke:0.1 /repo /runs
```
