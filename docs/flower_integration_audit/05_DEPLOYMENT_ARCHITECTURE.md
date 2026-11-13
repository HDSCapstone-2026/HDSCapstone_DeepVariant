# 05 — Deployment architecture

## Recommended initial topology

Use a single FASRC/Cannon cluster and keep the orchestration lightweight:

```mermaid
flowchart LR
    SB[Flower ServerApp + SuperLink<br/>long-lived controller allocation]
    C1[SuperNode/ClientApp<br/>silo_AFR]
    C2[SuperNode/ClientApp<br/>silo_AMR]
    C3[SuperNode/ClientApp<br/>silo_EAS]
    C4[SuperNode/ClientApp<br/>silo_EUR]
    C5[SuperNode/ClientApp<br/>silo_SAS]
    J1[SLURM local training jobs]
    J2[SLURM local training jobs]
    J3[SLURM local training jobs]
    J4[SLURM local training jobs]
    J5[SLURM local training jobs]
    D1[(Silo-local BAM/truth/reference)]
    D2[(Silo-local BAM/truth/reference)]
    D3[(Silo-local BAM/truth/reference)]
    D4[(Silo-local BAM/truth/reference)]
    D5[(Silo-local BAM/truth/reference)]
    SB --> C1 & C2 & C3 & C4 & C5
    C1 --> J1 --> D1
    C2 --> J2 --> D2
    C3 --> J3 --> D3
    C4 --> J4 --> D4
    C5 --> J5 --> D5
    J1 --> C1
    J2 --> C2
    J3 --> C3
    J4 --> C4
    J5 --> C5
```

The ServerApp/SuperLink should run in a long-lived controller allocation on an approved cluster node, not on a login node. Each client controller should have access only to its silo's manifests and data root. The heavy DeepVariant work remains in ordinary SLURM GPU jobs submitted by the client runner.

## Component placement

| Component | Recommended location | Reason |
|---|---|---|
| Flower ServerApp/SuperLink | One dedicated controller allocation with a known hostname/port | Stable round coordination and global checkpoint storage. |
| Five SuperNodes/ClientApps | One lightweight controller process per silo, subject to cluster policy | Keeps silo credentials and paths local; delegates expensive work to SLURM. |
| Nextflow controllers | Invoked by the silo client runner or a site-specific controller job | Reuses the existing pipeline and SLURM executor. |
| DeepVariant training | SLURM GPU jobs in the configured `gpu` queue | Matches `nextflow.config:51-60`. |
| Silo datasets | Separate site-owned directories | Prevents accidental cross-silo reads and simplifies audit. |
| Global checkpoints | Server-owned, versioned shared directory | Clients receive read-only round inputs; only the server writes global versions. |
| Local checkpoints/logs | Site-owned round directories | Avoids exposing raw local artifacts to the server. |

## Networking assumptions

The repository contains no Flower networking or port configuration, so cluster networking is **unknown** and must be verified before deployment. Do not assume that compute nodes accept inbound connections or that login nodes may host long-running services.

The deployment decision should be made in this order:

1. Confirm whether a controller allocation can accept connections from compute-node client processes.
2. Confirm whether client processes have outbound access to the SuperLink host and approved port.
3. Confirm whether the cluster permits long-lived processes for the expected experiment duration.
4. Confirm whether firewall rules, DNS, and hostnames remain stable across allocations.
5. Configure client identity and authentication; do not use unauthenticated public endpoints.

If direct multi-process communication is blocked, run a Flower simulation or a single-allocation test first. A production workaround should be approved by cluster administrators rather than implemented as an ad hoc tunnel.

## Single-cluster simulation

The current harness already supports a local sequential simulation through `server_app.run_federated` (`server_app.py:16-26`) and `configs/test.yaml` (`num_clients: 3`, `num_rounds: 3`). This is the safest first integration test because it does not depend on inter-node networking.

For a DeepVariant pilot, a single SLURM allocation could run five site clients sequentially or concurrently, each with a different site-local path. This validates checkpoint conversion and round semantics but does not prove multi-node Flower networking or production isolation.

## Multi-process deployment

Only after the single-allocation test passes should the project run five independent clients. Each client needs:

- a stable `site_id` matching the silo assignment file;
- a site-specific data-root allowlist;
- a unique output and log root;
- a client identity/authentication token;
- a bounded local job timeout;
- a known SuperLink endpoint;
- a policy for missing/late clients.

The ServerApp must never receive BAM/CRAM paths that it can open, sample-level VCFs, or raw predictions. It should receive only validated model updates and aggregate metrics.

## Resource management

The current training allocation is 16 CPUs, 200 GB, and one A100 80 GB GPU for up to 24 hours (`nextflow.config:51-60`). Inference uses four CPUs and one A100 40 GB GPU (`:62-80`). These are centralized defaults, not validated federated allocations.

Launching a full Nextflow graph per federated round may duplicate expensive CRAM streaming, BAM indexing, example generation, and shuffling. The first design should measure whether examples can be prepared once per silo and reused across rounds. If the model/training contract requires regeneration, the round budget must include this overhead and the Nextflow work directory must be round-scoped.

Avoid nested SLURM allocations. The Flower client should either:

- run as a lightweight process with permission to submit child jobs, or
- itself be a controller job that submits/monitors a separate training job under an explicitly supported cluster pattern.

Do not call `salloc` or launch an interactive allocation from a client.

## Data isolation

The silo assignment file is not an access-control mechanism. Before production use, create a manifest-to-path mapping and enforce:

- no path outside the site's allowlisted root;
- no shared writable output directory across sites;
- read-only global checkpoint input;
- per-site temporary/work paths;
- independent truth and confident-region resources where required;
- no sample-level records in centralized logs or metrics.

The existing synthetic test (`workflows/deepvariant_federated/flower_app/tests/test_data_isolation.py`) validates site path mapping only; it does not validate OS permissions, container mounts, or real genomic files.

## Lightweight monitoring

Use the existing repository conventions—CSV metrics and JSON summaries—as a starting point, but add round-scoped structured JSONL:

```text
<experiment>/
  global/
    rounds.jsonl
    checkpoints/round_0000/
    checkpoints/round_0001/
  sites/<silo_id>/rounds/<round_id>/
    request.json
    job.json
    events.jsonl
    metrics.json
    result.json
    logs/
```

The global event stream should include connected/accepted clients, round start/end, valid update count, aggregate checkpoint ID, update norms, and failure reasons. The site event stream should include SLURM job ID/state, Nextflow run ID, local training status, checkpoint validation, and metric publication.

This is sufficient for a pilot; no database or persistent service is required yet.
