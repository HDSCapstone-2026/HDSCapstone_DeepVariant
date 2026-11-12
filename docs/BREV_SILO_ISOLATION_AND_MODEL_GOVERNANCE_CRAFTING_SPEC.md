# Brev container isolation, model governance, and label-shuffle rejection experiment

**Status:** Proposed design for AFR, AMR, EAS, EUR, and SAS clients with a central server and evaluator

## Purpose

The prior pilot exercised local training, update aggregation, checkpoint writing, and evaluation. Its client processes shared one Brev host and account. It tested the software path; it did not establish boundaries between independent sites.

This specification describes container controls for five population clients and a central service. It also defines a controlled experiment in which one client's training labels are shuffled. The central evaluation labels remain correct and sealed. The experiment checks whether the central release gate detects the resulting performance loss and keeps the candidate model from becoming active.

## Container deployment

Run six separate Brev VMs: one each for AFR, AMR, EAS, EUR, and SAS, plus one for the central server and evaluation service. Each VM runs pinned containers for the DeepVariant pipeline. Site data, credentials, runtime configuration, and writable outputs stay on that site's VM. The central VM stores the initial/global model registry and held-out evaluation data.

Each site uses a separate volume and storage credential. Mount only the site's own reads, labels, and prepared examples into its containers. Mount inputs read-only. Give each run a separate writable output volume for logs, local checkpoints, and the packaged update. Do not mount a shared parent directory containing all sites into every VM. The central evaluation data and truth files stay on the central VM and are never mounted in a site container.

Build training and evaluation images from pinned source revisions and record each immutable image digest. Keep DeepVariant, Parabricks/MakeExamples, CUDA, system libraries, and helper scripts at known versions. Generate a software bill of materials for each image. Sign images before publishing them to the private registry; verify the signature and digest when each VM pulls an image. Store site certificates and registry credentials outside the image and inject them through read-only secret mounts or a managed secret service.

Run containers as an unprivileged numeric user. Set the root filesystem read-only, drop Linux capabilities, prohibit privilege escalation, apply a restrictive seccomp profile, limit process counts, CPU, memory, and temporary storage, and use a private container network. Give GPU access only to the site training container and central inference container that require it. Do not mount the Docker socket, host PID namespace, host IPC namespace, or broad home directories. Keep host administration separate from site service accounts.

An example site container policy is:

```yaml
services:
  deepvariant-site:
    image: ${PINNED_TRAINING_IMAGE_DIGEST}
    user: "${SITE_UID}:${SITE_GID}"
    read_only: true
    cap_drop: [ALL]
    security_opt:
      - no-new-privileges:true
      - seccomp:./seccomp-site.json
    pids_limit: ${SITE_PIDS_LIMIT}
    cpus: ${SITE_CPU_LIMIT}
    mem_limit: ${SITE_MEMORY_LIMIT}
    gpus: all
    tmpfs:
      - /tmp:rw,noexec,nosuid,nodev,size=${SITE_TMPFS_LIMIT}
    volumes:
      - ${SITE_INPUT_ROOT}:/inputs:ro
      - ${SITE_RUN_ROOT}:/run/site:rw
      - ${SITE_SECRET_ROOT}:/run/secrets:ro
    networks: [site-to-central]
```

Keep one private Compose configuration per site. Its environment values point only to that site's paths. Keep these files, secrets, and actual host paths outside Git. Test the image and GPU configuration on the Brev account before preparing research data; NVIDIA runtime support and rootless-container compatibility depend on the installed host configuration.

On the central VM, run the Flower server, checkpoint validator, model registry, and evaluator as separate services. The server container receives update packages and writes candidate aggregates. The validator receives a candidate model and the pinned runtime. The evaluator alone mounts the central guard-set reads and true labels, read-only. It writes only approved aggregate metrics and evidence to a central output volume. This separation reduces accidental data access between services. The central VM administrator remains able to access its volumes and is part of the trusted computing boundary.

Containers on one shared VM do not provide independent-site isolation from the VM owner or container-runtime administrator. A single-VM setup can test container policies and update handling. The five-site isolation claim requires separate VMs, separate credentials, and cross-access denial checks. Brev network access, firewall behavior, storage separation, and organization-administrator permissions must be confirmed for the actual account before the deployment is described as isolated.

## Network and site identity

Give each site a separate client certificate and private key. The central endpoint requires mutual TLS. The server maps the certificate to exactly one of AFR, AMR, EAS, EUR, or SAS. It does not rely on a site name supplied only inside the Flower message. Each certificate has an owner, expiration, revocation path, and rotation procedure.

Each site container can contact the central service through an authenticated private route. Site containers have no route to each other. Restrict SSH to approved operators. Do not expose the Flower service on a public port. If Brev cannot provide private peer routing, use an approved encrypted overlay or a relay where the clients initiate authenticated outbound connections. Log authentication, failed access attempts, round participation, and administrative changes centrally.

Test the boundary before placing real data on the VMs. From each site, attempt to read each other site's input volume and the central test volume; all attempts must fail. Confirm each client can reach the server endpoint and that the server rejects a certificate presented as another site. Check the host mounts and container configuration directly; directory names alone do not establish access control.

## Model and update records

Every run has a unique ID and records the source commit, effective configuration hashes, container digests, model schema, starting checkpoint ID, and parent checkpoint. Each client records its site identity, input-manifest digest, local example digest, trainable-variable audit, local training settings, and update checksum. The central record includes accepted client identities, aggregation method and weights, candidate model digest, evaluation evidence, approval identities, release time, and any rollback.

Store each update and model in an immutable directory. The client signs a canonical update manifest containing its site ID, experiment ID, round ID, parent model ID, schema hash, training-example count, and full payload digest. The server verifies the signature and every field before placing the update in quarantine. Reject duplicate or stale updates, mismatched parents, unexpected tensors, invalid shapes or data types, non-finite values, hash failures, and unregistered clients. Require a valid update from all five sites for this protocol. If a site is missing or an update fails validation, the round does not produce an active model.

An accepted Flower message does not activate a checkpoint. The aggregate first becomes a candidate. The central validator checks its schema, parent lineage, runtime compatibility, payload digest, restore/load behavior, save/reload round trip, and a small inference result. The evidence is bound to the exact code, configuration, image, schema, and payload hashes.

The performance gate then compares the candidate with its parent on a centrally held governance set using the same reads, true labels, caller settings, and scoring settings. Predeclare the primary metrics and the maximum acceptable regression before training. A release may proceed only if the candidate passes compatibility checks, stays within the predeclared performance limits, and receives approval from two separate roles: the model operator and an independent model approver. Record both signatures. A failed candidate remains rejected; the current approved model remains active.

Keep the final research benchmark separate from the governance set. The governance set may be used for candidate approval. The final benchmark is opened only after the selected model is frozen and is not reused to tune the release threshold.

## Label-shuffle experiment

The manipulation belongs in one site's **training labels**. Shuffle the labels among that site's training examples using a recorded random seed. Keep the site's read examples and validation labels unchanged. Preserve the original files and create a separate, immutable attack-condition dataset so the intervention can be audited and repeated. The shuffled-label dataset is mounted read-only in the designated client container.

Do not shuffle the labels used to score the central model. The evaluator must use the original, correct held-out labels. If test labels are shuffled, the measured score no longer reports the model's performance and cannot support an update rejection decision.

Create the attack data by permuting only the supervised label field across that site's prepared training examples. Keep each read/image tensor attached to its original example, preserve the record format and example count, and leave sample assignments and validation data unchanged. Record the random seed, permutation digest, source-data digest, and output-data digest. This makes the intervention reproducible and confirms that the intended label field was the only field changed.

Run the experiment in two registered conditions. In the clean condition, all five sites train on their correct labels. In the attack condition, four sites use their correct labels and one designated site trains on the shuffled labels. Both conditions start from the same approved checkpoint and use the same cohort assignment, training settings, aggregation weights, runtime images, and round schedule. The client updates are processed through the ordinary signature, schema, and compatibility checks. Record each site's validation results in both conditions.

The experiment's target is the **central performance gate**. If a normal site-level performance rule blocks the shuffled-label update before it reaches the server, record that local rejection and mark the central-gate test as not exercised. To test the central gate itself, use a separately registered experiment policy in which local validation is recorded but does not block this controlled update; structural, identity, and compatibility checks remain mandatory. This exception applies only to the isolated experiment and does not alter production release policy. The central gate receives no special pass rule for the attack condition. An independent experiment record tracks the condition, policy, and random seed for later reporting.

Before either update round, the central evaluator measures the active parent checkpoint on a sealed governance set with correct labels. After aggregation, it evaluates the candidate on that same set. This governance set is reserved for model approval; keep the final research test set separate and use it only after model selection. Compare parent and candidate with paired per-sample SNP and indel metrics. Predeclare the regression threshold from clean-control variability and the study's acceptable loss. One suitable rule is to reject a candidate if the lower confidence bound for the paired change in a primary metric falls below the permitted regression margin. Report the threshold, metric, interval method, and all site-level condition assignments.

If the shuffled-label candidate crosses the rejection threshold, the server marks the candidate and its round rejected, records the evidence, and leaves the parent checkpoint active. The client update can be technically well-formed and correctly signed while the resulting aggregate fails the performance gate. That distinction is central to the experiment: compatibility checks establish that the update can be read; the performance gate determines whether the model is safe to release under the study's rule.

The label-shuffle condition is expected to reduce performance, but this outcome is not guaranteed. Aggregation can dilute one site's effect, and the effect depends on local data and update weight. Set the shuffle procedure and rejection threshold using a separate development set, then lock both before evaluating the sealed governance set. If the candidate does not cross the threshold, report that the gate did not detect a material decline under the tested condition. Do not change the threshold after seeing the result. A separately generated, known-invalid tensor update can serve as a software positive control for the rejection machinery; report it separately from the biological label-shuffle result.

## Approval, release, and rollback

Use these model states: `candidate`, `compatibility_passed`, `performance_passed`, `approved`, `active`, `rejected`, and `withdrawn`. Each transition records who or what authorized it, the evidence hash, and the time. The aggregator cannot write directly to the active-model location.

Store approved models at immutable paths. Sites verify the release signature, payload digest, schema, runtime, and parent ID before loading. Maintain an atomic `active` pointer and a `last_known_good` pointer. A rollback stops new rounds, withdraws the affected model, records the reason, and points `active` to the prior approved model. Clients reject the withdrawn model and retain the last known good copy. Run and record a restore/inference check after rollback. Preserve all candidates and logs for review.

## Implementation sequence and completion criteria

First, test the container policies and governance state transitions with synthetic updates on a single VM. This phase checks image pinning, mount restrictions, malformed updates, signatures, approval flow, rejection, and rollback. Label this run as a single-host software test.

Next, deploy one site container on each of five separate Brev VMs and the central services on a sixth VM. Verify network identity and cross-site read denial before copying study data. Run the clean and label-shuffle conditions against the governance set. Keep the central test truth unchanged and isolated from all client mounts. Verify that a rejected candidate leaves the parent active and that rollback restores the last approved model.

The isolation and governance experiment passes when the five client identities are independently authenticated, every site-to-site and site-to-test data access attempt is denied, all five valid updates are required for aggregation, and the model release gate checks both compatibility and performance. The label-shuffle test passes its rejection objective when the corrupted-label candidate exceeds the predeclared regression limit, is rejected, and never becomes active. If the measured decline stays within the limit, report the non-detection result accurately. The final report records Brev administrator access, the container images and configuration hashes, the intervention, the correct central labels, the paired model scores, and the release decision.

## Repository implementation areas

Use `workflows/deepvariant_federated/config/sites.example.yaml` as the starting point for the five site identities and `site_controller.example.yaml` for each local container's paths. Keep the central test runtime and model registry in central-only configuration. Extend the Flower strategy to bind authenticated certificates to site IDs and to require all five updates. Extend the checkpoint validation and promotion scripts so round aggregates receive content-bound compatibility evidence and performance-gate evidence before approval. Use immutable bundle paths and an atomic active pointer for release and rollback.

Keep actual site manifests, data paths, keys, Brev tokens, certificates, and per-instance Compose files outside Git. Commit generic container profiles, non-secret policy templates, validators, and this specification.
