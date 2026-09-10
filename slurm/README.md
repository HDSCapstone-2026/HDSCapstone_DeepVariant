# Cannon execution validation

Connect using `ssh hwang1@login.rc.fas.harvard.edu` with the `@fasrc` VPN realm.
This validates Cannon execution, adapting the original FASSE testing spec.

Run the generic smoke test before submitting project or production workloads.
The partition, account and Python environment must first be verified on Cannon;
this directory intentionally does not assume that `test` is accessible.

On the login node, inspect `hostname`, `whoami`, `pwd`, `spart`, `sinfo`, and
`module avail python`. Use an existing project environment when available.
Do not run genomic processing on the login node.

From the remote project root, after loading the verified Python environment:

```bash
mkdir -p logs
export LOGIN_HOSTNAME="$(hostname)"
# Optional: export PYTHON_MODULE=the_exact_verified_module_name
# Optional: export PYTHON_EXECUTABLE=/path/to/existing/environment/bin/python
sbatch --partition=VERIFIED_PARTITION --account=VERIFIED_ACCOUNT \
  --export=ALL slurm/smoke_test.sh
```

Omit `--account` if the site's default account is appropriate. Record the returned
job ID; do not resubmit merely because a job is pending. Monitor with `squeue -j
JOB_ID`. After completion inspect:

```bash
cat logs/smoke_JOB_ID.out
cat logs/smoke_JOB_ID.err
sacct -j JOB_ID --format=JobID,JobName,Partition,State,ExitCode,Elapsed,AllocCPUS,MaxRSS
```

Require `COMPLETED`, `0:0`, both log files, a compute-node hostname distinct from
the recorded login hostname, and `Smoke test passed.` / `=== SUCCESS ===` in stdout.
`module list` can write normal module information to stderr; inspect its contents.
Only then create and submit a minimal project validation job. Keep its workload
on compute nodes and use one small interval/sample or the existing Nextflow tests.
A generic Python smoke test does not validate GATK, containers or scientific results.
