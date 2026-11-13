"""QUAL distribution at each training checkpoint, scored on a fixed set of validation examples.

For every EMA checkpoint (plus, optionally, the stock checkpoint as step 0), predict genotype
probabilities for the same validation examples and compute DeepVariant's QUAL for each called
variant: QUAL = -10 * log10(P(hom-ref)), capped at 99. Each call is tagged with its training label:
  TP-like = called variant, label is a variant (1000G);  FP-like = called variant, label hom-ref.
The 1000G labels miss real variants, so some "FP-like" calls are true variants (same caveat as hap.py on 1KGP).

Usage (inside the same container/python that runs train_frozen.py, with --nv):
  python qual_by_step.py OUT_DIR CKPT_DIR "EXAMPLES_GLOB" [STOCK_CKPT_PREFIX]
Writes OUT_DIR/qual_by_step.tsv.gz (step, status, qual) and OUT_DIR/qual_by_step_summary.csv.
"""
import glob, gzip, os, re, sys
import numpy as np
import tensorflow as tf
from deepvariant import keras_modeling

out, ckpt_dir, ex_glob = sys.argv[1], sys.argv[2], sys.argv[3]
stock = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)

# ---- examples: decode once, keep in memory --------------------------------------------------
files = sorted(glob.glob(ex_glob))
print(f"{len(files)} example files", flush=True)
feat = {"image/encoded": tf.io.FixedLenFeature([], tf.string),
        "image/shape": tf.io.FixedLenFeature([3], tf.int64),
        "label": tf.io.FixedLenFeature([], tf.int64)}

def parse(r):
    e = tf.io.parse_single_example(r, feat)
    img = tf.reshape(tf.io.decode_raw(e["image/encoded"], tf.uint8), e["image/shape"])
    return img, e["label"]                                 # uint8; scaled per batch below (memory)

N = int(os.environ.get("N_EXAMPLES", "100000"))            # same examples for every checkpoint
per_file = max(1, N // max(1, len(files)))                 # equal share from each validation exome
ds = tf.data.Dataset.from_tensor_slices(files).interleave(
    lambda f: tf.data.TFRecordDataset(f, compression_type="GZIP").take(per_file),
    cycle_length=16, num_parallel_calls=16, deterministic=True).map(parse, num_parallel_calls=16)
imgs, labels = [], []
for x, y in ds.batch(4096):
    imgs.append(x.numpy()); labels.append(y.numpy())
imgs, labels = np.concatenate(imgs), np.concatenate(labels)
shape = imgs.shape[1:]
print(f"{len(labels):,} examples, shape {shape}, label counts {np.bincount(labels)}", flush=True)

# ---- checkpoints, by step -----------------------------------------------------------------------
ckpts = []
for f in glob.glob(f"{ckpt_dir}/checkpoint-*.index"):
    m = re.search(r"checkpoint-(\d+)-", os.path.basename(f))
    if m: ckpts.append((int(m.group(1)), f[:-len(".index")]))
ckpts.sort()
if stock: ckpts.insert(0, (0, stock))
print("steps:", [s for s, _ in ckpts], flush=True)

model = keras_modeling.inceptionv3(input_shape=shape, weights=None, init_backbone_with_imagenet=False)

rows, summ = [], []
for step, prefix in ckpts:
    model.load_weights(prefix).expect_partial()
    p = np.concatenate([model.predict_on_batch((imgs[i:i + 512].astype(np.float32) - 128.0) / 128.0)
                        for i in range(0, len(imgs), 512)])   # DeepVariant's training-time scaling
    called = p.argmax(1) > 0
    qual = np.minimum(-10 * np.log10(np.clip(p[:, 0], 1e-10, 1)), 99.0)
    status = np.where(labels > 0, "TP", "FP")
    for st in ("TP", "FP"):
        q = qual[called & (status == st)]
        summ.append(dict(step=step, status=st, n=len(q), p10=np.percentile(q, 10), median=np.median(q),
                         p90=np.percentile(q, 90), pct_lt10=100 * (q < 10).mean()))
        rows.append(np.c_[np.full(len(q), step), np.full(len(q), st), np.round(q, 2)])
    s = summ[-2]
    print(f"step {step}: called {called.sum():,}, TP median QUAL {s['median']:.1f}, <10 {s['pct_lt10']:.1f}%", flush=True)

import pandas as pd
pd.DataFrame(summ).round(2).to_csv(f"{out}/qual_by_step_summary.csv", index=False)
with gzip.open(f"{out}/qual_by_step.tsv.gz", "wt") as fh:
    fh.write("step\tstatus\tqual\n")
    for r in rows:
        np.savetxt(fh, r, fmt="%s", delimiter="\t")
print("done", flush=True)
