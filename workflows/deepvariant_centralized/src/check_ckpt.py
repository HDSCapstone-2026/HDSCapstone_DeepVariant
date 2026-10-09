# Sanity check for the export step: does the checkpoint actually load, and which input scaling does the model expect?
# Usage: python3 check_ckpt.py <ckpt_prefix> <example_info.json> "<test tfrecord glob>"
import sys, glob, json
import numpy as np
import tensorflow as tf
from deepvariant import keras_modeling

prefix, info, pattern = sys.argv[1:4]
shape = json.load(open(info))["shape"]

def build():
    m = keras_modeling.inceptionv3(shape, init_backbone_with_imagenet=False)
    return m, m.get_layer("classification").kernel.numpy().copy()

# Read 512 labelled examples from the held-out test set
X, y = [], []
for r in tf.data.TFRecordDataset(glob.glob(pattern), compression_type="GZIP").take(512):
    f = tf.train.Example.FromString(r.numpy()).features.feature
    X.append(np.frombuffer(f["image/encoded"].bytes_list.value[0], np.uint8).reshape(shape))
    y.append(f["label"].int64_list.value[0])
X = np.stack(X).astype(np.float32); y = np.array(y)
print("labels", np.bincount(y, minlength=3))

for how in ["tf.train.Checkpoint(model=...)", "model.load_weights"]:
    model, w0 = build()
    try:
        if how.startswith("tf.train"):
            tf.train.Checkpoint(model=model).restore(prefix).expect_partial()
        else:
            model.load_weights(prefix).expect_partial()
    except Exception as e:
        print(f"== {how}: failed: {e}"); continue
    loaded = not np.allclose(w0, model.get_layer("classification").kernel.numpy())
    print(f"== {how}: weights loaded = {loaded}")
    for name, inp in [("raw 0-255", X), ("scaled (x-128)/128", (X - 128) / 128)]:
        p = model.predict(inp, batch_size=128, verbose=0).argmax(1)
        print(f"   {name:20s} accuracy {(p == y).mean():.3f}  predicted {np.bincount(p, minlength=3)}")
