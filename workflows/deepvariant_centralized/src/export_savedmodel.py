"""
1. Rebuilds the network the way call_variants does, 
2. loads models checkpoint
3. and writes a SavedModel
"""


import json, sys
import numpy as np
import tensorflow as tf
from deepvariant import keras_modeling

ckpt_prefix, example_info, out_dir = sys.argv[1:4]
shape = json.load(open(example_info))["shape"]          # e.g. [100, 221, 7]

model = keras_modeling.inceptionv3(shape, init_backbone_with_imagenet=False)
before = model.get_layer("classification").kernel.numpy().copy()

def loaded():
    return not np.allclose(before, model.get_layer("classification").kernel.numpy())

# Keras-format checkpoints (the pretrained WGS model) load with load_weights.
# Fall back to tf.train.Checkpoint for checkpoints saved that way. Fail loudly if neither works.
try:
    model.load_weights(ckpt_prefix).expect_partial()
except Exception as e:
    print("load_weights failed:", e)

if not loaded():
    tf.train.Checkpoint(model=model).restore(ckpt_prefix).expect_partial()
if not loaded():
    sys.exit(f"ERROR: no weights loaded from {ckpt_prefix}")

@tf.function(input_signature=[tf.TensorSpec([None] + shape, tf.float32, name="input")])
def serve(x):
    # x = (x - 128.0) / 128.0     # pixel scaling call_variants applies before the model
    return {"probs": model(x, training=False)}

tf.saved_model.save(model, out_dir, signatures={"serving_default": serve})
print("exported", ckpt_prefix, "shape", shape)