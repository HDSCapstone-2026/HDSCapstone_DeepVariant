"""
1. Rebuilds the network the way call_variants does, 
2. loads models checkpoint
3. and writes a SavedModel
"""


import json, sys
import tensorflow as tf
from deepvariant import keras_modeling

ckpt_prefix, example_info, out_dir = sys.argv[1:4]
shape = json.load(open(example_info))["shape"]          # e.g. [100, 221, 7]

model = keras_modeling.inceptionv3(shape, init_backbone_with_imagenet=False)
tf.train.Checkpoint(model=model).restore(ckpt_prefix).expect_partial()

@tf.function(input_signature=[tf.TensorSpec([None] + shape, tf.float32, name="input")])
def serve(x):
    return {"probs": model(x, training=False)}

tf.saved_model.save(model, out_dir, signatures={"serving_default": serve})
print("exported", ckpt_prefix, "shape", shape)