# Checks each stage of the conversion on real labelled examples, outside Parabricks.
# Usage (in the dv_onnx env): python3 check_onnx.py <savedmodel dir> <model.onnx> "<test tfrecord glob>"
import sys, glob
import numpy as np
import tensorflow as tf
import onnxruntime as ort

sm_dir, onnx_path, pattern = sys.argv[1:4]

X, y = [], []
for r in tf.data.TFRecordDataset(glob.glob(pattern), compression_type="GZIP").take(128):
    f = tf.train.Example.FromString(r.numpy()).features.feature
    shape = list(f["image/shape"].int64_list.value)
    X.append(np.frombuffer(f["image/encoded"].bytes_list.value[0], np.uint8).reshape(shape))
    y.append(f["label"].int64_list.value[0])
X = np.stack(X).astype(np.float32); y = np.array(y)       # raw 0-255, exactly 128 = the fixed batch
print("labels", np.bincount(y, minlength=3), "input shape", X.shape)

def report(name, probs):
    p = np.asarray(probs).argmax(1)
    print(f"{name:28s} accuracy {(p == y).mean():.3f}  predicted {np.bincount(p, minlength=3)}")

sm = tf.saved_model.load(sm_dir).signatures["serving_default"]
report("SavedModel (raw input)", list(sm(input=tf.constant(X)).values())[0])

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
i, o = sess.get_inputs()[0], sess.get_outputs()[0]
print("ONNX input", i.name, i.shape, "output", o.name, o.shape)
report("ONNX (raw input)", sess.run([o.name], {i.name: X})[0])
report("ONNX (pre-scaled input)", sess.run([o.name], {i.name: (X - 128) / 128})[0])
report("ONNX (input / 255)", sess.run([o.name], {i.name: X / 255})[0])
