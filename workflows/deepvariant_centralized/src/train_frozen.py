"""Runs DeepVariant's train with the early layers of InceptionV3 frozen.

Usage: python3 train_frozen.py --freeze_through=mixed8 <the usual train flags>

  --freeze_through=none     train every layer (same as /opt/deepvariant/bin/train)
  --freeze_through=mixed8   train inception blocks 9-10 + the classification head
  --freeze_through=mixed10  train the classification head only

Needs the extracted train.zip on PYTHONPATH (see the Train process).
Frozen BatchNorm layers also stop updating their moving mean/variance.
"""
from absl import app, flags, logging
import tensorflow as tf

from deepvariant import keras_modeling
from deepvariant import train as dv_train

_FREEZE = flags.DEFINE_string(
    'freeze_through', 'mixed8',
    'Freeze every layer up to and including this one (by Keras layer name); '
    '"none" disables freezing.')

# _SCHED = flags.DEFINE_string(
#     'lr_schedule', 'default',
#     'default: DeepVariant exponential decay; cosine: linear warmup then cosine decay to 0 over the run.')
# _WARM = flags.DEFINE_integer('cosine_warmup_steps', 2000, 'Warmup steps for --lr_schedule=cosine.')

# _exp_decay = tf.keras.optimizers.schedules.ExponentialDecay


# def _lr_schedule(initial_learning_rate, decay_steps, **kwargs):
#   # train.py builds ExponentialDecay(initial_learning_rate=lr, decay_steps=steps_per_epoch *
#   # learning_rate_num_epochs_per_decay, ...). For cosine, the Train command sets
#   # learning_rate_num_epochs_per_decay = num_epochs, so decay_steps = total training steps.
#   if _SCHED.value != 'cosine':
#     return _exp_decay(initial_learning_rate=initial_learning_rate, decay_steps=decay_steps, **kwargs)
#   w = _WARM.value
#   logging.info('LR SCHEDULE cosine: peak %g, warmup %d steps from %g, total %d steps',
#                initial_learning_rate, w, initial_learning_rate / 10, decay_steps)
#   return tf.keras.optimizers.schedules.CosineDecay(
#       initial_learning_rate=initial_learning_rate / 10, decay_steps=decay_steps - w, alpha=0.0,
#       warmup_target=initial_learning_rate, warmup_steps=w)

_build = keras_modeling.inceptionv3
_clone = tf.keras.models.clone_model


def _frozen_inceptionv3(*args, **kwargs):
  model = _build(*args, **kwargs)        # builds the model and loads init_checkpoint
  cut = _FREEZE.value
  if cut != 'none':
    names = [l.name for l in model.layers]
    if cut not in names:
      raise ValueError(f'--freeze_through={cut} is not a layer; mixed layers: '
                       f'{[n for n in names if n.startswith("mixed")]}')
    last = names.index(cut)
    for i, layer in enumerate(model.layers):
      layer.trainable = i > last
  n_train = sum(int(tf.size(v)) for v in model.trainable_variables)
  n_all = sum(int(tf.size(v)) for v in model.variables)
  logging.info('FREEZE freeze_through=%s: %d of %d layers trainable, '
               '%d of %d variables trainable', cut,
               sum(l.trainable for l in model.layers), len(model.layers),
               n_train, n_all)
  return model


def _clone_keep_trainable(model, *args, **kwargs):
  # train.py clones the model for EMA; keep the frozen flags identical so the
  # EMA averages line up with the trainable variables.
  copy = _clone(model, *args, **kwargs)
  for src, dst in zip(model.layers, copy.layers):
    dst.trainable = src.trainable
  return copy

_WARM_START = flags.DEFINE_float(
    'warmup_start_lr', -1.0,
    'Learning rate at step 0 of the warmup; <0 keeps the DeepVariant default (learning_rate/10).')
_LinearWarmup = dv_train.optimization.LinearWarmup


def _linear_warmup(*args, **kwargs):
  if _WARM_START.value >= 0:
    logging.info('WARMUP start lr %s (DeepVariant default %s)',
                 _WARM_START.value, kwargs.get('warmup_learning_rate'))
    kwargs['warmup_learning_rate'] = _WARM_START.value
  return _LinearWarmup(*args, **kwargs)


dv_train.optimization.LinearWarmup = _linear_warmup
keras_modeling.inceptionv3 = _frozen_inceptionv3
tf.keras.models.clone_model = _clone_keep_trainable

if __name__ == '__main__':
  logging.set_verbosity(logging.INFO)
  app.run(dv_train.main)
