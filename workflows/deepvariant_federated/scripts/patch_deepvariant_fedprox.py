#!/usr/bin/env python3
"""Apply the pinned DeepVariant r1.10 FedProx hook to its packaged trainer.

This intentionally patches the DeepVariant 1.10 training loop rather than
wrapping the ordinary CLI. It fails closed if the expected upstream blocks are
not present, since running an unmodified train.py would silently be FedAvg.
The resulting source tree is local to the immutable attempt work directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


MARKER = "# FEDPROX_HOOK_DEEPVARIANT_R1_10"

FLAGS_ANCHOR = "config_flags.DEFINE_config_file('config', None)\n"
MODEL_ANCHOR = """    model = keras_modeling.inceptionv3(
        input_shape=input_shape,
        weights=config.init_checkpoint,
        init_backbone_with_imagenet=config.init_backbone_with_imagenet,
        config=config,
    )
"""
LOSS_ANCHOR = """        loss = compute_loss(
            probabilities=probabilities,
            labels=labels,
            sample_weight=sample_weight,
            model_losses=model.losses,
        )
      gradients = tape.gradient(loss, model.trainable_variables)
"""
LOSS_ANCHOR_WITH_BLANK_LINE = LOSS_ANCHOR.replace(
    "        )\n      gradients = tape.gradient(",
    "        )\n\n      gradients = tape.gradient(",
)
SAVE_ANCHOR = """    model.save(use_checkpoint_path, save_format='tf')
"""
TRAIN_METRIC_RESET_ANCHOR = """          for metric in state.train_metrics:
            metric.reset_states()
"""
TUNE_METRIC_RESET_ANCHOR = """          for metric in state.tune_metrics:
            metric.reset_states()
"""
TUNE_METRIC_WRITE_ANCHOR = """        metric_writer.write_scalars(
            train_step,
            {f'tune/{x.name}': x.result() for x in state.tune_metrics},
        )
"""
LAST_STEP_COUNT_ANCHOR = "n_steps_iter = train_step % config.steps_per_iter"
TRAIN_LOOP_ANCHOR = """      for train_step in range(
          state.global_step.numpy(), num_train_steps, config.steps_per_iter
      ):
"""
NUM_TRAIN_STEPS_ANCHOR = "  num_train_steps = steps_per_epoch * config.num_epochs\n"
CKPT_MANAGER_ANCHOR = "      max_to_keep=None,\n"

FLAGS_PATCH = """config_flags.DEFINE_config_file('config', None)

_FEDPROX_MU = flags.DEFINE_float('fedprox_mu', None, 'FedProx coefficient; omitted for FedAvg.')
_FEDPROX_OBJECTIVE_METHOD = flags.DEFINE_string(
    'client_objective_method', 'fedprox', 'Local objective: fedavg or fedprox.')
_FEDERATED_SEED = flags.DEFINE_integer('federated_seed', 0, 'Deterministic local data/model RNG seed.')
_FEDERATED_RESUME_FINGERPRINT = flags.DEFINE_string(
    'resume_fingerprint', None, 'Immutable run/client/round/input fingerprint.')
_FEDERATED_ROUND_START_ID = flags.DEFINE_string(
    'round_start_checkpoint_id', None, 'Immutable round-start global checkpoint ID.')
_FEDERATED_GLOBAL_STEP = None
_FEDERATED_ORIGINAL_DROPOUT_CALL = tf.keras.layers.Dropout.call


def _federated_deterministic_dropout(layer, inputs, training=None):
  if training is not True or layer.rate <= 0:
    return _FEDERATED_ORIGINAL_DROPOUT_CALL(layer, inputs, training=training)
  if _FEDERATED_GLOBAL_STEP is None:
    raise ValueError('federated global step was not attached to the dropout stream')
  layer_seed = int(getattr(layer, '_federated_dropout_seed', 0))
  seed = tf.stack([
      tf.cast(_FEDERATED_SEED.value, tf.int32),
      tf.cast(_FEDERATED_GLOBAL_STEP * 10000 + layer_seed, tf.int32),
  ])
  return tf.nn.experimental.stateless_dropout(
      inputs, rate=layer.rate, seed=seed, noise_shape=layer.noise_shape)


tf.keras.layers.Dropout.call = _federated_deterministic_dropout
_FEDPROX_FREEZE_THROUGH = flags.DEFINE_string(
    'freeze_through', 'mixed10',
    'Freeze every InceptionV3 layer through this name; "none" trains all layers.')
_FEDPROX_ROUND_START_NPZ = flags.DEFINE_string('fedprox_round_start_npz', None, 'Ordered immutable server weights.')
_FEDPROX_SCHEMA_JSON = flags.DEFINE_string('fedprox_schema_json', None, 'Validated ordered tensor schema.')
_FEDPROX_UPDATE_NPZ = flags.DEFINE_string('fedprox_update_npz', None, 'Output raw trainable weights for Flower.')
_FEDPROX_METRICS_JSON = flags.DEFINE_string('fedprox_metrics_json', None, 'Output local training metadata.')
_FEDPROX_LAST_TRAIN_LOSS = float('nan')
_FEDPROX_LAST_VALIDATION_LOSS = float('nan')
_FEDPROX_LAST_PROXIMAL_LOSS = None

_FEDPROX_BUILD_INCEPTIONV3 = keras_modeling.inceptionv3
_FEDPROX_CLONE_MODEL = tf.keras.models.clone_model


def _fedprox_frozen_inceptionv3(*args, **kwargs):
  model = _FEDPROX_BUILD_INCEPTIONV3(*args, **kwargs)
  cut = _FEDPROX_FREEZE_THROUGH.value
  if cut != 'none':
    names = [layer.name for layer in model.layers]
    if cut not in names:
      raise ValueError('--freeze_through=%s is not a layer; mixed layers: %s' %
                       (cut, [name for name in names if name.startswith('mixed')]))
    last = names.index(cut)
    for index, layer in enumerate(model.layers):
      layer.trainable = index > last
  trainable_elements = sum(int(tf.size(variable)) for variable in model.trainable_variables)
  all_elements = sum(int(tf.size(variable)) for variable in model.variables)
  logging.info('FEDPROX_FREEZE freeze_through=%s: %d of %d layers trainable, '
               '%d of %d variables trainable', cut,
               sum(layer.trainable for layer in model.layers), len(model.layers),
               trainable_elements, all_elements)
  return model


def _fedprox_clone_keep_trainable(model, *args, **kwargs):
  # Match centralized train_frozen.py: preserve freeze flags in the EMA copy.
  clone = _FEDPROX_CLONE_MODEL(model, *args, **kwargs)
  if len(model.layers) != len(clone.layers):
    raise ValueError('DeepVariant EMA clone has a different layer count')
  for source_layer, clone_layer in zip(model.layers, clone.layers):
    clone_layer.trainable = source_layer.trainable
  return clone


keras_modeling.inceptionv3 = _fedprox_frozen_inceptionv3
tf.keras.models.clone_model = _fedprox_clone_keep_trainable
"""

HOOKS = """
def _fedprox_variable_name(variable):
  # This name is recorded as model_variable_name in the checkpoint schema.
  return getattr(variable, 'path', variable.name).split(':')[0]


def _fedprox_load_round_start(model):
  import numpy as np
  if not _FEDPROX_ROUND_START_NPZ.value or not _FEDPROX_SCHEMA_JSON.value:
    raise ValueError('FedProx requires both a round-start tensor bundle and schema')
  method = _FEDPROX_OBJECTIVE_METHOD.value
  if method not in ('fedavg', 'fedprox'):
    raise ValueError('client objective method must be fedavg or fedprox')
  if method == 'fedprox' and (_FEDPROX_MU.value is None or not np.isfinite(_FEDPROX_MU.value)
                              or _FEDPROX_MU.value <= 0):
    raise ValueError('FedProx requires an explicit finite mu > 0')
  if method == 'fedavg' and _FEDPROX_MU.value is not None:
    raise ValueError('FedAvg must not receive a FedProx mu')
  with open(_FEDPROX_SCHEMA_JSON.value, encoding='utf-8') as stream:
    schema = json.load(stream)
  variables = [item for item in schema['variables']
               if item['variable_class'] in ('trainable_weight', 'ema_inference_weight', 'non_trainable_model_state')]
  model_variables = {_fedprox_variable_name(var): var for var in model.variables}
  if len(model_variables) != len(model.variables):
    raise ValueError('DeepVariant model variable names are not unique')
  trainable = [item for item in variables if item['variable_class'] == 'trainable_weight']
  non_trainable = [item for item in variables if item['variable_class'] == 'non_trainable_model_state']
  ema = [item for item in variables if item['variable_class'] == 'ema_inference_weight']
  expected_trainable = [item.get('model_variable_name', item['name']) for item in trainable]
  actual_trainable = [_fedprox_variable_name(var) for var in model.trainable_variables]
  expected_model_names = expected_trainable + [
      item.get('model_variable_name', item['name']) for item in non_trainable]
  if set(expected_model_names) != set(model_variables):
    raise ValueError('DeepVariant model variables differ from the approved checkpoint schema')
  if len(expected_model_names) != len(set(expected_model_names)):
    raise ValueError('approved checkpoint schema has duplicate raw model variables')
  if any(name not in expected_trainable for name in actual_trainable):
    raise ValueError('a model variable outside the approved trainable set is trainable')
  actual_trainable_set = set(actual_trainable)
  expected_active_trainable = [name for name in expected_trainable
                               if name in actual_trainable_set]
  if expected_active_trainable != actual_trainable:
    raise ValueError('DeepVariant trainable variables do not match freeze_through=%s' %
                     _FEDPROX_FREEZE_THROUGH.value)
  ema_names = [item.get('model_variable_name', item['name']) for item in ema]
  if ema_names != expected_trainable:
    raise ValueError('EMA variable names do not match the checkpoint trainable variable schema')
  arrays = np.load(_FEDPROX_ROUND_START_NPZ.value, allow_pickle=False)
  if set(arrays.files) != {f'tensor_{index:05d}' for index in range(len(variables))}:
    raise ValueError('round-start tensor payload differs from the approved schema')
  round_start_by_name = {}
  for item in trainable + non_trainable:
    model_name = item.get('model_variable_name', item['name'])
    index = int(item['round_start_index'])
    variable = model_variables[model_name]
    value = arrays[f'tensor_{index:05d}']
    if list(value.shape) != item['shape'] or str(value.dtype) != item['dtype']:
      raise ValueError(f'round-start tensor schema mismatch for {item["name"]}')
    if list(variable.shape) != item['shape'] or variable.dtype.name != item['dtype']:
      raise ValueError(f'local model variable schema mismatch for {item["name"]}')
    # Assign the Flower global model after DeepVariant has restored its base
    # checkpoint, then hold an immutable Tensor snapshot for every optimizer step.
    variable.assign(value)
    round_start_by_name[model_name] = tf.stop_gradient(tf.identity(variable))
  round_start = tuple(round_start_by_name[name] for name in actual_trainable)
  logging.info('FEDERATED_HOOK_DEEPVARIANT_R1_10 active: objective=%s mu=%s schema_hash=%s',
               method, _FEDPROX_MU.value, schema.get('schema_hash', 'unavailable'))
  return variables, model_variables, round_start


def _fedprox_write_update(model, ema_model, variables, metrics):
  import numpy as np
  import math
  if not _FEDPROX_UPDATE_NPZ.value or not _FEDPROX_METRICS_JSON.value:
    raise ValueError('FedProx update and metrics output paths are required')
  raw_variables = {_fedprox_variable_name(var): var for var in model.variables}
  if len(model.variables) != len(ema_model.variables):
    raise ValueError('DeepVariant EMA model has a different variable count')
  ema_variables = {}
  for raw, ema in zip(model.variables, ema_model.variables):
    raw_name = _fedprox_variable_name(raw)
    if raw_name in ema_variables or tuple(raw.shape) != tuple(ema.shape):
      raise ValueError('DeepVariant EMA variable mapping differs from the raw model')
    ema_variables[raw_name] = ema
  arrays = {}
  for index, item in enumerate(variables):
    model_name = item.get('model_variable_name', item['name'])
    if item['variable_class'] in ('trainable_weight', 'non_trainable_model_state'):
      variable = raw_variables[model_name]
    elif item['variable_class'] == 'ema_inference_weight':
      variable = ema_variables[model_name]
    else:
      raise ValueError('unsupported federated variable class: %s' % item['variable_class'])
    arrays[f'tensor_{index:05d}'] = np.asarray(variable.numpy())
  np.savez(_FEDPROX_UPDATE_NPZ.value, **arrays)
  method = _FEDPROX_OBJECTIVE_METHOD.value
  resumed_at_completed_local_steps = bool(
      metrics.pop('resumed_at_completed_local_steps', False))
  checkpoint_dir = metrics.pop('checkpoint_dir', None)
  validation_metric_index = int(metrics.pop('validation_metric_index', -1))
  train_loss = float(_FEDPROX_LAST_TRAIN_LOSS)
  validation_loss = float(_FEDPROX_LAST_VALIDATION_LOSS)
  proximal_penalty = (
      float(_FEDPROX_LAST_PROXIMAL_LOSS.numpy()) if method == 'fedprox' else None)
  if resumed_at_completed_local_steps:
    # A completed checkpoint contains the exact model update, but DeepVariant
    # resets its rolling train metric before writing that checkpoint. The
    # restarted process also has no last optimizer-step proximal value. Mark
    # these diagnostics unavailable instead of inventing values.
    train_loss = None
    proximal_penalty = None
    if not math.isfinite(validation_loss):
      checkpoint = tf.train.latest_checkpoint(checkpoint_dir) if checkpoint_dir else None
      if not checkpoint:
        raise ValueError('completed-checkpoint recovery has no readable checkpoint')
      reader = tf.train.load_checkpoint(checkpoint)
      # The caller supplies the metric index because this helper intentionally
      # does not depend on DeepVariant's mutable training-state object.
      if validation_metric_index < 0:
        raise ValueError('completed-checkpoint recovery omitted validation metric index')
      metric_prefix = 'tune_metrics/%d' % validation_metric_index
      total = float(reader.get_tensor(metric_prefix + '/total/.ATTRIBUTES/VARIABLE_VALUE'))
      count = float(reader.get_tensor(metric_prefix + '/count/.ATTRIBUTES/VARIABLE_VALUE'))
      if count <= 0 or not math.isfinite(total / count):
        raise ValueError('completed checkpoint has no finite validation metric')
      validation_loss = total / count
  metrics['training_metric_status'] = (
      'completed_checkpoint_resume_diagnostics_unavailable'
      if resumed_at_completed_local_steps else 'observed_during_training')
  metrics['client_objective_method'] = method
  metrics['fedprox_loss_active'] = method == 'fedprox'
  metrics['fedprox_mu'] = float(_FEDPROX_MU.value) if method == 'fedprox' else None
  metrics['train_loss'] = train_loss
  metrics['validation_loss'] = validation_loss
  metrics['proximal_penalty_last_step'] = proximal_penalty
  metrics['freeze_through'] = _FEDPROX_FREEZE_THROUGH.value
  metrics['trainable_layer_count'] = int(sum(layer.trainable for layer in model.layers))
  metrics['trainable_layer_names'] = [layer.name for layer in model.layers if layer.trainable]
  metrics['trainable_variable_count'] = len(model.trainable_variables)
  metrics['trainable_variable_names'] = [_fedprox_variable_name(var) for var in model.trainable_variables]
  metrics['local_steps'] = int(metrics.pop('global_step', 0))
  metrics['eligible_examples'] = int(metrics.pop('train_examples', 0))
  requested_epochs = int(metrics.pop('num_epochs', 0))
  steps_per_epoch = int(metrics.pop('steps_per_epoch', 0))
  if requested_epochs < 1 or steps_per_epoch < 1 or metrics['local_steps'] < 1:
    raise ValueError('DeepVariant emitted invalid local step/epoch accounting')
  metrics['local_epochs'] = requested_epochs
  metrics['local_epochs_completed'] = float(metrics['local_steps']) / steps_per_epoch
  metrics['variable_names'] = [item['name'] for item in variables]
  with open(_FEDPROX_METRICS_JSON.value, 'w', encoding='utf-8') as stream:
    json.dump(metrics, stream, sort_keys=True, indent=2)


def _federated_checkpoint_components(prefix):
  import glob
  return sorted(glob.glob(prefix + '.index') + glob.glob(prefix + '.data-*'))


def _federated_sha256(path):
  import hashlib
  digest = hashlib.sha256()
  with open(path, 'rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def _federated_record_checkpoint(manager, state, experiment_dir):
  if not _FEDERATED_RESUME_FINGERPRINT.value or not _FEDERATED_ROUND_START_ID.value:
    raise ValueError('federated checkpoint fingerprint and round-start ID are required')
  step = int(state.global_step.numpy())
  latest = manager.save(checkpoint_number=step, options=_CHECKPOINT_OPTIONS)
  components = _federated_checkpoint_components(latest)
  if not components or any(not os.path.isfile(path) or os.path.getsize(path) == 0 for path in components):
    raise ValueError('TensorFlow did not write complete local recovery checkpoint files')
  record = {
      'schema_version': 1,
      'resume_fingerprint': _FEDERATED_RESUME_FINGERPRINT.value,
      'round_start_checkpoint_id': _FEDERATED_ROUND_START_ID.value,
      'client_objective_method': _FEDPROX_OBJECTIVE_METHOD.value,
      'fedprox_mu': float(_FEDPROX_MU.value) if _FEDPROX_OBJECTIVE_METHOD.value == 'fedprox' else None,
      'checkpoint_prefix': os.path.basename(latest),
      'global_step': step,
      'checkpoint_components_sha256': {os.path.basename(path): _federated_sha256(path) for path in components},
  }
  target = os.path.join(experiment_dir, 'federated_resume_state.json')
  temporary = target + '.tmp.' + str(os.getpid())
  with open(temporary, 'w', encoding='utf-8') as stream:
    json.dump(record, stream, sort_keys=True, indent=2)
    stream.write('\\n')
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temporary, target)


def _federated_validate_checkpoint(manager, state, experiment_dir):
  latest = manager.latest_checkpoint
  record_path = os.path.join(experiment_dir, 'federated_resume_state.json')
  if not latest:
    if os.path.exists(record_path):
      raise ValueError('local recovery metadata exists without a TensorFlow checkpoint')
    return 0
  if not os.path.isfile(record_path):
    raise ValueError('local TensorFlow checkpoint exists without its verified recovery record')
  with open(record_path, encoding='utf-8') as stream:
    record = json.load(stream)
  method = _FEDPROX_OBJECTIVE_METHOD.value
  expected_mu = float(_FEDPROX_MU.value) if method == 'fedprox' else None
  if (record.get('resume_fingerprint') != _FEDERATED_RESUME_FINGERPRINT.value
      or record.get('round_start_checkpoint_id') != _FEDERATED_ROUND_START_ID.value
      or record.get('client_objective_method') != method
      or record.get('fedprox_mu') != expected_mu):
    raise ValueError('local recovery checkpoint does not match this run fingerprint or checksums')
  checkpoint_name = record.get('checkpoint_prefix', '')
  if not re.fullmatch(r'ckpt-[0-9]+', checkpoint_name):
    raise ValueError('local recovery record contains an unsafe checkpoint name')
  verified_prefix = os.path.join(os.path.dirname(latest), checkpoint_name)
  components = _federated_checkpoint_components(verified_prefix)
  actual = {os.path.basename(path): _federated_sha256(path) for path in components}
  if (not components or record.get('checkpoint_components_sha256') != actual
      or int(record.get('global_step', -1)) < 0):
    raise ValueError('last recorded local checkpoint is missing or checksum-invalid')
  verified_step = int(record['global_step'])
  if os.path.basename(latest) != os.path.basename(verified_prefix):
    # A process may stop after TensorFlow commits its checkpoint pointer but
    # before the federated sidecar. Restore the prior verified snapshot.
    manager.checkpoint.restore(verified_prefix).expect_partial()
  if int(state.global_step.numpy()) != verified_step:
    raise ValueError('restored local checkpoint step differs from the sidecar')
  return verified_step


"""


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def extract_archive(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        root = destination.resolve()
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise SystemExit(f"unsafe path in DeepVariant source archive: {member.filename}")
        source.extractall(destination)
    candidates = list(destination.rglob("deepvariant/train.py"))
    if len(candidates) != 1:
        raise SystemExit(f"expected one deepvariant/train.py in source archive, found {len(candidates)}")
    return candidates[0]


def patch(source: str) -> str:
    if MARKER in source:
        raise SystemExit("refusing to patch an already-modified DeepVariant train.py")
    for anchor in (FLAGS_ANCHOR, MODEL_ANCHOR, SAVE_ANCHOR,
                   TRAIN_METRIC_RESET_ANCHOR, TUNE_METRIC_WRITE_ANCHOR,
                   LAST_STEP_COUNT_ANCHOR, TRAIN_LOOP_ANCHOR):
        if source.count(anchor) != 1:
            raise SystemExit("DeepVariant train.py does not match the supported r1.10 source anchors")
    loss_anchors = (LOSS_ANCHOR, LOSS_ANCHOR_WITH_BLANK_LINE)
    matching_loss_anchors = [anchor for anchor in loss_anchors if source.count(anchor) == 1]
    if sum(source.count(anchor) for anchor in loss_anchors) != 1:
        raise SystemExit("DeepVariant train.py loss/gradient block does not match the supported r1.10 source anchors")
    loss_anchor = matching_loss_anchors[0]

    source = source.replace("import tensorflow as tf\n", "import tensorflow as tf\nimport numpy as np\n", 1)
    source = source.replace(
        "import tensorflow as tf\nimport numpy as np\n",
        "import tensorflow as tf\nimport numpy as np\nfrom deepvariant import fedprox_objective\n",
        1,
    )
    source = source.replace(FLAGS_ANCHOR, FLAGS_PATCH, 1)
    train_start_anchor = 'def train(config: ml_collections.ConfigDict):\n  """Train a model."""\n'
    if source.count(train_start_anchor) != 1:
        raise SystemExit("DeepVariant train() entry does not match supported r1.10 source")
    source = source.replace(train_start_anchor, train_start_anchor +
        "  if _FEDERATED_SEED.value < 0:\n    raise ValueError('federated_seed must be nonnegative')\n"
        "  tf.random.set_seed(_FEDERATED_SEED.value)\n", 1)
    flags_ready_anchor = "FLAGS = flags.FLAGS\n"
    if source.count(flags_ready_anchor) != 1:
        raise SystemExit("DeepVariant train.py flags initialization does not match r1.10")
    source = source.replace(flags_ready_anchor, flags_ready_anchor + HOOKS, 1)
    ckpt_state_anchor = "  state = ckpt_manager.checkpoint\n"
    if source.count(ckpt_state_anchor) != 1:
        raise SystemExit("DeepVariant checkpoint state anchor does not match r1.10")
    source = source.replace(ckpt_state_anchor, ckpt_state_anchor +
        "  global _FEDERATED_GLOBAL_STEP\n"
        "  _FEDERATED_GLOBAL_STEP = state.global_step\n"
        "  federated_resume_steps = _federated_validate_checkpoint(ckpt_manager, state, experiment_dir)\n", 1)
    # DeepVariant 1.10's upstream final-iteration calculation uses
    # train_step % steps_per_iter. When the dataset fits in one iteration,
    # train_step is zero and the trainer silently runs zero updates. Train
    # every remaining step in the final iteration instead.
    source = source.replace(LAST_STEP_COUNT_ANCHOR, "n_steps_iter = num_train_steps - train_step", 1)
    source = source.replace(TRAIN_LOOP_ANCHOR, TRAIN_LOOP_ANCHOR +
        "        # Do not overwrite the verified resume checkpoint before TensorFlow\n"
        "        # has restored deferred optimizer slots on the first resumed step.\n"
        "        if train_step > federated_resume_steps:\n"
        "          _federated_record_checkpoint(ckpt_manager, state, experiment_dir)\n", 1)
    source, checkpoint_saves = re.subn(
        r"^(?P<indent> +)ckpt_manager\.save\(train_step, options=_CHECKPOINT_OPTIONS\)$",
        r"\g<indent>_federated_record_checkpoint(ckpt_manager, state, experiment_dir)",
        source, flags=re.MULTILINE,
    )
    if checkpoint_saves != 1:
        raise SystemExit("DeepVariant checkpoint-save call does not match the supported r1.10 source")
    source, final_checkpoint_gates = re.subn(
        r"^(?P<indent> +)if not tf\.train\.latest_checkpoint\(use_checkpoint_path\):$",
        r"\g<indent>_federated_record_checkpoint(ckpt_manager, state, experiment_dir)\n"
        r"\g<indent>if not tf.train.latest_checkpoint(use_checkpoint_path):",
        source, flags=re.MULTILINE,
    )
    if final_checkpoint_gates != 1:
        raise SystemExit("DeepVariant final checkpoint gate does not match the supported r1.10 source")
    train_iterator_anchor = "  train_ds, tune_ds = iter(train_ds), iter(tune_ds)\n"
    if source.count(train_iterator_anchor) != 1 or source.count(NUM_TRAIN_STEPS_ANCHOR) != 1:
        raise SystemExit("DeepVariant dataset iterator anchor does not match r1.10")
    source = source.replace(NUM_TRAIN_STEPS_ANCHOR, "", 1)
    source = source.replace(train_iterator_anchor, train_iterator_anchor +
        "  num_train_steps = steps_per_epoch * config.num_epochs\n"
        "  if federated_resume_steps < num_train_steps:\n"
        "    for _ in range(federated_resume_steps):\n"
        "      next(train_ds)\n", 1)
    # Model variables and the base checkpoint are both ready at this point,
    # before optimizer state or dataset iteration begins.
    source = source.replace(
        MODEL_ANCHOR,
        MODEL_ANCHOR +
        "    global _FEDPROX_LAST_PROXIMAL_LOSS\n"
        "    _FEDPROX_LAST_PROXIMAL_LOSS = tf.Variable(0.0, trainable=False, dtype=tf.float32)\n"
        "    for dropout_index, dropout_layer in enumerate([layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)], 1):\n"
        "      dropout_layer._federated_dropout_seed = dropout_index\n"
        "    fedprox_variables, fedprox_model_variables, fedprox_round_start = _fedprox_load_round_start(model)\n",
        1,
    )
    proximal = """        if _FEDPROX_OBJECTIVE_METHOD.value == 'fedprox':
          global _FEDPROX_LAST_PROXIMAL_LOSS
          proximal_loss = fedprox_objective.proximal_penalty(
              model.trainable_variables, fedprox_round_start, _FEDPROX_MU.value)
          _FEDPROX_LAST_PROXIMAL_LOSS.assign(proximal_loss)
          # Sum across mirrored replicas equals one global proximal term.
          loss += tf.nn.scale_regularization_loss(proximal_loss)
"""
    patched_loss_anchor = loss_anchor.replace(
        "      gradients = tape.gradient(loss, model.trainable_variables)\n",
        proximal + "      gradients = tape.gradient(loss, model.trainable_variables)\n",
        1,
    )
    source = source.replace(loss_anchor, patched_loss_anchor, 1)
    train_capture = """          global _FEDPROX_LAST_TRAIN_LOSS
          _FEDPROX_LAST_TRAIN_LOSS = float(state.train_metrics[-1].result().numpy())
"""
    source = source.replace(TRAIN_METRIC_RESET_ANCHOR, train_capture + TRAIN_METRIC_RESET_ANCHOR, 1)
    tune_capture = TUNE_METRIC_WRITE_ANCHOR + """        global _FEDPROX_LAST_VALIDATION_LOSS
        _FEDPROX_LAST_VALIDATION_LOSS = float(state.tune_metrics[-1].result().numpy())
"""
    source = source.replace(TUNE_METRIC_WRITE_ANCHOR, tune_capture, 1)
    save_patch = """    if not _FEDPROX_UPDATE_NPZ.value:
      model.save(use_checkpoint_path, save_format='tf')
    else:
      # Federated clients publish the schema-checked tensor update below; they
      # do not consume a SavedModel. Skip this optional export because the
      # pinned DeepVariant/Keras stack can fail serializing the InceptionV3
      # model after training has already completed successfully.
      logging.info('Skipping SavedModel export for federated tensor update')
    if config.use_ema:
      # A resume from an already-completed checkpoint skips the ordinary final
      # tune block where DeepVariant refreshes the EMA inference model. Preserve
      # the same final raw-model snapshot that DeepVariant would have used.
      ema_model.set_weights(model.get_weights())
    _fedprox_write_update(
        model, ema_model, fedprox_variables,
        {'global_step': int(state.global_step.numpy()),
         'train_examples': int(train_dataset_config.num_examples),
         'num_epochs': int(config.num_epochs),
         'steps_per_epoch': int(steps_per_epoch),
         'resumed_at_completed_local_steps': bool(federated_resume_steps >= num_train_steps),
         'checkpoint_dir': pre_ema_checkpoint_path,
         'validation_metric_index': len(state.tune_metrics) - 1},
    )
"""
    source = source.replace(SAVE_ANCHOR, save_patch, 1)
    return source.replace('r"""Train a DeepVariant Keras Model.', MARKER + '\nr"""Train a DeepVariant Keras Model.', 1)


def patch_auxiliary_sources(trainer: Path) -> dict[str, dict[str, str]]:
    """Bound checkpoint retention and make replayed data order deterministic."""
    roots = [trainer.parent]
    records: dict[str, dict[str, str]] = {}
    for filename, replacements in (
        ("keras_modeling.py", (("      max_to_keep=None,\n", "      max_to_keep=2,\n", 1),)),
        ("data_providers.py", (
            ("  if is_training:\n    file_list = tf.random.shuffle(file_list)\n",
             "  if mode == 'train':\n    file_list = tf.random.shuffle(file_list)\n", 1),
            ("    ds = ds.shuffle(\n        config.shuffle_buffer_elements, reshuffle_each_iteration=True\n    )\n",
             "    ds = ds.shuffle(\n        config.shuffle_buffer_elements,\n        seed=int(os.environ.get('DVFED_SEED', '0')),\n        reshuffle_each_iteration=False,\n    )\n", 1),
            ("      deterministic=False,\n", "      deterministic=True,\n", 3),
            ("  if is_training and config.shuffle_buffer_elements:\n",
             "  if mode == 'train' and config.shuffle_buffer_elements:\n", 1),
        )),
    ):
        matches = [path for root in roots for path in root.rglob(filename)]
        if len(matches) != 1:
            raise SystemExit(f"expected one {filename} beside the pinned trainer, found {len(matches)}")
        path = matches[0]
        original = path.read_text(encoding="utf-8")
        updated = original
        for before, after, expected_count in replacements:
            if updated.count(before) != expected_count:
                raise SystemExit(f"{filename} does not match the pinned recovery anchor: {before!r}")
            updated = updated.replace(before, after)
        path.write_text(updated, encoding="utf-8")
        records[filename] = {
            "sha256": digest(path.read_bytes()),
            "original_sha256": digest(original.encode()),
        }
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    trainer = extract_archive(args.train_zip, args.source_root)
    original = trainer.read_text(encoding="utf-8")
    updated = patch(original)
    trainer.write_text(updated, encoding="utf-8")
    auxiliary = patch_auxiliary_sources(trainer)
    objective_module = Path(__file__).with_name("fedprox_objective.py")
    objective_target = trainer.parent / "fedprox_objective.py"
    if objective_target.exists():
        raise SystemExit(f"refusing to overwrite DeepVariant objective module: {objective_target}")
    objective_target.write_bytes(objective_module.read_bytes())
    payload = trainer.read_bytes()
    objective_payload = objective_target.read_bytes()
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps({
        "hook": "deepvariant-r1.10-federated-objectives-resume-v3",
        "upstream_train_py_sha256": digest(original.encode()),
        "patched_train_py_sha256": digest(payload),
        "proximal_objective_py_sha256": digest(objective_payload),
        "auxiliary_patches": auxiliary,
        "source": str(trainer),
        "loss_site": "GradientTape before tape.gradient",
        "proximal_variables": "schema-listed trainable_weight variables",
        "freeze_policy": "centralized_train_frozen_layer_flags_and_ema_clone_policy",
        "local_step_policy": "execute_all_remaining_steps_in_final_iteration",
        "resume_input_replay_policy": "replay_dataset_prefix_only_when_optimizer_steps_remain",
        "fedavg_behavior": "ordinary DeepVariant task loss with no proximal term",
        "fedprox_behavior": "task loss plus proximal penalty against immutable round-start trainable weights",
        "saved_model_export_policy": "skip_when_federated_tensor_update_is_requested",
        "ema_finalization_policy": "refresh_ema_model_from_final_raw_model_before_federated_update",
        "checkpoint_save_policy": "preserve_verified_resume_checkpoint_until_first_completed_optimizer_step",
        "resume_policy": "restore model, optimizer, EMA optimizer slots, global step, and metrics; deterministic input replay",
        "checkpoint_retention": 2,
    }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"patched_train_py": str(trainer), "patched_sha256": digest(payload)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
