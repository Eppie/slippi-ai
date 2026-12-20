#!/usr/bin/env python
"""Validate a local recovery checkpoint without initializing JAX or CUDA."""

import argparse
import hashlib
import json
import pickle

import numpy as np


def policy_digest(path):
  with open(path, 'rb') as stream:
    policy = Reader(stream).load()['state']['policy']
  digest = hashlib.sha256()
  def visit(value, keys=()):
    if isinstance(value, dict):
      for key in sorted(value, key=lambda k: (type(k).__name__, str(k))):
        visit(value[key], keys + ((type(key).__name__, str(key)),))
    elif isinstance(value, (tuple, list)):
      for i, sub in enumerate(value):
        visit(sub, keys + (('index', str(i)),))
    else:
      array = np.asarray(value)
      digest.update(json.dumps([keys, array.dtype.str, array.shape]).encode())
      digest.update(np.ascontiguousarray(array).tobytes())
  visit(policy)
  return digest.hexdigest()


class Reader(pickle.Unpickler):
  def find_class(self, module, name):
    if (module, name) == ('ml_dtypes', 'bfloat16'):
      return super().find_class(module, name)
    if module.startswith('numpy') or module in ('builtins', 'collections', 'copyreg'):
      return super().find_class(module, name)
    if ((module, name) in {
        ('slippi_ai.embed', 'ItemsType'), ('slippi_ai.tf.embed', 'ItemsType'),
        ('slippi_ai.jax.agents', 'DType'), ('slippi_ai.jax.embed', 'ItemsType'),
        ('slippi_ai.jax.embed', 'OneHotPolicy'), ('slippi_ai.jax.embed', 'ControllerType'),
        ('slippi_ai.jax.rl.run_lib', 'OpponentType')}
        or module.startswith('melee')):
      return lambda value: value
    raise ValueError(f'Unexpected checkpoint global: {module}.{name}')


def validate(path, *, include_run_config=False):
  with open(path, 'rb') as stream:
    state = Reader(stream).load()
  required = {'policy', 'policy_optimizer', 'value_function', 'value_optimizer'}
  if not required <= state.get('state', {}).keys():
    raise ValueError('Checkpoint is missing model or optimizer recovery state')
  if not isinstance(state.get('step'), int) or state['step'] < 0:
    raise ValueError('Invalid checkpoint step')
  arrays = 0
  def visit(value):
    nonlocal arrays
    if isinstance(value, dict):
      for sub in value.values():
        visit(sub)
    elif isinstance(value, (tuple, list)):
      for sub in value:
        visit(sub)
    elif isinstance(value, np.ndarray):
      arrays += 1
      if not np.isfinite(value).all():
        raise ValueError('Checkpoint contains nonfinite model/optimizer state')
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
      raise ValueError('Checkpoint contains a nonfinite scalar')
  visit(state['state'])
  specialist = state.get('roster_learner')
  if state.get('rl_config', {}).get('opponent', {}).get('co_training_mix') and specialist is None:
    raise ValueError('Co-training checkpoint is missing the specialist recovery')
  if specialist is not None:
    if (not required <= specialist['state'].keys() or not isinstance(specialist['step'], int)
        or specialist['step'] < 0):
      raise ValueError('Incomplete specialist recovery state')
    visit(specialist['state'])
  if arrays == 0:
    raise ValueError('Checkpoint contains no model arrays')
  result = dict(path=str(path), step=state['step'], arrays=arrays, all_finite=True)
  if specialist is not None:
    result['specialist_step'] = specialist['step']
    result['specialist_seed_sha'] = specialist['seed_sha']
    if 'lanes' in specialist:
      result['specialist_lanes'] = specialist['lanes']
    result['specialist_policy_optimizer_step'] = int(specialist['state']['policy_optimizer']['step'])
    result['specialist_value_optimizer_step'] = int(specialist['state']['value_optimizer']['step'])
  optimizers = ('policy_optimizer', 'value_optimizer') if include_run_config else ('policy_optimizer',)
  for name in optimizers:
    optimizer = state['state'][name]
    if isinstance(optimizer, dict) and 'step' in optimizer:
      counter = np.asarray(optimizer['step'])
      if counter.ndim == 0 and np.issubdtype(counter.dtype, np.integer):
        result[name + '_step'] = int(counter)
  if include_run_config:
    result['rl_config'] = state['rl_config']
  return result


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('path')
  args = parser.parse_args()
  print(json.dumps(validate(args.path)))
