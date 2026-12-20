"""Score a checkpoint on one fixed slice of the test split.

The trainer's EVAL line scores 25 batches from wherever its test stream happens
to be, at the arm's own batch/unroll shape, so two arms (and two evals of one
arm) are scored on different games. This script replays the identical test
stream (same batch size, unroll, workers) for any checkpoint and saves the loss
per (batch, row), so two checkpoints can be compared frame-for-frame as a
paired difference.

  python scripts/fixed_eval.py --ckpt untracked/il/<tag>/latest.pkl \
      --out untracked/fixed_eval/<tag>.npz

Recurrent state is carried across batches, so the unroll length used here does
not have to match the one the checkpoint was trained with.
"""
import dataclasses
import os
import pickle
import time

from absl import app, flags, logging
import jax
import numpy as np
from flax import nnx

from slippi_ai import data as data_lib, flag_utils
from slippi_ai.jax import jax_utils, learner as learner_lib, policy_learner, saving, train_lib

flags.DEFINE_string('ckpt', None, 'latest.pkl from the imitation trainer', required=True)
flags.DEFINE_string('out', None, 'output .npz', required=True)
flags.DEFINE_integer('batch_size', 128, 'parallel game streams (rows)')
flags.DEFINE_integer('unroll_length', 336, 'frames per batch; multiple of 84')
flags.DEFINE_integer('steps', 124, 'consecutive test batches, including --skip')
flags.DEFINE_integer('skip', 4, 'leading batches dropped while the zero state warms up')
flags.DEFINE_integer('num_workers', 8, 'test data workers; changes the row->game assignment')
flags.DEFINE_integer(
    'seed', 0,
    'data-source seed. Without one each row enters its first game at an '
    'unseeded random frame, so two runs score different frames.')
FLAGS = flags.FLAGS


def main(_):
  with open(FLAGS.ckpt, 'rb') as f:
    combined = pickle.load(f)
  config = flag_utils.dataclass_from_dict(train_lib.Config, combined['config'])
  config.data.batch_size = FLAGS.batch_size
  config.data.unroll_length = FLAGS.unroll_length
  config.data.num_workers = FLAGS.num_workers
  config.learner.use_shard_map = False
  config.data.random_offset = config.policy.frame_skip

  rngs = nnx.Rngs(config.seed)
  policy = saving.policy_from_configs(
      network_config=config.network,
      controller_head_config=config.controller_head,
      embed_config=config.embed,
      policy_config=config.policy,
      max_name=config.max_names,
      rngs=rngs)
  if 'value_function' in combined['state']:
    value_function = train_lib.value_function_from_config(config, rngs)
    learner = learner_lib.Learner(
        policy=policy, value_function=value_function, mesh=None, config=config.learner)
  else:  # trained by train_policy (no --with_vf)
    learner = policy_learner.PolicyLearner(policy=policy, mesh=None, config=config.learner)
  # Checkpoints hold numpy arrays; the cores read the module dtype from live params.
  jax_utils.set_module_state(learner, jax.tree.map(jax.numpy.asarray, combined['state']))
  step = combined['counters']['step']
  logging.info('restored %s at step %d', FLAGS.ckpt, step)

  train_data, test_data, _ = data_lib.build_sources(
      dataset_config=config.dataset,
      train_data_config=dataclasses.replace(config.data, num_workers=1),
      test_data_config=config.data,
      name_map=combined['name_map'],
      max_names=config.max_names,
      extra_frames=policy.delay + policy.frame_skip,
      observation_config=config.observation,
      reward_kwargs=dataclasses.asdict(config.reward),
      seed=FLAGS.seed)
  train_data.shutdown()
  try:
    manager = train_lib.TrainManager(
        learner, test_data, frame_skip=config.policy.frame_skip,
        step_kwargs=dict(train=False, compile=True), rngs=rngs)
    rows, positions = [], []
    start = time.perf_counter()
    for i in range(FLAGS.steps):
      stats, _ = manager.step()
      loss = np.asarray(stats['policy']['loss'], dtype=np.float32)  # [B, T]
      if i >= FLAGS.skip:
        rows.append(loss.mean(1))
        positions.append(loss.mean(0))
      if i % 20 == 0:
        print(f'batch {i:4d}: loss {loss.mean():.4f}  ({time.perf_counter() - start:.0f}s)', flush=True)
    rows = np.stack(rows)  # [steps, B]
    os.makedirs(os.path.dirname(os.path.abspath(FLAGS.out)), exist_ok=True)
    np.savez(
        FLAGS.out, rows=rows, positions=np.mean(positions, 0), step=step,
        batch_size=FLAGS.batch_size, unroll_length=FLAGS.unroll_length,
        num_workers=FLAGS.num_workers, skip=FLAGS.skip, seed=FLAGS.seed)
    print(f'FIXED_EVAL {FLAGS.ckpt} step={step} loss={rows.mean():.4f} '
          f'frames={rows.size * FLAGS.unroll_length}', flush=True)
  finally:
    test_data.shutdown()


if __name__ == '__main__':
  app.run(main)
