"""How much does a trained policy rely on recurrent state older than one unroll?

Streams consecutive test batches (the trainer's own test pipeline, so each
batch slot continues the same game) and scores every batch twice with frozen
weights: once with the carried recurrent state, once from a zero state. The
difference in policy loss is the value of context older than unroll_length.

  python scripts/context_ablation.py --ckpt untracked/il/bakeoff2_lstm/latest.pkl --steps 60
"""
import dataclasses
import pickle

from absl import app, flags, logging
import jax
import numpy as np
from flax import nnx

from slippi_ai import data as data_lib, flag_utils
from slippi_ai.jax import jax_utils, learner as learner_lib, saving, train_lib

flags.DEFINE_string('ckpt', None, 'latest.pkl from the imitation trainer', required=True)
flags.DEFINE_integer('steps', 60, 'number of consecutive test batches')
flags.DEFINE_integer('batch_size', None, 'override test batch size (default: checkpoint config)')
flags.DEFINE_integer('num_workers', 4, 'test data workers')
flags.DEFINE_enum('mode', 'zero', ['zero', 'shuffle'],
                  'zero: score from a zero state (out of distribution at game start); '
                  'shuffle: score from another slot\'s carried state (in-distribution '
                  'state with the wrong content), isolating the information in the state')
flags.DEFINE_string('data_dir', None, 'override dataset.data_dir')
flags.DEFINE_string('meta_path', None, 'override dataset.meta_path')
FLAGS = flags.FLAGS


def main(_):
  with open(FLAGS.ckpt, 'rb') as f:
    combined = pickle.load(f)
  config = flag_utils.dataclass_from_dict(train_lib.Config, combined['config'])
  if FLAGS.data_dir:
    config.dataset.data_dir = FLAGS.data_dir
  if FLAGS.meta_path:
    config.dataset.meta_path = FLAGS.meta_path
  if FLAGS.batch_size:
    config.data.batch_size = FLAGS.batch_size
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
  value_function = train_lib.value_function_from_config(config, rngs)
  learner = learner_lib.Learner(
      policy=policy, value_function=value_function, mesh=None, config=config.learner)
  # Checkpoints hold numpy arrays; the cores read the module dtype from live params.
  jax_utils.set_module_state(learner, jax.tree.map(jax.numpy.asarray, combined['state']))
  logging.info('restored %s at step %d', FLAGS.ckpt, combined['counters']['step'])

  _, test_data, _ = data_lib.build_sources(
      dataset_config=config.dataset,
      train_data_config=dataclasses.replace(config.data, num_workers=1),
      test_data_config=config.data,
      name_map=combined['name_map'],
      max_names=config.max_names,
      extra_frames=policy.delay + policy.frame_skip,
      observation_config=config.observation,
      reward_kwargs=dataclasses.asdict(config.reward))
  try:
    manager = train_lib.TrainManager(
        learner, test_data, frame_skip=config.policy.frame_skip,
        step_kwargs=dict(train=False, compile=True), rngs=rngs)
    zero_state = learner.initial_state(config.data.batch_size, rngs)
    carried, fresh = [], []
    # Per-time-position loss, to see how quickly the gap closes within the unroll.
    carried_t, fresh_t = [], []
    for i in range(FLAGS.steps):
      _, _, frames = next(manager.batch_iterator)
      prev_state = manager.hidden_state
      stats_c, manager.hidden_state = learner.step(frames, manager.hidden_state, **manager.step_kwargs)
      if FLAGS.mode == 'zero':
        alt_state = zero_state
      else:
        alt_state = jax.tree.map(lambda x: jax.numpy.roll(x, 1, axis=0), prev_state)
      stats_f, _ = learner.step(frames, alt_state, **manager.step_kwargs)
      lc = np.asarray(stats_c['policy']['loss'])  # [B, T]
      lf = np.asarray(stats_f['policy']['loss'])
      if i >= 3:  # let the carried state warm up past the zero init
        carried.append(lc.mean()); fresh.append(lf.mean())
        carried_t.append(lc.mean(0)); fresh_t.append(lf.mean(0))
      print(f'batch {i:3d}: carried {lc.mean():.4f}  fresh {lf.mean():.4f}  '
            f'gap {lf.mean() - lc.mean():+.4f}', flush=True)
    c, f = np.mean(carried), np.mean(fresh)
    print(f'\n{FLAGS.ckpt} [{FLAGS.mode}]: carried {c:.4f}  fresh {f:.4f}  gap {f - c:+.4f} '
          f'({100 * (f - c) / c:+.2f}%) over {len(carried)} batches')
    ct, ft = np.mean(carried_t, 0), np.mean(fresh_t, 0)
    T = len(ct)
    marks = [0, 1, 2, 4, 8, 16, 32, T // 2, T - 1]
    print('gap by position in unroll: ' + ' | '.join(
        f't={t}: {ft[t] - ct[t]:+.4f}' for t in marks if t < T))
  finally:
    test_data.shutdown()


if __name__ == '__main__':
  app.run(main)
