#!/usr/bin/env python
"""Test policy imitation learning training loop - JAX version."""

import copy
import os
import pickle

from absl import app
import jax
import numpy as np
import wandb
import fancyflags as ff

from slippi_ai import paths, flag_utils
from slippi_ai import data as data_lib
from slippi_ai.jax import train_policy, networks

network_config = networks.default_config()
network_config['name'] = 'tx_like'
network_config['tx_like'].update(
    hidden_size=1,
    num_layers=1,
    ffw_multiplier=4,
    recurrent_layer='lstm',
    activation='gelu',
)

DEFAULT_CONFIG = train_policy.Config(
    dataset=data_lib.DatasetConfig(
        dataset_path=str(paths.TOY_DATASET),
    ),
    data=data_lib.DataConfig(
        balance_characters=True,
        batch_size=2,
        unroll_length=5,
    ),
    learner=train_policy.learner_lib.LearnerConfig(),
    runtime=train_policy.RuntimeConfig(
        log_interval=4,
        max_runtime=10,
        num_evals_per_epoch=2,
        num_eval_epochs=0.1,
    ),
    network=network_config,
)

DEFAULT_CONFIG.controller_head['name'] = 'autoregressive'
DEFAULT_CONFIG.controller_head['autoregressive']['component']['lstm']['hidden_size'] = 1


def test_audited_resume_matches_uninterrupted_prefetched_training(tmp_path):
  def run(tag, updates):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.tag = tag
    cfg.expt_root = str(tmp_path)
    cfg.data.num_workers = 1
    cfg.data.burnin = 0
    cfg.dataset.sampling_seed = 75431
    cfg.learner.use_shard_map = False
    cfg.runtime = train_policy.RuntimeConfig(
        max_step=updates, max_runtime=300, multi_device=False, prefetch=1,
        checkpoint_every_steps=2,
        audit_replay_order=True, eval_at_start=True, max_eval_steps=2, num_evals_per_epoch=0)
    if tag == 'resumed':
      cfg.runtime.replay_order_reference = str(tmp_path / 'straight' / 'replay_order.jsonl')
    with wandb.init(mode='disabled'):
      train_policy.train(cfg)
    with (tmp_path / tag / 'final.pkl').open('rb') as stream:
      return pickle.load(stream)

  straight = run('straight', 4)
  partial = run('partial', 2)
  assert partial['step'] == int(partial['state']['policy_optimizer']['step']) == 2
  with (tmp_path / 'straight' / 'step_000002.pkl').open('rb') as stream:
    middle = pickle.load(stream)
  jax.tree.map(np.testing.assert_array_equal, partial['state'], middle['state'])
  resumed_dir = tmp_path / 'resumed'
  resumed_dir.mkdir()
  os.link(tmp_path / 'partial' / 'final.pkl', resumed_dir / 'latest.pkl')
  (resumed_dir / 'replay_order.jsonl').write_text('stale data after the checkpoint\n')
  resumed = run('resumed', 4)
  assert resumed['step'] == int(resumed['state']['policy_optimizer']['step']) == 4
  assert straight['replay_cursor']['train_digest'] == resumed['replay_cursor']['train_digest']
  assert straight['replay_cursor']['test_digest'] == resumed['replay_cursor']['test_digest']
  jax.tree.map(np.testing.assert_array_equal, straight['state'], resumed['state'])
  for key in ('train_hidden', 'test_hidden'):
    jax.tree.map(np.testing.assert_array_equal, straight['replay_cursor'][key], resumed['replay_cursor'][key])
  assert (tmp_path / 'straight' / 'replay_order.jsonl').read_bytes() == (resumed_dir / 'replay_order.jsonl').read_bytes()


if __name__ == '__main__':
  # https://github.com/python/cpython/issues/87115
  __spec__ = None

  CONFIG = ff.DEFINE_dict(
      'config', **flag_utils.get_flags_from_default(DEFAULT_CONFIG))

  def main(_):
    wandb.init(mode='offline')  # avoid network calls during tests

    config = flag_utils.dataclass_from_dict(
        train_policy.Config, CONFIG.value)

    train_policy.train(config)

  app.run(main)
