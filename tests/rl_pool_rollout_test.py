"""The pool must return one device-resident learner trajectory in port order."""

import collections
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import melee
import numpy as np
import pytest

from slippi_ai import dolphin, eval_lib, reward, sim_env
from slippi_ai.controller_heads import SampleOutputs
from slippi_ai.jax.rl.opponents import Archive, PoolConfig, PoolLayout
from slippi_ai.jax.rl.learner import FrameSkipConverter
from slippi_ai.policies import Platform
from slippi_ai.sim_env import jax_rollout
from slippi_ai.sim_env.observations import build_trajectory_buffer


def test_delayed_rollout_suffix_matches_next_actions_consumed():
  agent = object.__new__(eval_lib.DelayedAgent)
  agent._output_queue = collections.deque(range(21))
  assert agent.peek_n(0) == []
  assert agent.peek_n(15) == list(range(15))
  assert agent.peek_n(21) == [agent.pop() for _ in range(21)]


class Agent:
  def __init__(self, state, batch_size, **kwargs):
    self.delay, self.batch_steps = 5, 1
    self.policy = SimpleNamespace(platform=Platform.JAX, frame_skip=1, encode_game=lambda x: x)
    self.name_code = np.zeros(batch_size, np.int32)
    self.rating = 0.
    self.hidden_state = jnp.arange(batch_size)[:, None]
    value = state['state']['policy']['value']
    controller = sim_env.neutral_controllers(batch_size)
    controller.main_stick.x[:] = value
    self.dummy_sample_outputs = SampleOutputs(
        jax.tree.map(jnp.asarray, controller), jnp.full((batch_size, 3), value))
    self.queue = collections.deque([self.dummy_sample_outputs] * self.delay)

  def push(self, game, needs_reset):
    self.queue.append(self.dummy_sample_outputs)

  def pop(self):
    return self.queue.popleft()

  def peek_n(self, n):
    return list(self.queue)[:n]

  def decode_controller(self, controller):
    return controller


class Environment:
  def __init__(self, num_envs):
    self.batch = build_trajectory_buffer(
        sim_env.GameBatch, batch_size=2 * num_envs, rollout_length=1).slots[0]
    jax.tree.map(lambda x: x.fill(0), self.batch)
    self.batch.game.p0.x[:] = np.arange(2 * num_envs)
    self.controllers = None

  def pop(self):
    return self.batch

  peek = pop

  def push(self, controllers):
    self.controllers = controllers

  def pop_completed_games(self):
    return []

  def stop(self):
    pass


def test_pool_trajectory_keeps_device_actions_and_excludes_frozen_players(tmp_path, monkeypatch):
  def state(value):
    return dict(config={}, name_map={'Hax': 0}, state={'policy': {'value': value}})
  archive = Archive(tmp_path, PoolConfig())
  for value, kind in [(1, 'history'), (2, 'history'), (3, 'anchor')]:
    archive.add_state(state(value), kind, str(value))
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', lambda **kwargs: Agent(**kwargs))
  monkeypatch.setattr(jax_rollout.JaxSimRolloutWorker, '_build_env',
                      lambda self: setattr(self, '_env', Environment(self._num_envs)))
  layout = PoolLayout(learner_envs=8, self_envs=6)
  worker = jax_rollout.JaxSimRolloutWorker(
      agent_kwargs={(1, 2): dict(state=state(9), name=['Hax'] * 16, jax={})},
      dolphin_kwargs=dict(stage=None, infinite_time=False, players={}),
      num_envs=layout.num_envs, rollout_length=8,
      pool_archive=archive, pool_layout=layout)
  trajectories, _ = worker.rollout(8)
  assert list(trajectories) == [1]
  trajectory = trajectories[1]
  assert trajectory.rewards.shape == (8, 16)
  np.testing.assert_array_equal(trajectory.states.p0.x[0], layout.player_indices())
  np.testing.assert_array_equal(trajectory.initial_state[:, 0], np.arange(16))
  for leaf in jax.tree.leaves((trajectory.actions, trajectory.delayed_actions, trajectory.initial_state)):
    assert isinstance(leaf, jax.Array)
  np.testing.assert_array_equal(trajectory.actions.logits, np.full((9, 16, 3), 9))
  assert len(trajectory.delayed_actions) == 5
  # The two frozen perspectives receive bank actions, never learner actions.
  for port, learner_indices in zip((1, 2), layout.env_indices()):
    expected = np.ones(layout.num_envs)
    expected[learner_indices] = 9
    np.testing.assert_array_equal(worker._env.controllers[port].main_stick.x, expected)


@pytest.mark.parametrize('learner_port', [1, 2])
@pytest.mark.parametrize('specialist', [None, 1])
def test_fixed_roster_routes_controllers_and_keeps_only_learner_data(monkeypatch, learner_port, specialist):
  def kwargs(value):
    return dict(state={'state': {'policy': {'value': value}}})
  logits_requests = []
  def build_agent(**kw):
    logits_requests.append(kw.get('jax', {}).get('return_logits', True))
    return Agent(**kw)
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', build_agent)
  monkeypatch.setattr(jax_rollout.JaxSimRolloutWorker, '_build_env',
                      lambda self: setattr(self, '_env', Environment(self._num_envs)))
  worker = jax_rollout.JaxSimRolloutWorker(
      agent_kwargs={learner_port: kwargs(.5)}, num_envs=5, rollout_length=8,
      dolphin_kwargs=dict(stage=None, infinite_time=False, players={}),
      keep_frozen_logits=False,
      trainable_roster_group=specialist,
      frozen_groups=[(2, kwargs(.25)), (3, kwargs(.75))])
  assert logits_requests == [True, False, specialist is not None]
  trajectories, _ = worker.rollout(8)
  other_port = 3 - learner_port
  assert set(trajectories) == ({learner_port, other_port} if specialist is not None else {learner_port})
  if specialist is not None:
    other = trajectories[other_port]
    assert other.rewards.shape == (8, 3)
    np.testing.assert_array_equal(other.states.p0.x[0], np.arange(2, 5) + 5 * (other_port - 1))
    np.testing.assert_array_equal(other.actions.logits, np.full((9, 3, 3), .75))
    assert worker._port_to_agent[other_port] is worker._agents[2].agent
  trajectory = trajectories[learner_port]
  assert trajectory.rewards.shape == (8, 5)
  np.testing.assert_array_equal(trajectory.states.p0.x[0], np.arange(5) + 5 * (learner_port - 1))
  np.testing.assert_array_equal(worker._env.controllers[learner_port].main_stick.x, [.5] * 5)
  np.testing.assert_array_equal(worker._env.controllers[3-learner_port].main_stick.x, [.25, .25, .75, .75, .75])


def test_native_frozen_roster_charges_stock_losses_to_second_port_learner(monkeypatch):
  def kwargs(value):
    return dict(state={'state': {'policy': {'value': value}}})
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', lambda **kw: Agent(**kw))
  worker = jax_rollout.JaxSimRolloutWorker(
      agent_kwargs={2: kwargs(1.)}, num_envs=2, rollout_length=80,
      dolphin_kwargs=dict(stage=melee.Stage.FINAL_DESTINATION, infinite_time=False,
                         players={p: dolphin.AI(melee.Character.FOX) for p in (1, 2)}),
      frozen_groups=[(1, kwargs(.5)), (1, kwargs(.5))], trainable_roster_group=0)
  specialist_converter = FrameSkipConverter(1, (1,), worker._agents[1].agent.dummy_sample_outputs,
      reward.RewardConfig(damage_ratio=0, nana_ratio=0), skip_delay=5)
  specialist_total = 0.
  converter = FrameSkipConverter(1, (2,), worker._agents[0].agent.dummy_sample_outputs,
      reward.RewardConfig(damage_ratio=0, nana_ratio=0), skip_delay=5)
  totals = np.zeros(2)
  finished = {}
  with worker.run():
    for _ in range(100):
      trajectories, metrics = worker.rollout(80)
      totals += np.asarray(converter.convert(trajectories[2]).rewards).sum(axis=0)
      specialist_total += float(np.sum(specialist_converter.convert(trajectories[1]).rewards))
      for game in metrics['completed_games']:
        if game['episode_id'] == 0:
          finished[game['env_id']] = game['stocks']
      if len(finished) == 2:
        break
  assert finished == {0: (4, 0), 1: (4, 0)}
  np.testing.assert_array_equal(totals, [-4., -4.])
  assert specialist_total == 4.


def test_roster_stage_coverage_for_a_multicharacter_opponent():
  from slippi_ai.jax.rl.run_lib import assign_roster_stages
  characters = list(range(26)) * 4 + list(range(24))
  stages = tuple(range(6))
  first = assign_roster_stages(characters, stages, 840)
  second = assign_roster_stages(characters, stages, 841)
  third = assign_roster_stages(characters, stages, 842)
  assert first == assign_roster_stages(characters, stages, 840)
  assert len(set(zip(characters, first))) == 128
  assert len(set(zip(characters * 3, first + second + third))) == 26 * 6
  single = assign_roster_stages(['Fox'] * 64, stages, 840)
  assert max(single.count(s) for s in stages) - min(single.count(s) for s in stages) == 1


def test_native_pool_assigns_death_penalties_to_learner_on_both_ports(tmp_path, monkeypatch):
  def state(value):
    return dict(config={}, name_map={'Hax': 0}, state={'policy': {'value': value}})
  archive = Archive(tmp_path, PoolConfig())
  for kind in ('history', 'anchor'):
    archive.add_state(state(.5), kind, kind)
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', lambda **kwargs: Agent(**kwargs))
  layout = PoolLayout(learner_envs=2, self_envs=1)
  worker = jax_rollout.JaxSimRolloutWorker(
      agent_kwargs={(1, 2): dict(state=state(1.), name=['Hax'] * 4, jax={})},
      dolphin_kwargs=dict(stage=melee.Stage.FINAL_DESTINATION, infinite_time=False,
                         players={1: dolphin.AI(melee.Character.FOX), 2: dolphin.AI(melee.Character.FOX)}),
      num_envs=layout.num_envs, rollout_length=80, pool_archive=archive, pool_layout=layout)
  converter = FrameSkipConverter(1, (4,), worker._agents[0].agent.dummy_sample_outputs,
      reward.RewardConfig(damage_ratio=0, nana_ratio=0), skip_delay=5)
  totals = np.zeros(4)
  first = {}
  with worker.run():
    for _ in range(100):
      trajectories, metrics = worker.rollout(80)
      converted = converter.convert(trajectories[1])
      totals += np.asarray(converted.rewards).sum(axis=0)
      for game in metrics['completed_games']:
        if game['episode_id'] == 0:
          first[game['env_id']] = game
      if 1 in first and 2 in first:
        break
  # Current controllers always run right; frozen controllers stay neutral.
  # Lane 1 has the learner on port 1, lane 2 on port 2. Its final stock's
  # penalty must survive terminal publication and must have the same sign.
  assert first[1]['stocks'] == (0, 4)
  assert first[2]['stocks'] == (4, 0)
  np.testing.assert_array_equal(totals[[1, 3]], [-4., -4.])
