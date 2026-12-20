import collections
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from slippi_ai.jax.rl.opponents import Archive, PoolConfig, PoolLayout


def test_pool_config_can_be_exposed_as_launcher_flags():
  from slippi_ai import flag_utils
  flags = flag_utils.get_flags_from_default(PoolConfig())
  assert {'enabled', 'history', 'anchors', 'anchor_weights', 'directory'} <= flags.keys()


@pytest.mark.parametrize('weights', [[1], [3, 0], [-1, 1], [float('nan'), 1], [float('inf'), 1]])
def test_invalid_anchor_priors_are_rejected(weights):
  with pytest.raises(ValueError, match='anchor_weights'):
    PoolConfig(anchors=['teacher', 'older'], anchor_weights=weights).validate()


def state(weight=1):
  return dict(config={}, name_map={'Hax': 0},
              state=dict(policy=dict(weight=np.array([weight])),
                         policy_optimizer={'huge': 'omit'}, value_function={'huge': 'omit'}))


@pytest.mark.parametrize('learner_envs,self_envs,sim_envs', [
    (1024, 832, 1216), (2048, 1664, 2432),
    (3072, 2560, 3584), (4096, 3392, 4800)])
def test_layout_preserves_learner_batch_balances_ports_and_excludes_frozen_samples(
    learner_envs, self_envs, sim_envs):
  layout = PoolLayout.build(learner_envs, quantum=64)
  assert layout.self_envs == self_envs
  assert layout.num_envs == sim_envs
  current, frozen = layout.player_indices(), layout.player_indices(True)
  assert len(current) == 2 * learner_envs
  assert len(frozen) == 2 * (learner_envs - self_envs)
  assert len(np.intersect1d(current, frozen)) == 0
  np.testing.assert_array_equal(np.sort(np.r_[current, frozen]), np.arange(2 * sim_envs))
  p1, p2 = layout.env_indices()
  assert len(p1) == len(p2) == learner_envs
  assert len(set(p1) & set(p2)) == layout.self_envs
  assert len(set(p1) | set(p2)) == layout.num_envs


def test_archive_stores_only_immutable_policy_state_and_survives_reload(tmp_path):
  archive = Archive(tmp_path, PoolConfig())
  entry = archive.add_state(state(), 'history', 'step42', 42)
  same = archive.add_state(state(), 'history', 'step42', 42)
  branch = archive.add_state(state(999), 'history', 'step42', 42)
  assert same == entry
  assert branch['id'] != entry['id']
  with open(entry['path'], 'rb') as stream:
    saved = pickle.load(stream)
  assert list(saved['state']) == ['policy']
  assert saved['state']['policy']['weight'][0] == 1
  assert Archive(tmp_path, PoolConfig()).entries == [entry, branch]


def test_pruning_keeps_anchors_active_policies_and_recent_and_old_history(tmp_path):
  archive = Archive(tmp_path, PoolConfig(max_history=6))
  anchor = archive.add_state(state(), 'anchor', 'teacher')
  for step in range(12):
    archive.add_state(state(step), 'history', str(step), step)
  active = next(e['id'] for e in archive.entries if e['kind'] == 'history' and e['step'] == 4)
  archive.prune([active])
  ids = {e['id'] for e in archive.entries}
  assert anchor['id'] in ids
  assert {0, 4, 9, 10, 11} <= {e['step'] for e in archive.entries if e['kind'] == 'history'}
  assert len(ids) == 7
  assert len(list(tmp_path.glob('*.pkl'))) == 7
  assert len(json.loads((tmp_path / 'manifest.json').read_text())['entries']) == 7


def test_optional_pfsp_prioritizes_challenges_with_uniform_coverage(tmp_path):
  archive = Archive(tmp_path, PoolConfig(pfsp_power=2, uniform_fraction=.25))
  entries = [archive.add_state(state(), 'history', str(i), i) for i in range(2)]
  for _ in range(100):
    archive.record_result(entries[0]['id'], 1., 2.)
    archive.record_result(entries[1]['id'], 0., -2.)
  p = archive.probabilities(entries)
  assert p[1] > p[0] >= .125
  archive.config.pfsp_power = 0
  np.testing.assert_array_equal(archive.probabilities(entries), [.5, .5])


class FakeBank:
  def __init__(self, value, batch_size, **kwargs):
    from slippi_ai.controller_heads import SampleOutputs
    self.value = value
    self.delay, self.batch_steps = 3, 1
    self.policy = SimpleNamespace(frame_skip=1)
    self.dummy_sample_outputs = SampleOutputs(np.zeros(batch_size, np.int32), ())
    self.queue = collections.deque([self.dummy_sample_outputs] * self.delay)
    self.batch_size = batch_size

  def push(self, game, needs_reset):
    from slippi_ai.controller_heads import SampleOutputs
    self.queue.append(SampleOutputs(np.full(self.batch_size, self.value), ()))

  def pop(self):
    return self.queue.popleft()

  def set_policy_state(self, state):
    self.value = state['weight'][0]


def build_pool(tmp_path, monkeypatch):
  from slippi_ai import eval_lib
  from slippi_ai.sim_env.opponent_pool import FrozenPoolAgent
  archive = Archive(tmp_path, PoolConfig())
  for value, kind in [(1, 'history'), (2, 'history'), (3, 'anchor')]:
    archive.add_state(state(value), kind, str(value), value)
  def build(state, batch_size, **kwargs):
    return FakeBank(state['state']['policy']['weight'][0], batch_size)
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', build)
  pool = FrozenPoolAgent(archive, {'jax': {}}, 32, np.arange(32), np.ones(32, int))
  return pool


def test_weighted_anchor_coverage_preserves_categories_and_checkpoint_identity(tmp_path, monkeypatch):
  from slippi_ai import eval_lib
  from slippi_ai.sim_env.opponent_pool import FrozenPoolAgent
  teacher, older = tmp_path / 'teacher.pkl', tmp_path / 'older.pkl'
  teacher.write_bytes(pickle.dumps(state(3)))
  older.write_bytes(pickle.dumps(state(4)))
  config = PoolConfig(anchors=[str(teacher), str(older)], anchor_weights=[3, 1],
                      anchor_weight=.3, history_weight=.2)
  archive = Archive(tmp_path / 'archive', config)
  for i in range(2):
    archive.add_state(state(i), 'history', str(i), i)
  for path in config.anchors:
    archive.import_path(path, 'anchor')
  monkeypatch.setattr(eval_lib, 'build_delayed_agent', lambda state, batch_size, **kwargs:
      FakeBank(state['state']['policy']['weight'][0], batch_size))
  n = 20_000
  pool = FrozenPoolAgent(archive, {'jax': {}}, n, np.arange(n), np.ones(n, int))
  pool.push(np.zeros(n), np.ones(n, bool))
  coverage = np.bincount(pool._selected, minlength=4) / n
  np.testing.assert_allclose(coverage, [.2, .2, .45, .15], atol=.015)
  # Reordering input paths must not silently put the teacher's weight on the
  # older policy when the active bank order is restored from disk.
  config.anchors.reverse()
  config.anchor_weights.reverse()
  restored = FrozenPoolAgent(archive, {'jax': {}}, n, np.arange(n), np.ones(n, int))
  restored._retiring = 0
  restored.push(np.zeros(n), np.ones(n, bool))
  coverage = np.bincount(restored._selected, minlength=4) / n
  np.testing.assert_allclose(coverage, [0, .4, .45, .15], atol=.015)

  # Replacing one anchor after a phase keeps old results on disk without
  # accidentally allocating a third fixed opponent on the GPU.
  replacement = tmp_path / 'reference.pkl'
  replacement.write_bytes(pickle.dumps(state(5)))
  retired = archive.import_path(older, 'anchor')['id']
  config.anchors[0] = str(replacement)
  changed = FrozenPoolAgent(archive, {'jax': {}}, n, np.arange(n), np.ones(n, int))
  ids = {entry['id'] for entry in changed.entries if entry['kind'] == 'anchor'}
  assert ids == {archive.import_path(path, 'anchor')['id'] for path in config.anchors}
  assert len(changed.banks) == 4 and retired not in ids
  assert any(e['id'] == retired for e in archive.entries)


def test_opponents_are_locked_per_episode_and_selection_has_action_delay(tmp_path, monkeypatch):
  pool = build_pool(tmp_path, monkeypatch)
  selected = None
  for frame in range(12):
    reset = np.full(32, frame in (0, 7))
    pool.push(np.zeros(32), reset)
    if frame in (0, 7):
      selected = pool._selected.copy()
    np.testing.assert_array_equal(pool._selected, selected)
    expected_ids = pool._selection_queue[0].copy()
    output = pool.pop()
    expected = np.zeros(32) if frame < 3 else expected_ids + 1
    np.testing.assert_array_equal(output.controller_state, expected)


def test_host_selection_matches_device_selection_for_controller_leaves():
  import jax
  import jax.numpy as jnp
  from slippi_ai.sim_env.opponent_pool import _select_controller, _select_host_controller
  indices = np.array([0, 2, 1, 0], np.int32)
  controllers = tuple(dict(
      scalar=jnp.arange(4, dtype=jnp.float32) + i,
      vector=jnp.full((4, 3), i, dtype=jnp.int32),
      buttons=jnp.full((4, 2), i == 1)) for i in range(3))
  device = jax.device_get(_select_controller(jnp.asarray(indices), controllers))
  host = _select_host_controller(indices, controllers)
  for expected, actual in zip(jax.tree.leaves(device), jax.tree.leaves(host)):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
  # Selecting must not modify any producer's cached controller buffers.
  np.testing.assert_array_equal(controllers[0]['scalar'], np.arange(4))


def test_bank_refresh_waits_for_episode_and_delayed_action_references(tmp_path, monkeypatch):
  pool = build_pool(tmp_path, monkeypatch)
  entry = pool.archive.add_state(state(4), 'history', '4', 4)
  pool._retiring, pool._pending_entry = 0, entry
  assert not pool.try_refresh()  # Current episodes still use this bank.
  pool._selected[:] = 1
  assert not pool.try_refresh()  # Delayed actions still refer to this bank.
  pool._selection_queue = collections.deque([np.ones(32, np.int32)] * pool.delay)
  assert pool.try_refresh()
  assert pool.banks[0].value == 4
  assert pool.entries[0]['id'] == entry['id']


def test_restart_preserves_active_members_and_applies_pending_replacement(tmp_path, monkeypatch):
  from slippi_ai.sim_env.opponent_pool import FrozenPoolAgent
  pool = build_pool(tmp_path, monkeypatch)
  replacement = pool.archive.add_state(state(4), 'history', '4', 4)
  pool._retiring, pool._pending_entry = 0, replacement
  pool._publish_active()
  resumed = FrozenPoolAgent(pool.archive, {'jax': {}}, 32, np.arange(32), np.ones(32, int))
  assert resumed.entries[0]['id'] == replacement['id']
  assert resumed.banks[0].value == 4
  assert resumed.entries[1:] == pool.entries[1:]
  assert resumed._retiring is None


def test_completed_games_use_the_episode_assignment_not_new_selection(tmp_path, monkeypatch):
  pool = build_pool(tmp_path, monkeypatch)
  pool.push(np.zeros(32), np.ones(32, bool))
  identity, _ = pool._assignments[(0, 0)]
  pool.push(np.zeros(32), np.ones(32, bool))
  game = dict(env_id=0, episode_id=0, stocks=(4, 0), frames=3600,
              winner_port=1, max_frame_reached=False)
  pool.record_games([game])
  assert game['opponent_id'] == identity
  assert pool.archive.data['results'][identity]['games'] == 1
  assert (0, 0) not in pool._assignments


def test_incompatible_history_is_rejected_before_simulation(tmp_path, monkeypatch):
  from slippi_ai.sim_env.opponent_pool import FrozenPoolAgent
  pool = build_pool(tmp_path, monkeypatch)
  with pytest.raises(ValueError, match='current model configuration'):
    FrozenPoolAgent(pool.archive, {'jax': {}, 'state': {'config': {'network': {'name': 'other'}}}},
                    32, np.arange(32), np.ones(32, int))
