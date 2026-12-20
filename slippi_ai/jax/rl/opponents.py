"""Disk-backed, policy-only opponent archive and episode-level sampling.

The archive is independent of the evaluation panel. A small active set is
loaded on the GPU; the remaining policies stay on disk. Pruning preserves
recent policies plus checkpoints spaced over the run's history.
"""

import dataclasses
import json
import os
import pickle
import tempfile
import typing as tp
from pathlib import Path

import numpy as np

from slippi_ai.jax.rl.evaluation import file_digest


@dataclasses.dataclass
class PoolConfig:
  enabled: bool = False
  directory: tp.Optional[str] = None
  history: list[str] = dataclasses.field(default_factory=list)
  anchors: list[str] = dataclasses.field(default_factory=list)
  # Relative episode-sampling priors, in the same order as explicit anchors.
  # Empty keeps equal coverage (or the configured PFSP distribution).
  anchor_weights: list[float] = dataclasses.field(default_factory=list)
  self_play: float = .7
  history_weight: float = .2
  anchor_weight: float = .1
  active_history: int = 2
  max_history: int = 16
  snapshot_frames: int = 50_000_000
  # An external strength supervisor publishes accepted checkpoints instead.
  validated_snapshots_only: bool = False
  refresh_frames: int = 5_000_000
  seed: int = 0
  # Zero means uniform. Positive values use (1 - win_rate)**power with a
  # uniform floor, once completed-game estimates are available.
  pfsp_power: float = 0.
  uniform_fraction: float = .25
  # These delayed controllers have already been prefetched to the host.
  # Selecting them there avoids queueing a tiny GPU kernel behind newer work.
  select_controllers_on_host: bool = True

  def validate(self):
    if self.anchor_weights:
      weights = np.asarray(self.anchor_weights, dtype=float)
      if (len(weights) != len(self.anchors) or
          not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError('anchor_weights must be positive finite values, one per explicit anchor')
    if not 0 < self.self_play < 1:
      raise ValueError('pool.self_play must lie strictly between zero and one')
    if self.history_weight <= 0 or self.anchor_weight <= 0:
      raise ValueError('History and anchor weights must be positive')
    if self.active_history < 2 or self.max_history < self.active_history:
      raise ValueError('Need at least two active historical banks, within max_history')
    if self.snapshot_frames <= 0 or self.refresh_frames <= 0:
      raise ValueError('Snapshot and refresh frame intervals must be positive')
    if self.pfsp_power < 0 or not 0 < self.uniform_fraction <= 1:
      raise ValueError('Invalid PFSP power or uniform fraction')


@dataclasses.dataclass(frozen=True)
class PoolLayout:
  """Keep the original two-port learner batch, adding frozen-only players.

  Each port supplies exactly `learner_envs` PPO samples. The current policy
  plays both sides of self-play games and one side of pool games. Pool games
  split evenly across physical ports.
  """
  learner_envs: int
  self_envs: int

  @classmethod
  def build(cls, learner_envs, self_play=.7, quantum=32):
    # 2*S + F = 2*B; S/(S+F) ~= self_play. Round S to a shard boundary.
    target = 2 * learner_envs * self_play / (1 + self_play)
    self_envs = int(round(target / quantum)) * quantum
    if not 0 < self_envs < learner_envs:
      raise ValueError('Batch/shard size is too small for the requested pool mix')
    return cls(learner_envs, self_envs)

  @property
  def frozen_per_port(self):
    return self.learner_envs - self.self_envs

  @property
  def num_envs(self):
    return self.self_envs + 2 * self.frozen_per_port

  def env_indices(self, frozen=False):
    s, h, n = self.self_envs, self.frozen_per_port, self.num_envs
    # [self games, pool games with learner on P1, pool games with learner on P2]
    if frozen:
      return (np.arange(s + h, n), np.arange(s, s + h))
    return (np.arange(s + h), np.r_[np.arange(s), np.arange(s + h, n)])

  def player_indices(self, frozen=False):
    p1, p2 = self.env_indices(frozen)
    return np.r_[p1, self.num_envs + p2]


def atomic_json(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.tmp')
  tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
  os.replace(tmp, path)


class Archive:
  def __init__(self, directory, config):
    config.validate()
    self.directory = Path(directory).resolve()
    self.directory.mkdir(parents=True, exist_ok=True)
    self.config = config
    self.path = self.directory / 'manifest.json'
    self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(
        version=1, entries=[], results={})
    if self.data['version'] != 1:
      raise ValueError('Unsupported opponent archive version')

  @property
  def entries(self):
    return self.data['entries']

  def flush(self):
    atomic_json(self.path, self.data)

  def add_state(self, state, kind, label, step=0, source_sha256=None):
    if kind not in ('history', 'anchor'):
      raise ValueError(f'Unknown opponent kind: {kind}')
    # Never retain optimizer/value/teacher states in the pool.
    policy_state = dict(config=state['config'], name_map=state['name_map'],
                        state={'policy': state['state']['policy']}, step=step)
    if 'rl_config' in state:
      policy_state['agent_config'] = state['rl_config']['agent']
    elif 'agent_config' in state:
      policy_state['agent_config'] = state['agent_config']
    with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as stream:
      temporary = Path(stream.name)
      pickle.dump(policy_state, stream, protocol=pickle.HIGHEST_PROTOCOL)
    try:
      digest = file_digest(temporary)
      # Step numbers can repeat after resuming an older checkpoint or forking
      # an experiment. Include content identity so neither branch is lost.
      identity = f'{kind}_{label}_{digest[:16]}'
      existing = next((e for e in self.entries if e['id'] == identity), None)
      if existing is not None:
        return existing
      path = self.directory / f'{identity}.pkl'
      os.replace(temporary, path)
    finally:
      temporary.unlink(missing_ok=True)
    entry = dict(id=identity, kind=kind, path=str(path), step=int(step),
                 sha256=digest, label=label)
    if source_sha256:
      entry['source_sha256'] = source_sha256
    self.entries.append(entry)
    self.flush()
    return entry

  def import_path(self, path, kind):
    # Input content identity prevents a mutable source filename from silently
    # standing for different policies across runs.
    digest = file_digest(path)
    label = digest[:16]
    existing = next((e for e in self.entries if e['kind'] == kind and (
        e.get('source_sha256') == digest or e['id'] == f'{kind}_{label}')), None)
    if existing is not None:
      return existing
    from slippi_ai import saving
    state = saving.load_state_from_disk(str(path))
    return self.add_state(state, kind, label, state.get('step', 0), source_sha256=digest)

  def prune(self, protected=()):
    history = sorted((e for e in self.entries if e['kind'] == 'history'),
                     key=lambda e: (e['step'], e['id']))
    if len(history) <= self.config.max_history:
      return
    keep = {e['id'] for e in history if e['id'] in protected}
    # Keep the newest half, then spread the remainder over older training.
    keep.update(e['id'] for e in history[-max(1, self.config.max_history // 2):])
    slots = max(0, self.config.max_history - len(keep))
    remaining = [e for e in history if e['id'] not in keep]
    if slots and remaining:
      keep.update(remaining[i]['id'] for i in
                  np.linspace(0, len(remaining) - 1, min(slots, len(remaining)), dtype=int))
    removed = [e for e in history if e['id'] not in keep]
    self.data['entries'] = [e for e in self.entries if e not in removed]
    self.flush()  # Publish the manifest before deleting its old files.
    for entry in removed:
      Path(entry['path']).unlink(missing_ok=True)

  def record_result(self, identity, win, nsm):
    result = self.data['results'].setdefault(identity, dict(games=0, wins=0., nsm=0.))
    result['games'] += 1
    result['wins'] += win
    result['nsm'] += nsm

  def probabilities(self, entries):
    weights = np.ones(len(entries), dtype=float)
    if self.config.pfsp_power:
      for i, entry in enumerate(entries):
        r = self.data['results'].get(entry['id'], {})
        # Beta(1,1) smoothing also gives unseen opponents a useful prior.
        win_rate = (r.get('wins', 0.) + 1) / (r.get('games', 0) + 2)
        weights[i] = (1 - win_rate) ** self.config.pfsp_power
      weights /= weights.sum()
      weights = ((1 - self.config.uniform_fraction) * weights +
                 self.config.uniform_fraction / len(entries))
    return weights / weights.sum()
