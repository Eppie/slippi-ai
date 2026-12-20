"""A small bank of delayed, frozen policies with episode-locked routing."""

import collections
import json
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai import eval_lib
from slippi_ai.controller_heads import SampleOutputs
from slippi_ai.jax.rl.evaluation import score_game
from slippi_ai.jax.rl.opponents import atomic_json


@jax.jit
def _select_controller(indices, controllers):
  def select(*values):
    result = values[0]
    for i, value in enumerate(values[1:], 1):
      mask = (indices == i).reshape(indices.shape + (1,) * (value.ndim - 1))
      result = jnp.where(mask, value, result)
    return result
  return jax.tree.map(select, *controllers)


def _select_host_controller(indices, controllers):
  # BasicAgent prefetched these delayed outputs when they were generated.
  # A new GPU select would sit behind unrelated, newer inference work and
  # make the simulator wait for it before consuming already-ready actions.
  controllers = jax.device_get(controllers)
  def select(*values):
    result = values[0].copy()
    for i, value in enumerate(values[1:], 1):
      mask = (indices == i).reshape(indices.shape + (1,) * (value.ndim - 1))
      np.copyto(result, value, where=mask)
    return result
  return jax.tree.map(select, *controllers)


class FrozenPoolAgent:
  """Match the DelayedAgent interface without supplying any PPO trajectories.

  All banks see the same observations. Selection IDs pass through the same
  delay as actions. A retiring bank receives no new episodes and is replaced
  only after both episode references and queued actions have drained.
  """

  def __init__(self, archive, agent_kwargs, batch_size, env_ids, learner_ports):
    self.archive = archive
    self.config = archive.config
    self._rng = np.random.default_rng(self.config.seed)
    self._batch_size = batch_size
    self.env_ids = np.asarray(env_ids)
    self.learner_ports = np.asarray(learner_ports)
    history = [e for e in archive.entries if e['kind'] == 'history']
    # A previous training phase may have used different fixed opponents.
    # Keep their files and match records, but load only the configured set.
    anchors = ([archive.import_path(path, 'anchor') for path in self.config.anchors]
               if self.config.anchors else
               [e for e in archive.entries if e['kind'] == 'anchor'])
    if not history or not anchors:
      raise ValueError('An opponent pool requires historical policies and fixed anchors')
    if len({entry['id'] for entry in anchors}) != len(anchors):
      raise ValueError('Fixed opponents must refer to distinct checkpoint files')
    if len(anchors) > 2:
      raise ValueError('Keep at most two active anchors to bound frozen GPU models')
    self._anchor_priors = {}
    if getattr(self.config, 'anchor_weights', []):
      # Bind priors to checkpoint content rather than archive/import order.
      # Restoring a saved bank order must not swap teacher and history weights.
      self._anchor_priors = {entry['id']: float(weight) for entry, weight in
                            zip(anchors, self.config.anchor_weights, strict=True)}
    self.entries = [history[i % len(history)] for i in range(self.config.active_history)] + anchors
    active_path = archive.directory / 'active.json'
    if active_path.exists():
      try:
        saved = json.loads(active_path.read_text())
        by_id = {entry['id']: entry for entry in archive.entries}
        restored = [by_id[entry['id']] for entry in saved['active']]
        if (len(restored) == len(self.entries) and
            [e['kind'] for e in restored] == [e['kind'] for e in self.entries] and
            {e['id'] for e in restored if e['kind'] == 'anchor'} == {e['id'] for e in anchors}):
          # Restarting creates fresh matches, so a pending replacement can be
          # installed immediately without changing any ongoing opponent.
          retiring, pending = saved.get('retiring_id'), saved.get('pending_id')
          if retiring and pending in by_id:
            restored = [by_id[pending] if e['id'] == retiring else e for e in restored]
          self.entries = restored
          logging.info('Restored active opponent pool: %s', [e['id'] for e in restored])
      except (OSError, ValueError, KeyError, TypeError):
        logging.warning('Could not restore active pool from %s; using archive seeds', active_path)
    self.banks = []
    self._bank_configs = []
    current_config = agent_kwargs.get('state', {}).get('config')
    for i, entry in enumerate(self.entries):
      from slippi_ai import saving
      kwargs = agent_kwargs.copy()
      kwargs['jax'] = kwargs['jax'].copy()
      kwargs['state'] = saving.load_state_from_disk(entry['path'])
      if current_config is not None and any(
          kwargs['state']['config'].get(key) != current_config.get(key)
          for key in ('network', 'controller_head', 'embed', 'policy', 'max_names', 'observation')):
        raise ValueError(f'Pool policy {entry["id"]} must match the current model configuration')
      self._bank_configs.append(kwargs['state']['config'])
      kwargs['jax']['seed'] = self.config.seed + i + 1
      kwargs['async_inference'] = False
      self.banks.append(eval_lib.build_delayed_agent(
          console_delay=0, batch_size=batch_size, **kwargs))
    self.policy = self.banks[0].policy
    self.delay = self.banks[0].delay
    self.batch_steps = self.banks[0].batch_steps
    for bank in self.banks:
      if (bank.delay, bank.batch_steps, bank.policy.frame_skip) != (
          self.delay, self.batch_steps, self.policy.frame_skip):
        raise ValueError('Active pool policies must share delay, batching and frame skip')
    for config in self._bank_configs[1:]:
      if any(config.get(key) != self._bank_configs[0].get(key)
             for key in ('controller_head', 'embed')):
        raise ValueError('Pool policies must share controller encoding and head configuration')
    self.dummy_sample_outputs = self.banks[0].dummy_sample_outputs
    self._selected = np.zeros(batch_size, np.int32)
    self._episode_ids = np.full(batch_size, -1, np.int64)
    self._assignments = {}
    self._recent_games = collections.deque(maxlen=4096)
    self._selection_queue = collections.deque(
        self._selected.copy() for _ in range(self.delay))
    self._retiring = None
    self._refresh_cursor = 0
    self._pending_entry = None
    self._publish_active()

  def _publish_active(self):
    atomic_json(self.archive.directory / 'active.json', dict(
        time=time.time(), frozen_streams=self._batch_size,
        active=[dict(id=e['id'], kind=e['kind'], step=e['step']) for e in self.entries],
        retiring_id=(self.entries[self._retiring]['id'] if self._retiring is not None else None),
        pending_id=self._pending_entry['id'] if self._pending_entry is not None else None))

  @property
  def name_code(self):
    return self.banks[0].name_code

  @property
  def rating(self):
    return self.banks[0].rating

  @property
  def hidden_state(self):
    return self.banks[0].hidden_state

  def decode_controller(self, controller):
    return self.banks[0].decode_controller(controller)

  def push(self, game, needs_reset):
    slots = np.flatnonzero(needs_reset)
    if slots.size:
      weights = np.array([
          self.config.history_weight / self.config.active_history
          if e['kind'] == 'history' else
          self.config.anchor_weight / (len(self.entries) - self.config.active_history)
          for e in self.entries])
      # PFSP changes coverage within a category, not the history/anchor mix.
      for kind in ('history', 'anchor'):
        indices = [i for i, e in enumerate(self.entries)
                   if e['kind'] == kind and i != self._retiring]
        weights[[i for i, e in enumerate(self.entries) if e['kind'] == kind]] = 0
        entries = [self.entries[i] for i in indices]
        if entries:
          mass = self.config.history_weight if kind == 'history' else self.config.anchor_weight
          probabilities = self.archive.probabilities(entries)
          if kind == 'anchor' and self._anchor_priors:
            probabilities *= [self._anchor_priors[e['id']] for e in entries]
            probabilities /= probabilities.sum()
          weights[indices] = mass * probabilities
      self._selected[slots] = self._rng.choice(
          len(self.banks), size=len(slots), p=weights / weights.sum())
      self._episode_ids[slots] += 1
      for slot in slots:
        self._assignments[(int(self.env_ids[slot]), int(self._episode_ids[slot]))] = (
            self.entries[self._selected[slot]]['id'], int(self.learner_ports[slot]))
    self._selection_queue.append(self._selected.copy())
    # Each delayed agent owns its observation filter and copies batched input.
    for bank in self.banks:
      bank.push(jax.tree.map(np.copy, game), needs_reset)

  def pop(self):
    indices = self._selection_queue.popleft()
    outputs = [bank.pop() for bank in self.banks]
    controllers = tuple(o.controller_state for o in outputs)
    if self.config.select_controllers_on_host:
      controller = _select_host_controller(indices, controllers)
    else:
      controller = _select_controller(jnp.asarray(indices), controllers)
    # Frozen logits are never used or stored by the rollout worker.
    return SampleOutputs(controller, ())

  def peek_n(self, n):
    for bank in self.banks:
      bank.peek_n(n)
    return []

  def record_games(self, games):
    for game in games:
      key = (game['env_id'], game['episode_id'])
      assignment = self._assignments.pop(key, None)
      if assignment is None:
        continue  # A current-vs-current game, or an as-yet-unobserved reset.
      identity, player_port = assignment
      score = score_game(game, player_port)
      win = .5 if score['tie'] else score['win']
      self.archive.record_result(identity, win, score['nsm'])
      self._recent_games.append(('anchor' if identity.startswith('anchor_') else 'history',
                                 win, score['nsm']))
      game.update(opponent_id=identity, learner_port=player_port, nsm=score['nsm'])

  def request_refresh(self):
    if self._retiring is not None:
      return
    bank_index = self._refresh_cursor % self.config.active_history
    self._refresh_cursor += 1
    current_ids = {e['id'] for e in self.entries[:self.config.active_history]}
    choices = [e for e in self.archive.entries
               if e['kind'] == 'history' and e['id'] not in current_ids]
    if not choices:
      return
    self._pending_entry = choices[self._rng.choice(
        len(choices), p=self.archive.probabilities(choices))]
    self._retiring = bank_index
    self._publish_active()

  def try_refresh(self):
    if self._retiring is None:
      return False
    index = self._retiring
    if np.any(self._selected == index) or any(
        np.any(ids == index) for ids in self._selection_queue):
      return False
    # A delayed agent can have queued counterfactual actions even after routing
    # IDs drain. They cannot be selected now; subsequent reset observations
    # initialize the new policy's recurrent state before it enters a match.
    from slippi_ai import saving
    state = saving.load_state_from_disk(self._pending_entry['path'])
    keys = ('network', 'controller_head', 'embed', 'policy', 'max_names', 'observation')
    if any(state['config'].get(key) != self._bank_configs[index].get(key) for key in keys):
      raise ValueError('Refreshed pool policies must share the bank architecture/config')
    self.banks[index].set_policy_state(state['state']['policy'])
    self._bank_configs[index] = state['config']
    old_identity = self.entries[index]['id']
    self.entries[index] = self._pending_entry
    self._retiring = self._pending_entry = None
    self._publish_active()
    logging.info('Rotated frozen pool bank %d: %s -> %s',
                 index, old_identity, self.entries[index]['id'])
    return True

  def protected_ids(self):
    ids = [entry['id'] for entry in self.entries]
    if self._pending_entry is not None:
      ids.append(self._pending_entry['id'])
    return ids

  def metrics(self):
    results = list(self.archive.data['results'].values())
    games = sum(r['games'] for r in results)
    recent = {}
    for kind in ('anchor', 'history'):
      rows = [r for r in self._recent_games if r[0] == kind]
      recent[kind] = dict(games=len(rows),
          win_rate=sum(r[1] for r in rows) / max(len(rows), 1),
          nsm=sum(r[2] for r in rows) / max(len(rows), 1))
    return dict(archive_history=sum(e['kind'] == 'history' for e in self.archive.entries),
                active_models=len(self.banks), retiring=int(self._retiring is not None),
                completed_games=games,
                recent=recent,
                nsm=sum(r['nsm'] for r in results) / max(games, 1),
                win_rate=sum(r['wins'] for r in results) / max(games, 1))
