"""One-frame melee-brute Rest substitution for fixed-port exhibition capture."""
import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np

from slippi_ai.sim_env.rest_reward import ATTEMPT, HIT


class RestOracle:
  def __init__(self, native, tracker, library):
    # The fork's take-back code is built against this recording core's private
    # match and arena layouts. Reject different builds before accessing them.
    core = Path(os.environ['MSL_CORE_LIBRARY'])
    with core.open('rb') as f:
      if hashlib.file_digest(f, 'sha256').hexdigest() != '4c40985e71cf1f7f91fee2fc52aa145ae30c25610d3bea3a51cb977071a9a770':
        raise ValueError('Rest oracle helper and recording core ABI mismatch')
    self.lib = ctypes.CDLL(library)
    void = ctypes.c_void_p
    for name, args, result in (
        ('open', [void, ctypes.c_uint], void), ('mark', [void], None),
        ('rewind', [void], None), ('reset', [void, ctypes.c_uint], None),
        ('close', [void], None)):
      fn = getattr(self.lib, 'oracle_' + name)
      fn.argtypes, fn.restype = args, result
    self.native = native
    self.tracker = tracker
    self.handle = self.lib.oracle_open(native._handle, native.batch_size)
    if not self.handle:
      raise RuntimeError('Could not create melee-brute take-back')
    self.frames = [[] for _ in range(native.batch_size)]
    pad = native.current_action_frame['players'][:, tracker.port]
    self.original = np.empty_like(pad)
    self.down_b = np.zeros((), dtype=pad.dtype)
    for key in ('main_stick_x', 'c_stick_x', 'c_stick_y'):
      self.down_b[key] = .5
    self.down_b['buttons']['B'] = True

  def close(self):
    if self.handle:
      self.lib.oracle_close(self.handle)
      self.handle = None

  def fresh_rest_hits(self):
    tr = self.tracker
    p, victim = tr.players(self.native.current_frame)
    credit = self.native.hit_credit()
    attack, hit = credit[:, tr.port], credit[:, 1-tr.port]
    entering = ~tr.resting & (p['action_id'] >= 369) & (p['action_id'] <= 372)
    distinct = (hit['instance'] != 0) & (hit['instance'] != tr.instance)
    ours = (hit['source'] == tr.port) & (attack['landed'] == 21)
    same_attack = (hit['instance'] == attack['attack_instance']) | (hit['instance'] == tr.attacker_instance)
    action = victim['action_id']
    struck = ((victim['percent'] > tr.percent) | (victim['hitlag'] > 0) |
              (victim['hitstun'] > 0) | ((action >= 75) & (action <= 91)) |
              (action == 38) | (action <= 10) | (victim['present'] == 0))
    return entering & distinct & ours & same_attack & struck

  def apply(self, last_controller):
    native = self.native
    if native.t == native.length:
      native.reset_cursor()
    t = native.t
    pad = native.current_action_frame['players'][:, self.tracker.port]
    self.original[:] = pad
    self.lib.oracle_mark(self.handle)
    try:
      pad[:] = self.down_b
      native.step(step_mask=~native._pending_reset.astype(bool))
      candidate = self.fresh_rest_hits()
    finally:
      self.lib.oracle_rewind(self.handle)
      native.t = t
      pad[:] = self.original

    # Leave a naturally successful Rest alone, including its exact analog input.
    if np.any(candidate):
      try:
        native.step(step_mask=candidate)
        candidate &= ~self.fresh_rest_hits()
      finally:
        self.lib.oracle_rewind(self.handle)
        native.t = t
    self.applied = candidate
    if np.any(candidate):
      pad[candidate] = self.down_b
      last_controller.main_stick.x[candidate] = .5
      last_controller.main_stick.y[candidate] = 0.
      last_controller.c_stick.x[candidate] = .5
      last_controller.c_stick.y[candidate] = .5
      last_controller.shoulder[candidate] = 0.
      for name in last_controller.buttons._fields:
        getattr(last_controller.buttons, name)[candidate] = name == 'B'

  def confirm(self, reset):
    flags = ATTEMPT | HIT
    if np.any(self.applied & ((self.tracker.events & flags) != flags)):
      raise RuntimeError('Substituted down-B failed to produce an actual fresh Rest hit')
    ids = self.native.current_frame['frame_id']
    for i in np.flatnonzero(self.applied):
      self.frames[i].append(int(ids[i]))
    for i in np.flatnonzero(reset):
      self.frames[i].clear()
      self.lib.oracle_reset(self.handle, int(i))
