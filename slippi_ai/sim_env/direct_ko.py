"""Stock attribution shared by move-specific singles objectives."""
import numpy as np

from slippi_ai.sim_env.rest_reward import MATCH_WIN, MATCH_LOSS, MATCH_DRAW

OTHER, UNATTRIBUTED, OWN_LOSS, FOUR_TARGET_WIN = 8, 16, 32, 64


class DirectKOTracker:
  """Follow the last resolved attack through hit reaction to the stock loss."""
  character_id: int
  target_mask: int
  count_key: str

  def hit_codes(self, hit):
    raise NotImplementedError

  def __init__(self, frame, hits, port, role_ordered):
    slots = frame['slots']
    self.learner_slot = port - 1 if role_ordered else list(slots['source_player'][0]).index(port - 1)
    self.lanes = np.arange(len(frame))
    self.hits = hits
    learner, opponent = self.players(frame)
    if not np.all(learner['char_id'] == self.character_id):
      raise ValueError(f'{type(self).__name__} requires learner character {self.character_id}')
    self.cause = np.zeros(len(frame), np.uint8)
    self.events = np.zeros(len(frame), np.uint32)
    self.target_kos = np.zeros(len(frame), np.int16)
    self._remember(learner, opponent)

  def players(self, frame):
    return frame['slots'][:, self.learner_slot], frame['slots'][:, 1 - self.learner_slot]

  def _remember(self, learner, opponent):
    self.own_stocks = learner['stocks'].copy()
    self.stocks = opponent['stocks'].copy()
    self.percent = opponent['percent'].copy()
    self.action = opponent['action_id'].copy()

  def advance(self, frame, reset):
    learner, opponent = self.players(frame)
    source = learner['source_player']
    hit = self.hits[self.lanes, 1 - source]
    action = opponent['action_id']
    death = (action <= 10) | (opponent['present'] == 0)
    reacting = ((opponent['hitstun'] > 0) | (opponent['hitlag'] > 0) |
                ((action >= 75) & (action <= 91)) | (action == 38))
    # Once the victim recovers, a later SD cannot inherit the earlier hit.
    self.cause[~(reacting | death) | (hit['kind'] != 0)] = 0
    direct = (hit['kind'] == 1) & (hit['source'] == source)
    # Throw releases use a separate engine callback from body hits.
    thrown = ((self.action >= 239) & (self.action <= 243)) | ((action >= 239) & (action <= 243))
    self.cause[direct | (thrown & (opponent['percent'] > self.percent))] = OTHER
    codes = self.hit_codes(hit)
    targeted = direct & (codes != 0)
    self.cause[targeted] = codes[targeted]
    lost = opponent['stocks'] < self.stocks
    self.events[:] = np.where(lost, np.where(self.cause, self.cause, UNATTRIBUTED), 0)
    self.events[targeted] |= self.cause[targeted].astype(np.uint32) << 8
    self.events |= (learner['stocks'] < self.own_stocks).astype(np.uint32) * OWN_LOSS
    self.events[reset] = 0
    self.target_kos[reset] = 0
    self.target_kos += (self.events & self.target_mask) != 0
    self.cause[lost | reset] = 0
    self._remember(learner, opponent)

  def finish(self, lane, game, physical_port):
    win = game['winner_port'] == physical_port
    self.events[lane] |= MATCH_WIN if win else MATCH_DRAW if game['winner_port'] is None else MATCH_LOSS
    if win and game['stockout'] and self.target_kos[lane] == 4:
      self.events[lane] |= FOUR_TARGET_WIN
    game['learner_port'] = physical_port
    game[self.count_key] = int(self.target_kos[lane])
