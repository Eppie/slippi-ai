"""Reward a Falcon stock only when forward air directly finishes it."""
import numpy as np

from slippi_ai.sim_env.direct_ko import DirectKOTracker, OTHER, UNATTRIBUTED, OWN_LOSS, FOUR_TARGET_WIN
from slippi_ai.sim_env.rest_reward import MATCH_WIN, MATCH_LOSS, MATCH_DRAW

KNEE = 1
ATTACK_AIR_F = 66
EVENTS = dict(knee_kos=KNEE, knee_hits=KNEE << 8, other_kos=OTHER,
              unattributed=UNATTRIBUTED, stocks_lost=OWN_LOSS,
              wins=MATCH_WIN, losses=MATCH_LOSS, draws=MATCH_DRAW,
              four_knee_wins=FOUR_TARGET_WIN)


def rewards(events, stock_value):
  return ((events & KNEE) != 0).astype(np.float32) * stock_value


class KneeTracker(DirectKOTracker):
  character_id = 2
  target_mask = KNEE
  count_key = 'knee_kos'

  def hit_codes(self, hit):
    # Both the clean knee and the late forward-air hit are AttackAirF.
    return (hit['action'] == ATTACK_AIR_F).astype(np.uint8)
