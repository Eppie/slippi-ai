"""Direct Marth smash-tipper finishes, using the simulator's resolved body hits."""
import numpy as np

from slippi_ai.sim_env.direct_ko import DirectKOTracker, OTHER, UNATTRIBUTED, OWN_LOSS, FOUR_TARGET_WIN
from slippi_ai.sim_env.rest_reward import MATCH_WIN, MATCH_LOSS, MATCH_DRAW

FORWARD, UP, DOWN = 1, 2, 4
FOUR_TIPPER_WIN = FOUR_TARGET_WIN
TIPPER = FORWARD | UP | DOWN
EVENTS = dict(forward_kos=FORWARD, up_kos=UP, down_kos=DOWN, other_kos=OTHER,
              unattributed=UNATTRIBUTED, marth_losses=OWN_LOSS, wins=MATCH_WIN,
              losses=MATCH_LOSS, draws=MATCH_DRAW, four_tipper_wins=FOUR_TIPPER_WIN,
              forward_hits=FORWARD << 8, up_hits=UP << 8, down_hits=DOWN << 8)

# Internal common action IDs. Marth uses AttackS4S for forward smash.
_SMASH = np.zeros(65536, np.uint8)
_SMASH[60], _SMASH[63], _SMASH[64] = FORWARD, UP, DOWN


def rewards(events, stock_value, win_bonus):
  stocks = (((events & TIPPER) != 0).astype(np.float32)
            - ((events & OTHER) != 0) - ((events & OWN_LOSS) != 0))
  matches = (((events & FOUR_TIPPER_WIN) != 0).astype(np.float32)
             - ((events & MATCH_LOSS) != 0))
  return stock_value * stocks + win_bonus * matches


class TipperTracker(DirectKOTracker):
  character_id = 18
  target_mask = TIPPER
  count_key = 'tipper_kos'

  def hit_codes(self, hit):
    return np.where(hit['hitbox'] == 3, _SMASH[hit['action']], 0)

  @property
  def tipper_kos(self):
    return self.target_kos
