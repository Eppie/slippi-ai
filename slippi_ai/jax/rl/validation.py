"""Playing-strength checks independent of optimizer and training telemetry."""

import math

from slippi_ai.jax.rl import evaluation


def assess(baseline, candidate, *, max_nsm_regression=.2,
           max_opponent_nsm_regression=.35, min_win_rates=None):
  comparison = evaluation.paired_comparison(baseline, candidate)
  reasons = []
  if comparison['delta_nsm'] < -max_nsm_regression:
    reasons.append('overall_nsm_regression')
  for opponent, delta in comparison.get('by_opponent', {}).items():
    if delta['delta_nsm'] < -max_opponent_nsm_regression:
      reasons.append(f'{opponent}:nsm_regression')
  # Recompute from the games; do not trust cached summaries in an input file.
  by_opponent = {}
  for opponent in {g['opponent'] for g in candidate['games']}:
    games = [g for g in candidate['games'] if g['opponent'] == opponent]
    if not all(math.isfinite(float(g['win'])) and 0 <= g['win'] <= 1 for g in games):
      raise ValueError('Invalid game win values')
    by_opponent[opponent] = evaluation.summarize(games)
  for opponent, floor in (min_win_rates or {}).items():
    if opponent not in by_opponent:
      raise ValueError(f'Missing required opponent {opponent}')
    if by_opponent[opponent]['win_rate'] < floor:
      reasons.append(f'{opponent}:win_rate_below_floor')
  return dict(accepted=not reasons, reasons=reasons, comparison=comparison,
              by_opponent=by_opponent)
