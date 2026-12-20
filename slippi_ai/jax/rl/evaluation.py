"""Game-level NSM and paired comparisons for a fixed evaluation panel.

NSM follows https://ericyuegu.com/hillclimbing-melee/: per-game stock
difference / simulated minutes. No shaped rewards or wall-clock time enter it.
"""

import hashlib
import json
import math

import numpy as np

PROTOCOL = 'melee-nsm-v1'
FRAMES_PER_MINUTE = 3600


def file_digest(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def panel_digest(panel):
  # Paths are locators; file contents and evaluation settings define identity.
  content = json.loads(json.dumps(panel))
  content.pop('panel_id', None)
  for opponent in content['opponents']:
    opponent.pop('path', None)
  return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def score_game(game, player_port=1, starting_stocks=4):
  """Score a completed or explicitly time-limited episode from its final stocks.

  `frames` is elapsed simulation frames from the reset state (including the
  standard countdown). This convention is fixed in the panel protocol.
  """
  if player_port not in (1, 2):
    raise ValueError('player_port must be 1 or 2')
  frames = int(game['frames'])
  stocks = tuple(map(int, game['stocks']))
  if frames <= 0 or len(stocks) != 2:
    raise ValueError('A scored game needs positive elapsed frames and two stocks')
  if any(s < 0 or s > starting_stocks for s in stocks):
    raise ValueError('Final stocks exceed the configured starting stocks')
  own, other = stocks[player_port - 1], stocks[2 - player_port]
  taken, lost = starting_stocks - other, starting_stocks - own
  minutes = frames / FRAMES_PER_MINUTE
  return dict(
      frames=frames, stocks_taken=taken, stocks_lost=lost,
      nsm=(taken - lost) / minutes,
      stocks_taken_per_minute=taken / minutes,
      stocks_lost_per_minute=lost / minutes,
      win=float(game['winner_port'] == player_port),
      tie=game['winner_port'] is None,
      timeout=bool(game['max_frame_reached']))


def summarize(games):
  if not games:
    raise ValueError('Cannot summarize an empty game cohort')
  minutes = sum(g['frames'] for g in games) / FRAMES_PER_MINUTE
  nsm_stats = _difference_summary(np.asarray([g['nsm'] for g in games]))
  return dict(
      games=len(games), nsm=nsm_stats['delta_nsm'],
      nsm_confidence_95=nsm_stats['confidence_95'],
      pooled_nsm=sum(g['stocks_taken'] - g['stocks_lost'] for g in games) / minutes,
      stocks_taken_per_minute=sum(g['stocks_taken'] for g in games) / minutes,
      stocks_lost_per_minute=sum(g['stocks_lost'] for g in games) / minutes,
      win_rate=float(np.mean([g['win'] for g in games])),
      ties=sum(g['tie'] for g in games), timeouts=sum(g['timeout'] for g in games),
      simulated_minutes=minutes)


def score_at_frames(game, player_port, starting_stocks, cutoffs):
  """Score prefixes of the same initial episode, retaining early terminal results."""
  result = {}
  for cutoff in cutoffs:
    finished = game['frames'] <= cutoff
    position = game if finished else game['interim_scores'][cutoff]
    frames = min(game['frames'], cutoff)
    scored = score_game(dict(position, frames=frames, max_frame_reached=not finished),
                        player_port, starting_stocks)
    result[str(cutoff)] = dict(frames=frames, stocks=position['stocks'], percents=position['percents'],
                               winner_port=position['winner_port'], nsm=scored['nsm'], finished=finished)
  return result


def paired_comparison(baseline, candidate):
  """Candidate-minus-baseline NSM; reject mismatched or incomplete cohorts."""
  for result in (baseline, candidate):
    if result.get('protocol') != PROTOCOL or not result.get('complete'):
      raise ValueError('Comparison requires complete, compatible evaluation results')
  if baseline['panel_id'] != candidate['panel_id']:
    raise ValueError('Cannot pair results from different panels')
  if baseline.get('candidate', {}).get('character') != candidate.get('candidate', {}).get('character'):
    raise ValueError('Paired alternatives must play the same character')

  def index(result):
    indexed = {g['case_id']: g for g in result['games']}
    if len(indexed) != len(result['games']):
      raise ValueError('Duplicate evaluation case IDs')
    return indexed

  before, after = index(baseline), index(candidate)
  if not before or before.keys() != after.keys():
    raise ValueError('Paired results must contain exactly the same cases')
  keys = sorted(before)
  differences = np.array([after[k]['nsm'] - before[k]['nsm'] for k in keys])
  if not np.isfinite(differences).all():
    raise ValueError('Paired NSM values must be finite')
  for key in before:
    if any(before[key].get(field) != after[key].get(field)
           for field in ('opponent', 'stage', 'player_port', 'seed')):
      raise ValueError('Paired case metadata does not match')
  def summarize_pairs(indices):
    values = differences[indices]
    summary = _difference_summary(values)
    if all('seed' in before[keys[i]] for i in indices):
      # The same match seed occurs on multiple stages and both ports. Cluster
      # their residuals together while retaining the game-weighted NSM delta.
      seed_values = [before[keys[i]]['seed'] for i in indices]
      seeds, groups = np.unique(seed_values, return_inverse=True)
      summary['seed_blocks'] = len(seeds)
      interval = None
      if len(seeds) > 1:
        from scipy.stats import t
        residuals = np.bincount(groups, weights=values - values.mean())
        se = np.linalg.norm(residuals) * math.sqrt(len(seeds) / (len(seeds) - 1)) / len(values)
        radius = float(t.ppf(.975, len(seeds) - 1) * se)
        interval = [summary['delta_nsm'] - radius, summary['delta_nsm'] + radius]
      summary['confidence_95_seed_clustered'] = interval
    return summary

  result = summarize_pairs(np.arange(len(keys)))
  if all('opponent' in game for game in before.values()):
    result['by_opponent'] = {
        opponent: summarize_pairs([i for i, key in enumerate(keys) if before[key]['opponent'] == opponent])
        for opponent in sorted({game['opponent'] for game in before.values()})}
  return result


def _difference_summary(differences):
  mean = float(differences.mean())
  interval = None
  if len(differences) >= 2:
    from scipy.stats import t
    radius = float(t.ppf(.975, len(differences) - 1) *
                   differences.std(ddof=1) / math.sqrt(len(differences)))
    interval = [mean - radius, mean + radius]
  return dict(pairs=len(differences), delta_nsm=mean, confidence_95=interval)
