import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from slippi_ai.jax.rl import evaluation as ev


def game(stocks=(4, 0), frames=3600, winner=1):
  return dict(stocks=stocks, frames=frames, winner_port=winner, max_frame_reached=False)


def test_nsm_uses_stocks_simulated_minutes_and_player_perspective():
  win = ev.score_game(game(frames=1800))
  assert win['nsm'] == 8
  assert win['stocks_taken_per_minute'] == 8
  assert ev.score_game(game(frames=1800), player_port=2)['nsm'] == -8
  assert ev.score_game(game(stocks=(2, 1)))['nsm'] == 1
  assert ev.score_game(game(stocks=(0, 2), winner=2))['nsm'] == -2
  with pytest.raises(ValueError):
    ev.score_game(game(frames=0))


def test_per_game_mean_and_duration_weighted_nsm_are_distinct():
  result = ev.summarize([
      ev.score_game(game(frames=1800)), ev.score_game(game(stocks=(0, 4), frames=7200))])
  assert result['nsm'] == 3  # (8 + -2) / 2
  assert result['pooled_nsm'] == 0  # (4 - 4) / 2.5 minutes


def result(values):
  return dict(protocol=ev.PROTOCOL, panel_id='fixed', complete=True,
              games=[dict(case_id=str(i), nsm=x) for i, x in enumerate(values)])


def test_paired_nsm_aligns_cases_and_reports_student_t_interval():
  before, after = result([1, 4, -2]), result([2, 5, -1])
  after['games'].reverse()
  assert ev.paired_comparison(before, after) == dict(
      pairs=3, delta_nsm=1., confidence_95=[1., 1.])
  varied = ev.paired_comparison(result([0, 0, 0]), result([1, 2, 3]))
  np.testing.assert_allclose(varied['confidence_95'], [-.48413771, 4.48413771])
  assert ev.paired_comparison(result([1]), result([2]))['confidence_95'] is None


def test_paired_comparison_keeps_opponent_regressions_visible():
  before, after = result([0, 0, 0, 0]), result([2, 2, -1, -1])
  for arm in (before, after):
    for i, case in enumerate(arm['games']):
      case['opponent'] = 'teacher' if i < 2 else 'heldout'
  compared = ev.paired_comparison(before, after)
  assert compared['delta_nsm'] == .5
  assert compared['by_opponent']['heldout']['delta_nsm'] == -1
  after['games'][0]['opponent'] = 'other'
  with pytest.raises(ValueError, match='metadata'):
    ev.paired_comparison(before, after)


def test_repeating_games_within_seeds_does_not_narrow_the_cluster_interval():
  before, after = result([0] * 6), result([1, 1, 2, 2, 3, 3])
  for arm in (before, after):
    for i, game in enumerate(arm['games']):
      game['seed'] = i // 2
  compared = ev.paired_comparison(before, after)
  assert compared['seed_blocks'] == 3
  assert compared['delta_nsm'] == 2
  np.testing.assert_allclose(compared['confidence_95_seed_clustered'], [-.48413771, 4.48413771])
  assert compared['confidence_95'][0] > compared['confidence_95_seed_clustered'][0]


@pytest.mark.parametrize('mutation', [
    lambda r: r.update(panel_id='other'),
    lambda r: r.update(complete=False),
    lambda r: r['games'].pop(),
    lambda r: r['games'].append(copy.copy(r['games'][0])),
])
def test_unpaired_or_incomplete_results_are_rejected(mutation):
  before, after = result([1, 2]), result([1, 2])
  mutation(after)
  with pytest.raises(ValueError):
    ev.paired_comparison(before, after)


def test_panel_identity_covers_matchups_and_settings_but_not_file_location():
  panel = dict(opponents=[dict(id='anchor', path='/a', sha256='abc')],
               cases=[dict(stage='BATTLEFIELD', seed=42)], max_frames=7200)
  changed = copy.deepcopy(panel)
  changed['opponents'][0]['path'] = '/b'
  assert ev.panel_digest(panel) == ev.panel_digest(changed)
  changed['cases'][0]['seed'] = 43
  assert ev.panel_digest(panel) != ev.panel_digest(changed)


def test_parallel_scoring_keeps_action_batches_and_restores_case_order(tmp_path, monkeypatch):
  from scripts import rl_eval_parallel

  opponents = [dict(id=name, sha256=name) for name in ('a', 'b')]
  cases = [dict(case_id=f'{seed}/{port}/{name}', opponent=name, player_port=port, seed=seed)
           for seed in (777, 778, 779) for port in (1, 2) for name in ('a', 'b')]
  panel = dict(protocol=ev.PROTOCOL, cases=cases, opponents=opponents,
               batch_size=4, batch_steps=8, action_seed=777)
  panel['panel_id'] = ev.panel_digest(panel)
  path = tmp_path / 'panel.json'
  path.write_text(json.dumps(panel))
  groups = []

  def score_worker(command, **kwargs):
    sub = json.loads(Path(command[command.index('--panel') + 1]).read_text())
    assert sub['panel_id'] == ev.panel_digest(sub)
    assert all(sub[k] == panel[k] for k in ('batch_size', 'batch_steps', 'action_seed'))
    for name, port in sorted({(c['opponent'], c['player_port']) for c in sub['cases']}):
      def matching(rows):
        return [c for c in rows if (c['opponent'], c['player_port']) == (name, port)]
      assert matching(sub['cases']) == matching(cases)
      groups.append((name, port))
    games = [dict(**c, **ev.score_game(game(), c['player_port'])) for c in reversed(sub['cases'])]
    receipt = dict(complete=True, protocol=ev.PROTOCOL, panel_id=sub['panel_id'],
                   candidate=dict(sha256='candidate'), games=games)
    Path(command[command.index('--out') + 1]).write_text(json.dumps(receipt))
    return SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0, returncode=0)

  monkeypatch.setattr(rl_eval_parallel.subprocess, 'Popen', score_worker)
  out = tmp_path / 'result.json'
  rl_eval_parallel.evaluate_parallel(SimpleNamespace(
      panel=str(path), checkpoint='fox', out=str(out), parallel_groups=3,
      workers=2, chunk=80, name=None, character=None, rating=None))
  scored = json.loads(out.read_text())
  assert sorted(groups) == [('a', 1), ('a', 2), ('b', 1), ('b', 2)]
  assert scored['complete'] and scored['panel_id'] == panel['panel_id']
  assert [g['case_id'] for g in scored['games']] == [c['case_id'] for c in cases]
  assert scored['summary']['games'] == len(cases)


def test_evaluation_pins_a_checkpoint_even_if_the_filename_is_replaced(tmp_path, monkeypatch):
  import hashlib
  import os
  import pickle
  from scripts import rl_eval
  path, replacement = tmp_path / 'latest.pkl', tmp_path / 'replacement.pkl'
  def checkpoint(weight):
    return dict(config={}, state={'policy': {'weight': weight}}, name_map={})
  path.write_bytes(pickle.dumps(checkpoint(1)))
  expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
  replacement.write_bytes(pickle.dumps(checkpoint(999)))
  original_digest = hashlib.file_digest
  def replace_then_hash(stream, algorithm):
    os.replace(replacement, path)
    return original_digest(stream, algorithm)
  monkeypatch.setattr(hashlib, 'file_digest', replace_then_hash)
  spec, state = rl_eval.model_spec(path, name='Hax', character='fox', return_state=True)
  assert spec['sha256'] == expected_hash
  assert state['state']['policy']['weight'] == 1
  assert pickle.loads(path.read_bytes())['state']['policy']['weight'] == 999
