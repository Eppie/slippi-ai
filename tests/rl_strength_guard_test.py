"""Reject behavioral collapse even when process and KL diagnostics are healthy."""

import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest

from slippi_ai.jax.rl import evaluation
from slippi_ai.jax.rl.validation import assess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rl_strength_guard import StrengthGuard


def panel_and_result(tmp_path):
  panel = dict(opponents=[dict(id='teacher', path='/teacher', sha256='fixed')],
      cases=[dict(case_id=str(i), opponent='teacher', stage='BATTLEFIELD', player_port=1, seed=i)
             for i in range(4)], max_frames=7200)
  panel['panel_id'] = evaluation.panel_digest(panel)
  games = [dict(case, **evaluation.score_game(dict(
      stocks=(3, 0), frames=3600, winner_port=1, max_frame_reached=False))) for case in panel['cases']]
  result = dict(protocol=evaluation.PROTOCOL, panel_id=panel['panel_id'], complete=True,
                candidate=dict(character='FOX'), games=games)
  return panel, result


def test_strength_guard_checks_each_opponent_and_ignores_cached_summaries(tmp_path):
  _, baseline = panel_and_result(tmp_path)
  candidate = copy.deepcopy(baseline)
  for game in candidate['games']:
    game['nsm'], game['win'] = -4., 0.
  candidate['summary'] = dict(nsm=999, win_rate=1)
  verdict = assess(baseline, candidate, min_win_rates={'teacher': .75})
  assert not verdict['accepted']
  assert 'teacher:win_rate_below_floor' in verdict['reasons']
  assert verdict['comparison']['confidence_95'][1] < 0
  with pytest.raises(ValueError):
    candidate['complete'] = False
    assess(baseline, candidate)


def setup_guard(tmp_path, include_reference=False):
  checkpoint = dict(step=0, state=dict(policy={'weight': np.array([1.])},
      policy_optimizer={'moment': np.array([2.])}, value_function={'v': np.array([3.])},
      value_optimizer={'moment': np.array([4.])}))
  latest = tmp_path / 'latest.pkl'
  latest.write_bytes(pickle.dumps(checkpoint))
  panel, baseline = panel_and_result(tmp_path)
  if include_reference:
    panel['opponents'].append(dict(id='reference', path='/reference', sha256='fixed-ref'))
    for items in (panel['cases'], baseline['games']):
      items.extend([dict(x, opponent='reference', case_id='ref/' + x['case_id']) for x in items])
    baseline['panel_id'] = panel['panel_id'] = evaluation.panel_digest(panel)
  baseline['candidate'].update(path=str(latest), sha256=evaluation.file_digest(latest))
  panel_path, baseline_path = tmp_path / 'panel.json', tmp_path / 'baseline.json'
  panel_path.write_text(json.dumps(panel)); baseline_path.write_text(json.dumps(baseline))
  config = dict(panel=str(panel_path), baseline=str(baseline_path), learning_rate=1e-5,
                updates_per_phase=2, publish_pool=False, max_rejected_phases=2,
                min_win_rates={'teacher': .75})
  events = []
  guard = StrengthGuard(config, tmp_path, lambda kind, **fields: events.append((kind, fields)))
  return guard, checkpoint, baseline, events


def write_candidate(guard, checkpoint, baseline, *, nsm, win):
  guard.evaluation_command()
  checkpoint['step'] = 2
  checkpoint['state']['policy']['weight'] += 1
  checkpoint['state']['policy_optimizer']['moment'] += 10
  latest = guard.expt / 'latest.pkl'
  latest.write_bytes(pickle.dumps(checkpoint))
  candidate = copy.deepcopy(baseline)
  candidate['candidate']['sha256'] = evaluation.file_digest(latest)
  for game in candidate['games']:
    game.update(nsm=nsm, win=win)
  guard.result_path.write_text(json.dumps(candidate))


def test_rejected_strength_restores_entire_checkpoint_and_bounds_retries(tmp_path):
  guard, checkpoint, baseline, events = setup_guard(tmp_path)
  original = (tmp_path / 'latest.pkl').read_bytes()
  write_candidate(guard, checkpoint, baseline, nsm=-4, win=0)
  assert guard.decide()
  assert (tmp_path / 'latest.pkl').read_bytes() == original
  assert (tmp_path / 'best.pkl').read_bytes() == original
  assert guard.state['learning_rate'] == 5e-6
  assert list((tmp_path / 'validation/rejected').glob('*.pkl'))
  write_candidate(guard, checkpoint, baseline, nsm=-4, win=0)
  assert not guard.decide()
  assert events[-1][0] == 'strength_checkpoint_rejected'


def test_acceptance_promotes_checkpoint_and_restart_discards_unvalidated_weights(tmp_path):
  guard, checkpoint, baseline, _ = setup_guard(tmp_path)
  write_candidate(guard, checkpoint, baseline, nsm=4, win=1)
  assert guard.decide()
  accepted = (tmp_path / 'latest.pkl').read_bytes()
  assert (tmp_path / 'best.pkl').read_bytes() == accepted
  assert guard.state['best_step'] == 2
  checkpoint['step'] = 3
  (tmp_path / 'latest.pkl').write_bytes(pickle.dumps(checkpoint))
  restarted = StrengthGuard(guard.config, tmp_path, lambda *args, **kwargs: None)
  assert (tmp_path / 'latest.pkl').read_bytes() == accepted
  assert restarted.state['accepted_step'] == 2
  assert list((tmp_path / 'validation/unvalidated').glob('*.pkl'))


def test_changed_checkpoint_and_unevaluated_start_are_rejected(tmp_path):
  guard, checkpoint, baseline, _ = setup_guard(tmp_path)
  write_candidate(guard, checkpoint, baseline, nsm=4, win=1)
  (tmp_path / 'latest.pkl').write_bytes(pickle.dumps(dict(checkpoint, step=99)))
  with pytest.raises(ValueError, match='changed during'):
    guard.decide()


def test_scheduled_restart_uses_frozen_best_and_preserves_last_decision(tmp_path):
  guard, checkpoint, baseline, events = setup_guard(tmp_path)
  write_candidate(guard, checkpoint, baseline, nsm=4, win=1)
  assert guard.decide()
  strongest = (tmp_path / 'best.pkl').read_bytes()
  write_candidate(guard, checkpoint, baseline, nsm=3.9, win=1)
  assert guard.decide()
  assert guard.state['last_check']['accepted']
  assert (tmp_path / 'latest.pkl').read_bytes() != strongest
  guard.config['restart_from_best_at_phase'] = 2
  restarted = StrengthGuard(guard.config, tmp_path, lambda k, **kw: events.append((k, kw)))
  assert (tmp_path / 'latest.pkl').read_bytes() == strongest
  assert Path(restarted.state['accepted_checkpoint']).read_bytes() == strongest
  assert restarted.state['last_check'] == guard.state['last_check']
  assert events[-1][0] == 'strength_restart_from_best'
  event_count = len(events)
  StrengthGuard(guard.config, tmp_path, lambda k, **kw: events.append((k, kw)))
  assert len(events) == event_count


def test_goal_snapshot_requires_an_accepted_candidate_and_stops_at_target(tmp_path):
  guard, checkpoint, baseline, _ = setup_guard(tmp_path)
  guard.config.update(target_opponent='teacher', target_nsm=4., stop_when_target_met=True)
  write_candidate(guard, checkpoint, baseline, nsm=4., win=0)
  assert guard.decide()
  assert not guard.finished
  assert not (tmp_path / 'target.pkl').exists()
  write_candidate(guard, checkpoint, baseline, nsm=4., win=1)
  assert guard.decide()
  assert guard.finished and guard.finished_reason == 'strength_target_reached'
  assert guard.state['target']['nsm'] == 4.
  assert guard.state['target']['confidence_95'] == [4., 4.]
  assert (tmp_path / 'target.pkl').read_bytes() == (tmp_path / 'latest.pkl').read_bytes()


def test_accepted_candidate_must_reach_both_goal_margins_at_once(tmp_path):
  guard, checkpoint, baseline, _ = setup_guard(tmp_path, include_reference=True)
  guard.config.update(target_opponent='teacher', target_nsm=4.,
                      additional_target_nsm={'reference': 4.}, stop_when_target_met=True)
  write_candidate(guard, checkpoint, baseline, nsm=4., win=1)
  candidate = json.loads(guard.result_path.read_text())
  for game in candidate['games']:
    if game['opponent'] == 'reference':
      game['nsm'] = 3.9
  guard.result_path.write_text(json.dumps(candidate))
  assert guard.decide() and guard.state['last_check']['accepted']
  assert not guard.finished and not (tmp_path / 'target.pkl').exists()
  write_candidate(guard, checkpoint, baseline, nsm=4., win=1)
  assert guard.decide() and guard.finished
  assert guard.state['target']['additional_nsm'] == {'reference': 4.}


def test_supervisor_restores_after_crash_then_evaluates_and_rolls_back_collapse(tmp_path):
  guard, checkpoint, baseline, _ = setup_guard(tmp_path)
  trainer = tmp_path / 'trainer.py'
  trainer.write_text('''
import pathlib,pickle,sys
root=pathlib.Path(sys.argv[1]); latest=root/'latest.pkl'; counter=root/'attempts'
n=int(counter.read_text())+1 if counter.exists() else 1; counter.write_text(str(n))
s=pickle.loads(latest.read_bytes()); s['step']+=2
s['state']['policy']['weight']+=n; s['state']['policy_optimizer']['moment']+=10*n
latest.write_bytes(pickle.dumps(s))
sys.exit(1 if n==1 else 0)
''')
  evaluator = tmp_path / 'evaluate.py'
  evaluator.write_text('''
import hashlib,json,pathlib,sys
latest,out,baseline=map(pathlib.Path,sys.argv[1:4]); n=int((latest.parent/'attempts').read_text())
r=json.loads(baseline.read_text()); r['candidate']['sha256']=hashlib.sha256(latest.read_bytes()).hexdigest()
for g in r['games']:g.update(nsm=4 if n==2 else -4,win=1 if n==2 else 0)
out.write_text(json.dumps(r))
''')
  strength = dict(guard.config, max_rejected_phases=1,
      evaluation_command=[sys.executable, str(evaluator), '{checkpoint}', '{out}', guard.config['baseline']])
  config = dict(cwd=str(ROOT), expt_dir=str(tmp_path),
      pid_file=str(tmp_path / 'trainer.pid'), log_file=str(tmp_path / 'trainer.log'),
      monitor_log=str(tmp_path / 'monitor.log'), command=[sys.executable, str(trainer), str(tmp_path)],
      env={'OPENBLAS_NUM_THREADS': '1'}, strength_validation=strength,
      defer_for_competing_workloads=False, max_restarts=1, restart_backoff_seconds=0)
  config_path = tmp_path / 'supervisor.json'
  config_path.write_text(json.dumps(config))
  result = subprocess.run([sys.executable, 'scripts/supervise_rl.py', '--config', str(config_path)],
      cwd=ROOT, text=True, capture_output=True, timeout=80)
  assert result.returncode == 1, result.stdout + result.stderr
  status = json.loads((tmp_path / 'monitor/supervisor_status.json').read_text())
  assert status['error'] == 'strength_rejection_limit'
  assert status['strength']['accepted_step'] == 2
  restored = pickle.loads((tmp_path / 'latest.pkl').read_bytes())
  assert restored['step'] == 2
  np.testing.assert_array_equal(restored['state']['policy']['weight'], [3.])
  np.testing.assert_array_equal(restored['state']['policy_optimizer']['moment'], [22.])
  assert (tmp_path / 'best.pkl').read_bytes() == (tmp_path / 'latest.pkl').read_bytes()
  assert (tmp_path / 'attempts').read_text() == '3'
