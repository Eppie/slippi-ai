"""Checkpoint acceptance for the process supervisor; never starts CUDA itself."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from check_rl_checkpoint import policy_digest, validate
from monitor_rl import atomic_json
from slippi_ai.jax.rl import evaluation
from slippi_ai.jax.rl.validation import assess


def copy_atomic(source, target):
  target = Path(target)
  target.parent.mkdir(parents=True, exist_ok=True)
  temporary = target.with_suffix(target.suffix + '.tmp')
  shutil.copy2(source, temporary)
  os.replace(temporary, target)


class StrengthGuard:
  def __init__(self, config, expt, event):
    self.config, self.expt, self.event = config, expt, event
    self.directory = expt / 'validation'
    self.directory.mkdir(exist_ok=True)
    self.path = self.directory / 'state.json'
    self.baseline = json.loads(Path(config['baseline']).read_text())
    panel = json.loads(Path(config['panel']).read_text())
    for opponent, minimum in config.get('additional_target_nsm', {}).items():
      if (not math.isfinite(minimum) or
          opponent not in {item['id'] for item in panel['opponents']} or
          'target_opponent' not in config):
        raise ValueError(f'Invalid additional NSM target for {opponent}')
    if (panel['panel_id'] != evaluation.panel_digest(panel) or
        self.baseline['panel_id'] != panel['panel_id'] or
        {g['case_id'] for g in self.baseline['games']} != {c['case_id'] for c in panel['cases']}):
      raise ValueError('Strength baseline does not match the complete fixed panel')
    self.criteria = {key: config[key] for key in (
        'max_nsm_regression', 'max_opponent_nsm_regression', 'min_win_rates') if key in config}
    if not assess(self.baseline, self.baseline, **self.criteria)['accepted']:
      raise ValueError('The starting policy fails the required playing-strength floors')
    latest = expt / 'latest.pkl'
    if self.path.exists():
      self.state = json.loads(self.path.read_text())
      if self.state['panel_id'] != panel['panel_id']:
        raise ValueError('Cannot change a running experiment validation panel')
      validate(self.state['accepted_checkpoint'])
      # An interrupted phase has never passed its strength evaluation. Keep
      # it for diagnosis, then resume from the last accepted full Adam state.
      self.restore_unvalidated('supervisor_restart')
    else:
      source = Path(self.baseline['candidate']['path'])
      if evaluation.file_digest(source) != self.baseline['candidate']['sha256']:
        raise ValueError('The evaluated baseline checkpoint has changed')
      if policy_digest(source) != policy_digest(latest):
        raise ValueError('Initial model weights differ from the evaluated baseline')
      details = validate(latest)
      accepted = self.directory / 'accepted' / f"initial_step{details['step']}.pkl"
      copy_atomic(latest, accepted)
      copy_atomic(latest, expt / 'best.pkl')
      self.state = dict(panel_id=panel['panel_id'], phase=0, rejected=0,
          accepted_step=details['step'], accepted_checkpoint=str(accepted),
          best_step=details['step'], best_result=config['baseline'],
          learning_rate=config['learning_rate'])
      atomic_json(self.path, self.state)
    self.best = json.loads(Path(self.state['best_result']).read_text())
    if (self.state['phase'] == config.get('restart_from_best_at_phase')
        and not self.state.get('target')):
      # A new training trial can branch from a stronger accepted checkpoint
      # after a scheduled phase. Keep the last phase's decision and result.
      expected = self.best['candidate']['sha256']
      if evaluation.file_digest(self.state['accepted_checkpoint']) != expected:
        step = self.state['best_step']
        prefix = ('initial' if self.state['best_result'] == config['baseline']
                  else Path(self.state['best_result']).stem)
        source = self.directory / 'accepted' / f'{prefix}_step{step}.pkl'
        if not source.exists():
          copy_atomic(expt / 'best.pkl', source)
        if evaluation.file_digest(source) != expected:
          raise ValueError('Best training checkpoint differs from its evaluation')
        previous = self.state['accepted_checkpoint']
        self.state.update(accepted_checkpoint=str(source), accepted_step=step, rejected=0)
        atomic_json(self.path, self.state)
        copy_atomic(source, latest)
        self.event('strength_restart_from_best', phase=self.state['phase'], previous=previous,
                   checkpoint=str(source), sha256=expected)

  @property
  def finished(self):
    if self.config.get('stop_when_target_met') and self.state.get('target'):
      return True
    maximum = self.config.get('max_phases', 0)
    return bool(maximum and self.state['phase'] >= maximum)

  @property
  def finished_reason(self):
    return 'strength_target_reached' if self.state.get('target') else 'validated_phase_limit'

  def training_flags(self):
    return [f"--config.runtime.max_step={self.config['updates_per_phase']}",
            f"--config.learner.learning_rate={self.state['learning_rate']}"]

  def restore_unvalidated(self, reason):
    latest = self.expt / 'latest.pkl'
    accepted = self.state['accepted_checkpoint']
    if latest.exists() and evaluation.file_digest(latest) == evaluation.file_digest(accepted):
      return
    saved = self.directory / 'unvalidated' / f'{time.time_ns()}.pkl'
    if latest.exists():
      copy_atomic(latest, saved)
    copy_atomic(accepted, latest)
    self.event('unvalidated_checkpoint_restored', reason=reason, preserved=str(saved),
               accepted_step=self.state['accepted_step'])
    for old in sorted(saved.parent.glob('*.pkl'), reverse=True)[4:]:
      old.unlink()

  def evaluation_command(self):
    self.state['phase'] += 1
    atomic_json(self.path, self.state)
    self.result_path = self.directory / f"phase{self.state['phase']:05d}.json"
    command = self.config.get('evaluation_command', [sys.executable, '-u',
        'scripts/rl_eval.py', 'evaluate', '--panel', '{panel}', '--checkpoint',
        '{checkpoint}', '--out', '{out}', '--name', 'Hax', '--character', 'FOX'])
    values = dict(panel=self.config['panel'], checkpoint=str(self.expt / 'latest.pkl'),
                  out=str(self.result_path))
    return [arg.format(**values) for arg in command]

  def decide(self):
    latest = self.expt / 'latest.pkl'
    details = validate(latest)
    candidate = json.loads(self.result_path.read_text())
    if candidate['candidate']['sha256'] != evaluation.file_digest(latest):
      raise ValueError('Checkpoint changed during its strength evaluation')
    outcome = assess(self.baseline, candidate, **self.criteria)
    best_comparison = assess(self.best, candidate, **self.criteria)
    outcome['best_comparison'] = best_comparison['comparison']
    outcome['accepted'] &= best_comparison['accepted']
    outcome['reasons'] += ['best:' + r for r in best_comparison['reasons']]
    outcome.update(step=details['step'], phase=self.state['phase'],
                   result=str(self.result_path))
    self.state['last_check'] = outcome
    atomic_json(self.result_path.with_suffix('.decision.json'), outcome)
    if outcome['accepted']:
      accepted = self.directory / 'accepted' / f"phase{self.state['phase']:05d}_step{details['step']}.pkl"
      copy_atomic(latest, accepted)
      self.state.update(accepted_checkpoint=str(accepted), accepted_step=details['step'], rejected=0)
      if best_comparison['comparison']['delta_nsm'] > 0:
        copy_atomic(latest, self.expt / 'best.pkl')
        self.state.update(best_step=details['step'], best_result=str(self.result_path))
        self.best = candidate
      target_opponent = self.config.get('target_opponent')
      if target_opponent is not None:
        target_score = outcome['by_opponent'][target_opponent]
        additional = {name: outcome['by_opponent'][name]['nsm']
                      for name in self.config.get('additional_target_nsm', {})}
        if (target_score['nsm'] >= self.config['target_nsm'] and
            all(score >= self.config['additional_target_nsm'][name]
                for name, score in additional.items())):
          target_path = self.expt / 'target.pkl'
          copy_atomic(latest, target_path)
          self.state['target'] = dict(opponent=target_opponent, nsm=target_score['nsm'],
              confidence_95=target_score['nsm_confidence_95'], step=details['step'],
              checkpoint=str(target_path), result=str(self.result_path),
              additional_nsm=additional)
          self.event('strength_target_reached', **self.state['target'])
      atomic_json(self.path, self.state)
      if self.config.get('publish_pool', True):
        # The helper's CPU-only environment also covers enum imports needed
        # to unpickle configs; it cannot allocate the training GPU.
        subprocess.run([sys.executable, 'scripts/archive_validated_rl.py', str(latest)],
            check=True, timeout=120,
            env=dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1'))
      keep = self.config.get('keep_accepted', 24)
      files = sorted((self.directory / 'accepted').glob('phase*.pkl'), reverse=True)
      for old in files[keep:]:
        if str(old) != self.state['accepted_checkpoint']:
          old.unlink()
      self.event('strength_checkpoint_accepted', **outcome)
      return True
    rejected = self.directory / 'rejected' / f"phase{self.state['phase']:05d}_step{details['step']}.pkl"
    copy_atomic(latest, rejected)
    copy_atomic(self.state['accepted_checkpoint'], latest)
    self.state['rejected'] += 1
    self.state['learning_rate'] *= .5
    atomic_json(self.path, self.state)
    self.event('strength_checkpoint_rejected', **outcome,
               restored_step=self.state['accepted_step'], next_learning_rate=self.state['learning_rate'])
    rejected_files = sorted((self.directory / 'rejected').glob('phase*.pkl'), reverse=True)
    for old in rejected_files[self.config.get('keep_rejected', 8):]:
      old.unlink()
    return (self.state['rejected'] < self.config.get('max_rejected_phases', 3) and
            self.state['learning_rate'] >= self.config.get('min_learning_rate', 1e-7))
