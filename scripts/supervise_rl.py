#!/usr/bin/env python
"""Own an RL trainer, validate recovery state, and bound automatic retries.

The command/environment live in a JSON config, without shell evaluation.
Clean stops are respected. Crashes and detected stalls can restart from the
last finite checkpoint; repeated failures stop after the configured limit.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from monitor_rl import atomic_json, competing_workloads, process_identity, process_state, read_json, tail


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--config', type=Path, required=True)
  args = parser.parse_args()
  config = json.loads(args.config.read_text())
  root = Path(config['cwd']).resolve()
  os.chdir(root)
  expt = Path(config['expt_dir'])
  out = expt / 'monitor'
  out.mkdir(parents=True, exist_ok=True)
  supervisor_pid = out / 'supervisor.pid'
  if supervisor_pid.exists() and process_identity(int(supervisor_pid.read_text())) is not None:
    parser.error('A supervisor is already running for this experiment')
  pid_file, log_file = Path(config['pid_file']), Path(config['log_file'])
  if pid_file.exists() and process_identity(int(pid_file.read_text())) is not None:
    parser.error('The trainer is already running')
  supervisor_pid.write_text(str(os.getpid()) + '\n')
  retry_path = out / 'supervisor_retries.json'
  retries = read_json(retry_path, [])
  max_restarts = config.get('max_restarts', 3)
  retry_window = config.get('retry_window_seconds', 3600)
  stop_requested = False
  strength = None

  def stop(signum, frame):
    nonlocal stop_requested
    stop_requested = True
  signal.signal(signal.SIGTERM, stop)
  signal.signal(signal.SIGINT, stop)

  def event(kind, **fields):
    item = dict(time=time.time(), event=kind, supervisor_pid=os.getpid(), **fields)
    with (out / 'supervisor_events.jsonl').open('a') as stream:
      stream.write(json.dumps(item) + '\n')
    print(json.dumps(item), flush=True)

  def status(health, **fields):
    if strength is not None:
      fields['strength'] = {key: strength.state[key] for key in
          ('phase', 'accepted_step', 'best_step', 'learning_rate', 'rejected')}
      fields['strength']['last_check'] = strength.state.get('last_check')
      fields['strength']['target'] = strength.state.get('target')
    atomic_json(out / 'supervisor_status.json', dict(
        time=time.time(), supervisor_pid=os.getpid(), health=health,
        restarts_in_window=len(retries), **fields))

  def validate_latest():
    latest = expt / 'latest.pkl'
    candidates = [latest] + sorted((expt / 'recovery').glob('checkpoint_*.pkl'), reverse=True)
    for path in candidates:
      result = subprocess.run([sys.executable, 'scripts/check_rl_checkpoint.py', str(path)],
                              capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
      if result.returncode:
        event('checkpoint_rejected', path=str(path), error=result.stderr[-1500:])
        continue
      details = json.loads(result.stdout)
      if path != latest:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        incidents = expt / 'incidents'
        incidents.mkdir(exist_ok=True)
        if latest.exists():
          shutil.copy2(latest, incidents / f'invalid_latest_{stamp}.pkl')
        temporary = latest.with_suffix('.restore.tmp')
        shutil.copy2(path, temporary)
        os.replace(temporary, latest)
        event('checkpoint_recovered', source=str(path), step=details['step'])
      event('checkpoint_validated', **details)
      return details
    raise RuntimeError('No finite model/optimizer recovery checkpoint is available')

  if config.get('strength_validation'):
    from rl_strength_guard import StrengthGuard
    try:
      strength = StrengthGuard(config['strength_validation'], expt, event)
    except Exception as exc:
      status('failed', error=f'strength_initialization: {exc}')
      event('strength_initialization_failed', error=str(exc))
      return 1

  event('supervisor_started', max_restarts=max_restarts, retry_window_seconds=retry_window)
  generation = 0
  while not stop_requested:
    if strength is not None and strength.finished:
      status('completed', reason=strength.finished_reason)
      return 0
    defer_competitors = config.get('defer_for_competing_workloads', strength is not None)
    while defer_competitors and not stop_requested:
      competitors = competing_workloads(os.getpid())
      if not competitors:
        break
      status('waiting_for_other_workloads', competing_workloads=competitors)
      time.sleep(2)
    if stop_requested:
      break
    try:
      recovery = validate_latest()
    except Exception as exc:
      status('failed', error=str(exc))
      event('recovery_failed', error=str(exc))
      return 1
    if stop_requested:
      break
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_offset = log_file.stat().st_size if log_file.exists() else 0
    env = dict(os.environ, **config.get('env', {}))
    command = config['command'] + (strength.training_flags() if strength else [])
    with log_file.open('a') as stream:
      trainer = subprocess.Popen(command, cwd=root, env=env,
                                 stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(trainer.pid) + '\n')
    generation += 1
    event('trainer_started', trainer_pid=trainer.pid, generation=generation,
          checkpoint_step=recovery['step'])
    monitor_args = [sys.executable, '-u', 'scripts/monitor_rl.py',
        '--pid-file', str(pid_file), '--expt-dir', str(expt), '--log', str(log_file),
        '--log-offset', str(log_offset)]
    kl_flag = '--config.learner.ppo.max_mean_actor_kl='
    monitor_kl_limit = next((arg.split('=', 1)[1] for arg in reversed(command)
                            if arg.startswith(kl_flag)), '.001')
    monitor_args += ['--kl-limit', monitor_kl_limit]
    def spawn_monitor():
      with Path(config['monitor_log']).open('a') as stream:
        return subprocess.Popen(monitor_args, cwd=root, env=env,
                                stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT)
    monitor = spawn_monitor()
    monitor_restarts = 0
    stalled = False
    preempted = False
    shutdown_started = None
    while trainer.poll() is None:
      paused = process_state(trainer.pid) in ('T', 't')
      if monitor.poll() is not None and not stop_requested:
        if monitor_restarts < 3:
          monitor = spawn_monitor()
          monitor_restarts += 1
          event('monitor_restarted', trainer_pid=trainer.pid, monitor_pid=monitor.pid)
        else:
          event('monitor_restart_limit_reached', trainer_pid=trainer.pid)
          stalled = True
      observed = read_json(out / 'status.json', {})
      if (defer_competitors and not paused and observed.get('trainer_pid') == trainer.pid and
          observed.get('competing_workloads')):
        preempted = True
      if (not paused and observed.get('trainer_pid') == trainer.pid and
          'no_logged_progress_for_180s' in observed.get('warnings', []) and
          not observed.get('performance_contaminated')):
        stalled = True
      if (stop_requested or stalled or preempted) and shutdown_started is None:
        event('trainer_stop_requested', reason='user_stop' if stop_requested else
              'competing_workloads' if preempted else 'stalled',
              trainer_pid=trainer.pid)
        if paused:
          trainer.send_signal(signal.SIGCONT)
        trainer.send_signal(signal.SIGTERM)
        shutdown_started = time.monotonic()
      shutdown_grace = 30 if preempted else 120
      if shutdown_started is not None and time.monotonic() - shutdown_started > shutdown_grace:
        os.killpg(trainer.pid, signal.SIGKILL)
      status('stopping' if shutdown_started is not None else 'paused' if paused else 'running',
             trainer_pid=trainer.pid, monitor_pid=monitor.pid,
             generation=generation, checkpoint_step=recovery['step'])
      time.sleep(2)
    code = trainer.wait()
    event('trainer_exited', trainer_pid=trainer.pid, returncode=code, stalled=stalled)
    try:
      monitor.wait(timeout=25)
    except subprocess.TimeoutExpired:
      monitor.terminate()
      monitor.wait(timeout=10)
    if preempted and not stop_requested:
      if strength is not None:
        strength.restore_unvalidated('competing_workloads')
      event('training_deferred_for_other_workloads', generation=generation)
      continue
    if strength is not None and code == 0 and not stalled and not stop_requested:
      while defer_competitors and not stop_requested:
        competitors = competing_workloads(os.getpid())
        if not competitors:
          break
        status('waiting_for_other_workloads', next_phase='evaluation',
               competing_workloads=competitors)
        time.sleep(2)
      if stop_requested:
        strength.restore_unvalidated('validation_not_started')
        status('stopped', reason='validation_interrupted')
        return 0
      command = strength.evaluation_command()
      evaluation_log = strength.result_path.with_suffix('.log')
      event('strength_evaluation_started', phase=strength.state['phase'], log=str(evaluation_log))
      evaluation_env = dict(env, XLA_PYTHON_CLIENT_MEM_FRACTION=str(
          config['strength_validation'].get('evaluation_memory_fraction', .2)))
      with evaluation_log.open('w') as stream:
        evaluator = subprocess.Popen(command, cwd=root, env=evaluation_env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
      evaluation_stop = None
      evaluation_started = time.monotonic()
      timed_out = False
      while evaluator.poll() is None:
        if time.monotonic() - evaluation_started > config['strength_validation'].get('evaluation_timeout_seconds', 900):
          timed_out = True
        if (stop_requested or timed_out) and evaluation_stop is None:
          evaluator.terminate()
          evaluation_stop = time.monotonic()
        if evaluation_stop is not None and time.monotonic() - evaluation_stop > 30:
          os.killpg(evaluator.pid, signal.SIGKILL)
        status('stopping' if stop_requested else 'evaluating', evaluator_pid=evaluator.pid,
               generation=generation)
        time.sleep(2)
      if evaluation_stop is not None:
        try:
          os.killpg(evaluator.pid, signal.SIGTERM)
        except ProcessLookupError:
          pass
      if stop_requested:
        strength.restore_unvalidated('evaluation_interrupted')
        status('stopped', reason='validation_interrupted')
        return 0
      try:
        if evaluator.returncode or timed_out:
          raise RuntimeError(f'Evaluator failed with code {evaluator.returncode}, timeout={timed_out}')
        proceed = strength.decide()
      except Exception as exc:
        strength.restore_unvalidated('evaluation_failed')
        status('failed', error=f'strength_validation: {exc}')
        event('strength_validation_failed', error=str(exc), log=str(evaluation_log))
        return 1
      if not proceed:
        status('failed', error='strength_rejection_limit', generation=generation)
        return 1
      continue
    if stop_requested or (code == 0 and not stalled):
      if strength is not None and stop_requested:
        strength.restore_unvalidated('intentional_stop')
      status('stopped' if stop_requested else 'completed', trainer_pid=trainer.pid,
             returncode=code, generation=generation)
      return 0
    if strength is not None:
      strength.restore_unvalidated('trainer_failed')
    retries = [stamp for stamp in retries if time.time() - stamp < retry_window]
    if len(retries) >= max_restarts:
      status('failed', error='restart_limit_reached', trainer_pid=trainer.pid, returncode=code)
      event('restart_limit_reached', returncode=code, log_tail=tail(log_file)[-3000:])
      return 1
    retries.append(time.time())
    atomic_json(retry_path, retries)
    delay = config.get('restart_backoff_seconds', 30)
    event('restart_scheduled', delay_seconds=delay, returncode=code)
    until = time.monotonic() + delay
    while time.monotonic() < until and not stop_requested:
      time.sleep(min(1, max(0, until - time.monotonic())))
  status('stopped')
  return 0


if __name__ == '__main__':
  sys.exit(main())
