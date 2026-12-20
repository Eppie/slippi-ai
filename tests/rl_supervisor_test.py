import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def setup(tmp_path, program, max_restarts=3):
  checkpoint = dict(step=42, state={key: {'weight': np.zeros(2)} for key in (
      'policy', 'policy_optimizer', 'value_function', 'value_optimizer')})
  (tmp_path / 'latest.pkl').write_bytes(pickle.dumps(checkpoint))
  config = dict(cwd=str(ROOT), expt_dir=str(tmp_path),
                pid_file=str(tmp_path / 'trainer.pid'), log_file=str(tmp_path / 'trainer.log'),
                monitor_log=str(tmp_path / 'monitor.log'),
                command=[sys.executable, '-c', program, str(tmp_path)],
                max_restarts=max_restarts, retry_window_seconds=3600,
                restart_backoff_seconds=0, env={'OPENBLAS_NUM_THREADS': '1'})
  path = tmp_path / 'supervisor.json'
  path.write_text(json.dumps(config))
  return [sys.executable, str(ROOT / 'scripts/supervise_rl.py'), '--config', str(path)]


def test_supervisor_restarts_crash_then_respects_clean_completion(tmp_path):
  program = '''
import pathlib,sys
p=pathlib.Path(sys.argv[1])/'attempts'
n=int(p.read_text())+1 if p.exists() else 1
p.write_text(str(n))
sys.exit(1 if n==1 else 0)
'''
  result = subprocess.run(setup(tmp_path, program), cwd=ROOT, capture_output=True, text=True, timeout=45)
  assert result.returncode == 0, result.stdout + result.stderr
  assert (tmp_path / 'attempts').read_text() == '2'
  status = json.loads((tmp_path / 'monitor/supervisor_status.json').read_text())
  assert status['health'] == 'completed'
  assert status['restarts_in_window'] == 1


def test_supervisor_bounds_restarts_for_persistent_failure(tmp_path):
  result = subprocess.run(setup(tmp_path, 'import sys; sys.exit(1)', max_restarts=1),
                          cwd=ROOT, capture_output=True, text=True, timeout=45)
  assert result.returncode == 1
  status = json.loads((tmp_path / 'monitor/supervisor_status.json').read_text())
  assert status['health'] == 'failed'
  assert status['error'] == 'restart_limit_reached'
  assert status['restarts_in_window'] == 1


def test_supervisor_honors_user_stop_without_restarting(tmp_path):
  program = '''
import pathlib,signal,sys,time
signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
(pathlib.Path(sys.argv[1])/'ready').write_text('ready')
while True:time.sleep(.05)
'''
  process = subprocess.Popen(setup(tmp_path, program), cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  try:
    until = time.monotonic() + 15
    while not (tmp_path / 'ready').exists() and time.monotonic() < until:
      time.sleep(.05)
    assert (tmp_path / 'ready').exists()
    process.send_signal(signal.SIGTERM)
    output, _ = process.communicate(timeout=40)
    assert process.returncode == 0, output
    status = json.loads((tmp_path / 'monitor/supervisor_status.json').read_text())
    assert status['health'] == 'stopped'
    assert status['restarts_in_window'] == 0
  finally:
    if process.poll() is None:
      process.kill()
      process.wait()


def test_supervisor_restarts_monitor_and_respects_paused_trainer(tmp_path):
  program = '''
import pathlib,signal,sys,time
signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
(pathlib.Path(sys.argv[1])/'ready').write_text('ready')
while True:time.sleep(.05)
'''
  process = subprocess.Popen(setup(tmp_path, program), cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  status_path = tmp_path / 'monitor/supervisor_status.json'
  def wait_for(predicate):
    until = time.monotonic() + 15
    while time.monotonic() < until:
      if status_path.exists():
        status = json.loads(status_path.read_text())
        if predicate(status):
          return status
      time.sleep(.05)
    raise AssertionError('Supervisor did not reach expected state')
  try:
    status = wait_for(lambda s: s['health'] == 'running' and (tmp_path / 'ready').exists())
    previous_monitor = status['monitor_pid']
    os.kill(previous_monitor, signal.SIGKILL)
    status = wait_for(lambda s: s['health'] == 'running' and s['monitor_pid'] != previous_monitor)
    os.kill(status['trainer_pid'], signal.SIGSTOP)
    wait_for(lambda s: s['health'] == 'paused')
    # A stop request also resumes a paused child long enough for it to save
    # and exit cleanly, rather than waiting 120 seconds and killing it.
    process.send_signal(signal.SIGTERM)
    output, _ = process.communicate(timeout=40)
    assert process.returncode == 0, output
    assert json.loads(status_path.read_text())['restarts_in_window'] == 0
  finally:
    if process.poll() is None:
      process.kill()
      process.wait()


def test_supervisor_recovers_finite_backup_instead_of_starting_bad_state(tmp_path):
  command = setup(tmp_path, 'pass')
  latest = tmp_path / 'latest.pkl'
  valid = latest.read_bytes()
  damaged = pickle.loads(valid)
  damaged['state']['policy']['weight'][:] = np.nan
  latest.write_bytes(pickle.dumps(damaged))
  recovery = tmp_path / 'recovery'
  recovery.mkdir()
  (recovery / 'checkpoint_20261117T000000Z.pkl').write_bytes(valid)
  result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=45)
  assert result.returncode == 0, result.stdout + result.stderr
  assert np.isfinite(pickle.loads(latest.read_bytes())['state']['policy']['weight']).all()
  assert list((tmp_path / 'incidents').glob('invalid_latest_*.pkl'))
