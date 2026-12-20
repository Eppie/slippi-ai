"""A metadata command or timeout wrapper must not preempt real training."""

import os
import json
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import monitor_rl


def test_competition_detection_counts_workers_and_excludes_metadata_commands(tmp_path, monkeypatch):
  commands = [
      ['python', 'scripts/run_evaluator.py'],
      ['timeout', '1500', 'python', 'scripts/run_evaluator.py'],
      ['python', 'scripts/rl_eval.py', 'create-panel'],
      ['python', 'scripts/rl_eval.py', 'evaluate'],
      ['cat', 'scripts/run_evaluator.py'],
      ['python', 'scripts/rl_eval.py', 'compare'],
  ]
  for i, command in enumerate(commands, 1000):
    directory = tmp_path / str(i)
    directory.mkdir()
    (directory / 'cmdline').write_bytes(('\0'.join(command) + '\0').encode())
  monkeypatch.setattr(monitor_rl, 'Path', lambda path: tmp_path if path == '/proc' else Path(path))
  assert sorted(monitor_rl.competing_workloads(-1), key=lambda r: r['pid']) == [
      dict(pid=1000, script='run_evaluator.py'), dict(pid=1003, script='rl_eval.py')]
  assert monitor_rl.competing_workloads(1000) == [dict(pid=1003, script='rl_eval.py')]


def test_monitor_uses_the_configured_kl_limit(tmp_path):
  sleeper = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
  try:
    pid_file, log_file = tmp_path / 'trainer.pid', tmp_path / 'trainer.log'
    pid_file.write_text(str(sleeper.pid))
    log_file.write_text('Step: 1\nactor_kl: mean=0.00024 max=0.01\n')
    completed = subprocess.run([sys.executable, str(ROOT / 'scripts/monitor_rl.py'),
        '--pid-file', str(pid_file), '--expt-dir', str(tmp_path), '--log', str(log_file),
        '--kl-limit', '.0003', '--once'], capture_output=True, text=True, timeout=15)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    status = json.loads((tmp_path / 'monitor/status.json').read_text())
    assert status['actor_kl_limit'] == .0003
    assert 'mean_actor_kl_near_limit' in status['warnings']
  finally:
    sleeper.terminate()
    sleeper.wait(timeout=5)
