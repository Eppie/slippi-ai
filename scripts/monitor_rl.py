#!/usr/bin/env python
"""Local RL monitoring, telemetry and bounded hourly recovery checkpoints.

Does not restart the trainer or change its settings. Performance samples are
marked when another known training/evaluation workload is present.
"""

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def read_json(path, default=None):
  try:
    return json.loads(path.read_text())
  except (OSError, ValueError):
    return default


def tail(path, size=65536, start=0):
  try:
    with path.open('rb') as stream:
      stream.seek(max(start, path.stat().st_size - size))
      return stream.read().decode(errors='replace')
  except OSError:
    return ''


def process_identity(pid):
  try:
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return None if fields[0] == 'Z' else fields[19]
  except (OSError, IndexError):
    return None


def process_state(pid):
  try:
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
  except (OSError, IndexError):
    return None


def cpu_times():
  fields = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
  return sum(fields), fields[3] + fields[4]


def gpu_sample():
  names = ('power_w', 'instant_power_w', 'sm_clock_mhz', 'memory_mib',
           'temperature_c', 'utilization_percent')
  try:
    result = subprocess.run([
        'nvidia-smi', '--query-gpu=power.draw.average,power.draw.instant,'
        'clocks.current.sm,memory.used,temperature.gpu,utilization.gpu',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
  except (OSError, subprocess.TimeoutExpired) as exc:
    return dict(error=str(exc))
  if result.returncode:
    return dict(error=result.stderr.strip())
  try:
    return dict(zip(names, map(float, result.stdout.splitlines()[0].split(','))))
  except (ValueError, IndexError):
    return dict(error=result.stdout.strip())


def competing_workloads(trainer_pid):
  scripts = {'launch_rl.py', 'run_evaluator.py', 'rl_eval.py', 'fixed_eval.py',
             'sim_eval.py', 'sim_replay.py', 'eval_two.py', 'benchmark_eval_two.py',
             'benchmark_rl.py', 'imitation_tx_like.py'}
  found = []
  for entry in Path('/proc').iterdir():
    if not entry.name.isdigit() or int(entry.name) in (trainer_pid, os.getpid()):
      continue
    try:
      args = (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0')
      if not args or not Path(args[0]).name.startswith(('python', 'pypy')):
        continue  # Reading a script, or its timeout wrapper, is not a workload.
      matched = next((Path(arg).name for arg in args if Path(arg).name in scripts), None)
      if matched == 'rl_eval.py':
        index = next(i for i, arg in enumerate(args) if Path(arg).name == matched)
        if args[index + 1:index + 2] != ['evaluate']:
          continue  # Panel creation/comparison never initializes the GPU.
      if matched:
        found.append(dict(pid=int(entry.name), script=matched))
    except OSError:
      pass
  return found


def atomic_json(path, data):
  tmp = path.with_suffix('.tmp')
  tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
  os.replace(tmp, path)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--pid-file', type=Path, required=True)
  parser.add_argument('--expt-dir', type=Path, required=True)
  parser.add_argument('--log', type=Path, required=True)
  parser.add_argument('--log-offset', type=int, default=0)
  parser.add_argument('--interval', type=float, default=10)
  parser.add_argument('--save-interval', type=float, default=300)
  parser.add_argument('--recovery-interval', type=float, default=3600)
  parser.add_argument('--keep-recovery', type=int, default=8)
  parser.add_argument('--kl-limit', type=float, default=.001)
  parser.add_argument('--once', action='store_true')
  args = parser.parse_args()
  if (args.interval <= 0 or args.save_interval <= 0 or
      args.recovery_interval <= 0 or args.keep_recovery <= 0 or args.kl_limit <= 0):
    parser.error('Intervals must be positive')
  pid = int(args.pid_file.read_text())
  identity = process_identity(pid)
  if identity is None:
    parser.error(f'Trainer PID {pid} is not running')
  out = args.expt_dir / 'monitor'
  out.mkdir(parents=True, exist_ok=True)
  pid_path = out / 'monitor.pid'
  if pid_path.exists():
    old_pid = int(pid_path.read_text())
    if process_identity(old_pid) is not None:
      parser.error(f'Monitor already running as PID {old_pid}')
  pid_path.write_text(str(os.getpid()) + '\n')
  started = last_progress = time.time()
  previous_cpu = cpu_times()
  last_step = first_step = None
  previous_active = previous_pending = None
  known_history = set()
  previous_alerts = set()
  was_paused = False
  seen_rejections = set()
  recent_rejections = []
  checkpoint = args.expt_dir / 'latest.pkl'
  recovery_dir = args.expt_dir / 'recovery'
  recovery_dir.mkdir(exist_ok=True)
  last_recovery = max((p.stat().st_mtime for p in recovery_dir.glob('checkpoint_*.pkl')), default=0.)
  last_checkpoint_mtime = None

  def event(kind, **data):
    record = dict(time=time.time(), event=kind, trainer_pid=pid, **data)
    with (out / 'events.jsonl').open('a') as stream:
      stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)

  event('monitor_started', monitor_pid=os.getpid())
  while True:
    now = time.time()
    text = tail(args.log, start=args.log_offset)
    paused = process_state(pid) in ('T', 't')
    if was_paused and not paused:
      last_progress = now
    was_paused = paused
    for rejection in re.findall(r'^.*Rejected PPO update:.*$', text, re.MULTILINE):
      if rejection not in seen_rejections:
        seen_rejections.add(rejection)
        recent_rejections.append(now)
        event('ppo_update_rejected', detail=rejection)
    recent_rejections = [stamp for stamp in recent_rejections if now - stamp < 300]
    steps = re.findall(r'^Step:\s+(\d+)', text, re.MULTILINE)
    step = int(steps[-1]) if steps else None
    if step is not None and step != last_step:
      last_step, last_progress = step, now
      if first_step is None:
        first_step = int(steps[0])
    fps = re.findall(r"'fps': '([\d.]+)'", text)
    kls = re.findall(r'actor_kl: mean=(\S+) max=(\S+)', text)
    kl_value = float(kls[-1][0]) if kls else None
    current_cpu = cpu_times()
    total, idle = current_cpu[0] - previous_cpu[0], current_cpu[1] - previous_cpu[1]
    previous_cpu = current_cpu
    active = read_json(args.expt_dir / 'opponents/active.json', {})
    manifest = read_json(args.expt_dir / 'opponents/manifest.json', {})
    ids = [entry['id'] for entry in active.get('active', [])]
    if ids and ids != previous_active:
      event('pool_initialized' if previous_active is None else 'pool_rotation', active=ids)
      previous_active = ids
    pending = active.get('pending_id')
    if pending and pending != previous_pending:
      event('pool_refresh_pending', retiring=active.get('retiring_id'), replacement=pending)
    previous_pending = pending
    history = [entry for entry in manifest.get('entries', []) if entry['kind'] == 'history']
    for entry in history:
      if entry['id'] not in known_history:
        event('history_checkpoint_available', id=entry['id'], step=entry['step'])
        known_history.add(entry['id'])
    try:
      stat = checkpoint.stat()
      checkpoint_info = dict(bytes=stat.st_size, mtime=stat.st_mtime,
                             age_s=now - max(started, stat.st_mtime))
      if stat.st_mtime != last_checkpoint_mtime:
        event('checkpoint_observed', **checkpoint_info)
        last_checkpoint_mtime = stat.st_mtime
        if stat.st_mtime - last_recovery >= args.recovery_interval:
          stamp = datetime.datetime.fromtimestamp(stat.st_mtime, datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
          destination = recovery_dir / f'checkpoint_{stamp}.pkl'
          temporary = destination.with_suffix('.tmp')
          # The trainer replaces latest.pkl atomically, so one opened source
          # inode cannot combine two successive checkpoints.
          shutil.copy2(checkpoint, temporary)
          os.replace(temporary, destination)
          last_recovery = stat.st_mtime
          for old in sorted(recovery_dir.glob('checkpoint_*.pkl'))[:-args.keep_recovery]:
            old.unlink()
          event('recovery_checkpoint', path=str(destination), bytes=destination.stat().st_size)
    except OSError:
      checkpoint_info = dict(age_s=now - started, missing=True)
    competitors = competing_workloads(pid)
    gpu = gpu_sample()
    alive = process_identity(pid) == identity
    warnings = []
    if not paused and now - started > 300 and now - last_progress > 180:
      warnings.append('no_logged_progress_for_180s')
    if len(recent_rejections) >= 5:
      warnings.append('frequent_policy_update_rejections')
    if checkpoint_info['age_s'] > 2 * args.save_interval + 60:
      warnings.append('checkpoint_overdue')
    if kl_value is not None and not math.isfinite(kl_value):
      warnings.append('nonfinite_actor_kl')
    elif kl_value is not None and kl_value >= .75 * args.kl_limit:
      warnings.append('mean_actor_kl_near_limit')
    if gpu.get('memory_mib', 0) > 23500:
      warnings.append('gpu_memory_near_wsl_paging_range')
    if not alive:
      warnings.append('trainer_exited')
    for warning in set(warnings) - previous_alerts:
      event('alert', reason=warning, step=step)
    previous_alerts = set(warnings)
    record = dict(time=now, trainer_pid=pid, monitor_pid=os.getpid(), alive=alive, paused=paused,
                  rejected_updates_observed=len(seen_rejections),
                  logged_step=step, learner_fps=float(fps[-1]) if fps else None,
                  mean_actor_kl=kl_value if kl_value is not None and math.isfinite(kl_value) else None,
                  actor_kl_limit=args.kl_limit,
                  cpu_busy_percent=100 * (1 - idle / max(1, total)), gpu=gpu,
                  checkpoint=checkpoint_info, pool=active,
                  history_policies=len(history),
                  completed_pool_games=sum(r['games'] for r in manifest.get('results', {}).values()),
                  competing_workloads=competitors, performance_contaminated=bool(competitors),
                  warming_up=first_step is None or step - first_step < 20,
                  warnings=warnings)
    with (out / 'telemetry.jsonl').open('a') as stream:
      stream.write(json.dumps(record) + '\n')
    atomic_json(out / 'status.json', record)
    if not alive:
      event('trainer_stopped', tail=text[-3000:])
      break
    if args.once:
      break
    time.sleep(args.interval)


if __name__ == '__main__':
  main()
