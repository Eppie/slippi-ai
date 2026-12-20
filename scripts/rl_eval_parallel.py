"""Schedule complete evaluation cohorts while retaining their batch shapes and RNG streams."""
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from slippi_ai.jax.rl import evaluation
from slippi_ai.jax.rl.opponents import atomic_json


def cohort_environment(index, count):
  fraction = float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '.65')) / count
  env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=str(fraction),
             TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
  if hasattr(os, 'sched_getaffinity'):
    cpu_ids = sorted(os.sched_getaffinity(0))
    if len(cpu_ids) >= count:
      env['SLIPPI_EVAL_CPUSET'] = ','.join(map(str, cpu_ids[index::count]))
  return env


def evaluate_parallel(args):
  panel = json.loads(Path(args.panel).read_text())
  if panel['protocol'] != evaluation.PROTOCOL or evaluation.panel_digest(panel) != panel['panel_id']:
    raise ValueError('Evaluation panel identity/protocol is invalid')
  output = Path(args.out)
  if output.exists():
    raise FileExistsError(output)
  output.parent.mkdir(exist_ok=True, parents=True)
  cohorts = collections.defaultdict(list)
  for case in panel['cases']:
    cohorts[case['opponent'], case['player_port']].append(case)
  cases_by_id = {c['case_id']: c for c in panel['cases']}
  if not cases_by_id or len(cases_by_id) != len(panel['cases']):
    raise ValueError('A matchup panel must contain unique evaluation cases')
  count = min(args.parallel_groups, len(cohorts))
  groups = list(cohorts.values())
  start = time.monotonic()
  with tempfile.TemporaryDirectory(prefix='eval-cohorts-', dir=output.parent) as tmp:
    folder = Path(tmp)
    processes = []
    def terminate(signum, _frame):
      raise SystemExit(128 + signum)
    original_term = signal.signal(signal.SIGTERM, terminate)
    try:
      for i in range(count):
        cases = [case for cohort in groups[i::count] for case in cohort]
        identities = {c['opponent'] for c in cases}
        sub = dict(panel, cases=cases, opponents=[o for o in panel['opponents'] if o['id'] in identities])
        sub['panel_id'] = evaluation.panel_digest(sub)
        path, receipt = folder / f'panel-{i}.json', folder / f'games-{i}.json'
        atomic_json(path, sub)
        command = [sys.executable, str(Path(__file__).with_name('rl_eval.py')), 'evaluate',
                   '--checkpoint', args.checkpoint, '--panel', str(path), '--out', str(receipt),
                   '--workers', str(args.workers), '--chunk', str(args.chunk)]
        for key in ('name', 'character', 'rating'):
          value = getattr(args, key)
          if value is not None:
            command.extend(['--' + key, str(value)])
        if getattr(args, 'interim_frames', None):
          command.extend(['--interim-frames', *map(str, args.interim_frames)])
        env = cohort_environment(i, count)
        proc = subprocess.Popen(command, env=env, start_new_session=True)
        processes.append((proc, receipt, sub['panel_id']))
      while any(proc.poll() is None for proc, _, _ in processes):
        if any(proc.poll() not in (None, 0) for proc, _, _ in processes):
          raise RuntimeError('An evaluation cohort failed')
        time.sleep(.15)
      if any(proc.returncode for proc, _, _ in processes):
        raise RuntimeError('An evaluation cohort failed')
    finally:
      signal.signal(signal.SIGTERM, original_term)
      for proc, _, _ in processes:
        if proc.poll() is None:
          try:
            os.killpg(proc.pid, signal.SIGTERM)
          except ProcessLookupError:
            pass
      for proc, _, _ in processes:
        try:
          proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
          os.killpg(proc.pid, signal.SIGKILL)
          proc.wait()
    records = {}
    candidate = None
    for _, receipt, sub_id in processes:
      data = json.loads(receipt.read_text())
      if (not data['complete'] or data['protocol'] != panel['protocol'] or
          data['panel_id'] != sub_id or (candidate is not None and candidate != data['candidate'])):
        raise ValueError('Inconsistent evaluation cohort')
      candidate = data['candidate']
      for game in data['games']:
        key = game['case_id']
        if key not in cases_by_id or key in records or any(game[k] != v for k, v in cases_by_id[key].items()):
          raise ValueError(f'Mismatched or repeated evaluation case {key}')
        records[key] = game
    if records.keys() != cases_by_id.keys():
      raise ValueError('Missing evaluation games')
    games = [records[key] for key in cases_by_id]
    by_opponent = {o['id']: evaluation.summarize([g for g in games if g['opponent'] == o['id']])
                   for o in panel['opponents']}
    result = dict(protocol=panel['protocol'], panel_id=panel['panel_id'], candidate=candidate,
                  complete=True, games=games, summary=evaluation.summarize(games),
                  by_opponent=by_opponent, wall_seconds=time.monotonic() - start)
    atomic_json(output, result)
    print(json.dumps(result['summary'], indent=2), flush=True)
