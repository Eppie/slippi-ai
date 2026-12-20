"""Summarize complete RL steps from an existing JAX trace; never captures one.

  python scripts/summarize_rl_profile.py untracked/profiles/run/profile
  python scripts/summarize_rl_profile.py path/to/host.trace.json.gz --step 0

Uses explicit rl_step markers, or run_lib's LearnerManager.step spans in older
traces. Profiler startup/export are excluded. GPU stream activity includes
kernels and copies; it is not a measure of SM occupancy or achieved FLOP/s.
"""

import argparse
import collections
import gzip
import json
import pathlib
import statistics


def merge_intervals(intervals):
  merged = []
  for start, end in sorted(intervals):
    if end <= start:
      continue
    if merged and start <= merged[-1][1]:
      merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    else:
      merged.append((start, end))
  return merged


def clipped_intervals(events, windows):
  return merge_intervals(
      (max(e['ts'], start), min(e['ts'] + e['dur'], end))
      for e in events for start, end in windows
      if e['ts'] < end and e['ts'] + e['dur'] > start)


def duration(intervals):
  return sum(end - start for start, end in intervals)


def select_steps(spans):
  steps = [e for e in spans
           if e['name'] == 'rl_step' or e['name'].startswith('rl_step ')]
  source = 'rl_step (complete training iterations)'
  if not steps:
    steps = [e for e in spans
             if 'run_lib.py:' in e['name'] and e['name'].endswith(' step')]
    source = 'LearnerManager.step (older trace; excludes outer metrics/save)'
  # Python tracing can emit duplicate nested events for the same call.
  unique = {}
  for e in steps:
    key = (e['pid'], e['tid'], e['ts'])
    if key not in unique or e['dur'] > unique[key]['dur']:
      unique[key] = e
  return sorted(unique.values(), key=lambda e: e['ts']), source


def analyze(events, step_index=None, expected_steps=None):
  process_names = {}
  thread_names = {}
  for e in events:
    if e.get('ph') != 'M':
      continue
    if e.get('name') == 'process_name':
      process_names[e['pid']] = e['args']['name']
    elif e.get('name') == 'thread_name':
      thread_names[(e['pid'], e['tid'])] = e['args']['name']
  gpu_pids = {pid for pid, name in process_names.items()
              if '/device:GPU' in name}
  stream_threads = {key for key, name in thread_names.items()
                    if key[0] in gpu_pids and name.startswith('Stream #')}
  spans = [e for e in events if e.get('ph') == 'X' and e.get('dur', 0) > 0]
  # Ignore device-side step/operation annotations: these cover idle gaps too.
  host = [e for e in spans if e['pid'] not in gpu_pids]
  steps, source = select_steps(host)
  if not steps:
    raise ValueError('No RL step spans found; capture with rl_step annotations')
  if expected_steps is not None and len(steps) != expected_steps:
    raise ValueError(
        f'Expected {expected_steps} captured steps, found {len(steps)}; '
        'the trace may be truncated or the run may have stopped early')
  if step_index is not None:
    if not 0 <= step_index < len(steps):
      raise ValueError(f'--step must be between 0 and {len(steps) - 1}')
    steps = [steps[step_index]]
  windows = merge_intervals((e['ts'], e['ts'] + e['dur']) for e in steps)
  wall = duration(windows)
  gpu = [e for e in spans if e['pid'] in gpu_pids
         and ((e['pid'], e['tid']) in stream_threads
              if stream_threads else True)]
  gpu_active = duration(clipped_intervals(gpu, windows))
  phases = collections.defaultdict(list)
  kernels = collections.defaultdict(list)
  modules = collections.defaultdict(list)
  for e in host:
    if e['name'].startswith('rl/'):
      phases[e['name']].append(e)
  for e in gpu:
    kernels[e['name']].append(e)
    modules[e.get('args', {}).get('hlo_module', '(unattributed)')].append(e)
  phase_times = {name: duration(clipped_intervals(rows, windows))
                 for name, rows in phases.items()}
  kernel_times = {name: duration(clipped_intervals(rows, windows))
                  for name, rows in kernels.items()}
  kernel_counts = {
      name: sum(any(e['ts'] < end and e['ts'] + e['dur'] > start
                    for start, end in windows) for e in rows)
      for name, rows in kernels.items()}
  module_times = {name: duration(clipped_intervals(rows, windows))
                  for name, rows in modules.items()}
  return dict(source=source, steps=steps, wall=wall, gpu_active=gpu_active,
              gpu_available=bool(gpu), phases=phase_times,
              kernels=kernel_times, kernel_counts=kernel_counts,
              modules=module_times)


def find_trace(path):
  if path.is_file():
    return path
  paths = list(path.rglob('*.trace.json.gz'))
  if not paths:
    raise ValueError(f'No *.trace.json.gz files in {path}')
  return max(paths, key=lambda p: p.stat().st_mtime)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('trace', type=pathlib.Path)
  parser.add_argument('--step', type=int, help='Zero-based captured step index')
  parser.add_argument('--expected-steps', type=int,
                      help='Reject a capture missing requested steps')
  parser.add_argument('--top', type=int, default=15)
  args = parser.parse_args()
  try:
    path = find_trace(args.trace)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
      result = analyze(json.load(f)['traceEvents'], args.step,
                       args.expected_steps)
  except (ValueError, OSError, KeyError) as e:
    parser.error(str(e))

  print(f'trace: {path}')
  print(f'window: {result["source"]}')
  times = [e['dur'] / 1000 for e in result['steps']]
  print(f'{len(times)} steps; median {statistics.median(times):.1f} ms, '
        f'range {min(times):.1f}–{max(times):.1f} ms')
  print(f'measured step time: {result["wall"] / 1e6:.3f} s '
        '(excludes profiler startup/export)')
  if not result['gpu_available']:
    print('No GPU stream events found; check that CUPTI captured device activity.')
  else:
    print(f'GPU stream activity: {result["gpu_active"] / 1e6:.3f} s '
          f'({100 * result["gpu_active"] / result["wall"]:.1f}% of step time)')
    print('This measures kernel/copy activity, not compute saturation.')
  if result['phases']:
    print('\nhost phases, mean ms/step (nested; GPU dispatch is asynchronous):')
    for name, value in sorted(result['phases'].items(), key=lambda x: -x[1]):
      print(f'  {value / 1000 / len(times):9.2f}  {name}')
  if result['gpu_available']:
    print('\nGPU modules, active ms/step (overlap is not additive):')
    for name, value in sorted(result['modules'].items(), key=lambda x: -x[1])[:args.top]:
      print(f'  {value / 1000 / len(times):9.2f}  {name}')
  print('\nGPU operations by active time within steps (overlap is not additive):')
  for name, value in sorted(result['kernels'].items(), key=lambda x: -x[1])[:args.top]:
    print(f'  {value / 1000:9.2f} ms  '
          f'x{result["kernel_counts"][name]:<6d} {name[:130]}')


if __name__ == '__main__':
  main()
