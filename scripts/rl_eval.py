#!/usr/bin/env python
"""Create an immutable matchup panel, evaluate checkpoints, compare paired NSM.

Run with PYTHONPATH=. .venv/bin/python scripts/rl_eval.py --help.
Evaluation runs separately from training, on a fixed initial episode cohort.
"""

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from slippi_ai.jax.rl import evaluation
from slippi_ai.jax.rl.opponents import atomic_json


def model_spec(path, name=None, character=None, rating=None, return_state=False):
  from slippi_ai import eval_lib, saving
  # An atomic checkpoint replacement may occur during evaluation. One open
  # descriptor pins both the loaded policy and its hash to the same inode.
  with open(path, 'rb') as stream:
    state = saving.CustomUnpickler(stream).load()
    stream.seek(0)
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
  agent = eval_lib.get_agent_config(state) or {}
  names = agent.get('name') or []
  if isinstance(names, str):
    names = [names]
  if name is None:
    name = names[0] if names else 'Master Player'
  if names and name not in names:
    raise ValueError(f'{path} was trained with names {names}, requested {name}')
  if character is None:
    chars = agent.get('char') or []
    if len(chars) == 1:
      character = str(chars[0]).split('.')[-1]
    else:
      allowed = state['config'].get('dataset', {}).get('allowed_characters', '')
      if not allowed or allowed == 'all' or ',' in allowed:
        raise ValueError(f'Cannot infer one character for {path}; specify --character')
      character = allowed
  spec = dict(path=str(Path(path).resolve()), sha256=digest,
              name=name, character=character.upper(),
              rating=agent.get('rating') if rating is None else rating)
  if return_state:
    step = state.get('step', state.get('counters', {}).get('step'))
    spec['step'] = int(step) if step is not None else None
  if return_state:
    state['state'] = {'policy': state['state']['policy']}
    return spec, state
  return spec


def create_panel(args):
  import melee
  from slippi_ai.sim_env.env import SUPPORTED_STAGES
  opponents = []
  names = dict(item.split('=', 1) for item in args.opponent_name)
  for raw in args.opponent:
    identity, path = raw.split('=', 1)
    if any(o['id'] == identity for o in opponents):
      raise ValueError(f'Duplicate opponent ID {identity}')
    opponents.append(dict(id=identity, **model_spec(
        path, names.get(identity, args.name), args.character)))
  if names.keys() - {o['id'] for o in opponents}:
    raise ValueError('opponent-name refers to an unknown opponent ID')
  stages = ([s.strip().upper() for s in args.stages.split(',')] if args.stages
            else [s.name for s in SUPPORTED_STAGES])
  if len(set(stages)) != len(stages):
    raise ValueError('Panel stages must be unique')
  for stage in stages:
    if melee.Stage[stage] not in SUPPORTED_STAGES:
      raise ValueError(f'Unsupported stage {stage}')
  cases = []
  for opponent in opponents:
    for port in (1, 2):
      for stage in stages:
        for repeat in range(args.seeds):
          seed = args.seed + repeat
          cases.append(dict(
              case_id=f'{opponent["id"]}/{stage}/p{port}/s{seed}',
              opponent=opponent['id'], stage=stage, player_port=port, seed=seed))
  panel = dict(protocol=evaluation.PROTOCOL, opponents=opponents, cases=cases,
               max_frames=round(args.seconds * 60), starting_stocks=4,
               clock='elapsed simulation frames from reset, including countdown',
               action_seed=args.seed, tensorflow_action_seed=args.seed, batch_steps=args.batch_steps,
               batch_size=args.batch_size, dtype='float16', temperature=1.)
  panel['panel_id'] = evaluation.panel_digest(panel)
  if Path(args.out).exists():
    raise FileExistsError(f'Refusing to replace fixed panel {args.out}')
  atomic_json(args.out, panel)
  print(f'Wrote {len(cases)} cases, panel {panel["panel_id"][:16]}: {args.out}', flush=True)


def evaluate(args):
  if args.parallel_groups < 1:
    raise ValueError('--parallel-groups must be positive')
  if os.environ.get('SLIPPI_EVAL_CPUSET') and hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, {int(c) for c in os.environ['SLIPPI_EVAL_CPUSET'].split(',')})
  if args.parallel_groups > 1:
    from scripts.rl_eval_parallel import evaluate_parallel
    return evaluate_parallel(args)
  import jax
  import melee
  from slippi_ai import dolphin, saving
  from slippi_ai.sim_env import jax_rollout

  panel = json.loads(Path(args.panel).read_text())
  if panel['protocol'] != evaluation.PROTOCOL or panel['panel_id'] != evaluation.panel_digest(panel):
    raise ValueError('Evaluation panel identity/protocol is invalid')
  cutoffs = tuple(sorted({int(frame) for frame in getattr(args, 'interim_frames', ())}))
  if any(frame <= 0 or frame >= panel['max_frames'] for frame in cutoffs):
    raise ValueError('Interim scores require frames inside the evaluation time limit')
  if Path(args.out).exists():
    raise FileExistsError(f'Refusing to replace evaluation result {args.out}')
  opponent_states = {}
  for opponent in panel['opponents']:
    loaded, state = model_spec(opponent['path'], opponent['name'],
                               opponent['character'], opponent['rating'], return_state=True)
    if loaded['sha256'] != opponent['sha256']:
      raise ValueError(f'Opponent file changed: {opponent["id"]}')
    opponent_states[opponent['id']] = state
  candidate, candidate_state = model_spec(
      args.checkpoint, args.name, args.character, args.rating, return_state=True)
  results = dict(protocol=evaluation.PROTOCOL, panel_id=panel['panel_id'],
                 candidate=candidate, complete=False, games=[])
  atomic_json(args.out, results)
  chunk = args.chunk
  if chunk <= 0 or chunk % panel['batch_steps']:
    raise ValueError('Chunk length must be divisible by panel batch_steps')
  opponents = {o['id']: o for o in panel['opponents']}
  grouped = collections.defaultdict(list)
  for case in panel['cases']:
    grouped[(case['opponent'], case['player_port'])].append(case)
  start = time.monotonic()
  for (opponent_id, player_port), all_cases in grouped.items():
    opponent = opponents[opponent_id]
    for offset in range(0, len(all_cases), panel['batch_size']):
      cases = all_cases[offset:offset + panel['batch_size']]
      # Padding is fixed by the panel and never contributes scored episodes.
      padded = cases + [cases[-1]] * (panel['batch_size'] - len(cases))
      specs = {player_port: candidate, 3 - player_port: opponent}
      states = {player_port: candidate_state, 3 - player_port: opponent_states[opponent_id]}
      if ('tensorflow_action_seed' in panel and
          any(saving.get_platform(s['config']) == saving.Platform.TF for s in states.values())):
        # Legacy TensorFlow samplers draw from their own stateful stream. Reset
        # it before constructing each batch, independent of process scheduling.
        import tensorflow as tf
        tf.random.set_seed(panel['tensorflow_action_seed'] + player_port)
      agent_kwargs = {
          p: dict(state=states[p], name=spec['name'], rating=spec['rating'],
                  batch_steps=panel['batch_steps'], compile=True,
                  sample_temperature=panel['temperature'],
                  jax=dict(dtype=panel['dtype'], pack_args=True,
                           seed=panel['action_seed'] + p))
          for p, spec in specs.items()}
      players = {p: dolphin.AI(melee.Character[spec['character']]) for p, spec in specs.items()}
      configs = [dict(players=players, stage=melee.Stage[c['stage']], infinite_time=False)
                 for c in padded]
      workers = min(args.workers, panel['batch_size'])
      if workers <= 0 or panel['batch_size'] % workers:
        raise ValueError('workers must be positive and divide the panel batch size')
      worker = jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=agent_kwargs, dolphin_kwargs=configs,
          num_envs=panel['batch_size'], rollout_length=chunk,
          async_envs=workers > 1, inner_batch_size=panel['batch_size'] // workers,
          seeds=[c['seed'] for c in padded], max_frames=panel['max_frames'], interim_frames=cutoffs)
      completed = {}
      with worker.run():
        # All selected lanes start at episode zero; no burn-in or replacement
        # episodes may enter the panel, regardless of how quickly they finish.
        last_progress = time.monotonic()
        for index in range(math.ceil((panel['max_frames'] + chunk) / chunk)):
          for game in worker.rollout_games(chunk):
            lane = game['env_id']
            if game['episode_id'] == 0 and lane < len(cases):
              completed[lane] = game
          if len(completed) == len(cases):
            break
          if time.monotonic() - last_progress >= 60:
            print(f'{opponent_id} p{player_port} batch {offset} at {(index + 1) * chunk} frames, '
                  f'{len(completed)}/{len(cases)} games finished', flush=True)
            last_progress = time.monotonic()
      if len(completed) != len(cases):
        raise RuntimeError(f'Incomplete cohort: {len(completed)}/{len(cases)}; result stays incomplete')
      for lane, case in enumerate(cases):
        game = completed[lane]
        results['games'].append(dict(
            **case, **evaluation.score_game(game, player_port, panel['starting_stocks']),
            final_stocks=game['stocks'], final_percents=game['percents'],
            winner_port=game['winner_port']))
        if cutoffs:
          results['games'][-1]['interim_scores'] = evaluation.score_at_frames(
              game, player_port, panel['starting_stocks'], cutoffs)
      atomic_json(args.out, results)
      print(f'{opponent_id} p{player_port}: '
            f'{evaluation.summarize(results["games"][-len(cases):])}', flush=True)
      del worker, states, agent_kwargs
      # Independent opponent architectures can otherwise retain many compiled
      # executables across the whole panel on a single consumer GPU.
      jax.clear_caches()
  results['complete'] = True
  results['wall_seconds'] = time.monotonic() - start
  results['summary'] = evaluation.summarize(results['games'])
  results['by_opponent'] = {
      identity: evaluation.summarize([g for g in results['games'] if g['opponent'] == identity])
      for identity in opponents}
  atomic_json(args.out, results)
  print(json.dumps(results['summary'], indent=2), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  create = commands.add_parser('create-panel')
  create.add_argument('--opponent', action='append', required=True, help='stable_id=checkpoint_path')
  create.add_argument('--out', required=True)
  create.add_argument('--name', default=None, help='override inferred opponent conditioning name')
  create.add_argument('--opponent-name', action='append', default=[], help='id=name override for one opponent')
  create.add_argument('--character', default=None)
  create.add_argument('--stages', default=None, help='comma-separated melee.Stage names')
  create.add_argument('--seeds', type=int, default=8, help='seeds per stage, port, and opponent')
  create.add_argument('--seed', type=int, default=2027)
  create.add_argument('--seconds', type=float, default=120., help='elapsed simulated seconds per episode')
  create.add_argument('--batch-steps', type=int, default=8)
  create.add_argument('--batch-size', type=int, default=128)
  create.set_defaults(func=create_panel)
  run = commands.add_parser('evaluate')
  run.add_argument('--panel', required=True)
  run.add_argument('--checkpoint', required=True)
  run.add_argument('--out', required=True)
  run.add_argument('--name', default=None)
  run.add_argument('--character', default=None)
  run.add_argument('--rating', type=float, default=None)
  run.add_argument('--chunk', type=int, default=80)
  run.add_argument('--workers', type=int, default=8)
  run.add_argument('--interim-frames', type=int, nargs='+',
                   default=os.environ.get('SLIPPI_EVAL_INTERIM_FRAMES', '').split(),
                   help='Record additional scores at elapsed frames within the same games.')
  run.add_argument('--parallel-groups', type=int, default=1,
                   help='Number of independent matchup cohorts to run concurrently.')
  run.set_defaults(func=evaluate)
  compare = commands.add_parser('compare')
  compare.add_argument('--baseline', required=True)
  compare.add_argument('--candidate', required=True)
  compare.set_defaults(func=lambda args: print(json.dumps(evaluation.paired_comparison(
      json.loads(Path(args.baseline).read_text()), json.loads(Path(args.candidate).read_text())), indent=2)))
  args = parser.parse_args()
  if args.command == 'create-panel' and (args.seeds <= 0 or args.seconds <= 0 or
                                        args.batch_steps <= 0 or args.batch_size <= 0 or
                                        args.seed < 0 or args.seed + args.seeds > 2**32):
    parser.error('Panel sizes and duration must be positive')
  os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
  args.func(args)


if __name__ == '__main__':
  main()
