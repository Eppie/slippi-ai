"""Evaluate a policy checkpoint against frozen opponents in melee-sim-light.

Wraps scripts/run_evaluator.py (--sim_envs) once per opponent, reads each
opponent's character and deployed rating from its own rl_config, and appends a
one-line summary per matchup to a results file, so a training run can be
scored by win rate at any checkpoint.

  python scripts/sim_eval.py --player.path untracked/rl/<tag>/latest.pkl \
      --player.rating 3200 --opponents fox_d21_ditto_v6.2,marth_d21_vs_fox_v6.5

Logs: untracked/logs/eval_<tag>_<opponent>.log; summary: untracked/eval/RESULTS.md.
"""
import datetime
import os
import pickle
import re
import subprocess
import sys

from absl import app, flags
import fancyflags as ff
import melee

PLAYER = ff.DEFINE_dict(
    'player',
    path=ff.String(None, 'checkpoint to evaluate'),
    character=ff.String('fox', ''),
    name=ff.String('Master Player', ''),
    rating=ff.Float(None, 'rating to condition on (None: from the checkpoint rl_config)'),
    tag=ff.String(None, 'label for logs; default derived from path'),
)
OPPONENTS = flags.DEFINE_list(
    'opponents', ['fox_d21_ditto_v6.2'],
    'deployed model names (under --models_dir) or paths')
MODELS_DIR = flags.DEFINE_string('models_dir', 'deployed_models', '')
NUM_ENVS = flags.DEFINE_integer('num_envs', 64, '')
NUM_GAMES = flags.DEFINE_integer('num_games', 64, 'games per opponent (<= num_envs)')
ROLLOUT_LENGTH = flags.DEFINE_integer('rollout_length', 0, 'if >0, run this many frames instead of to --num_games')
CHUNK = flags.DEFINE_integer('chunk_length', 240, '')
BATCH_STEPS = flags.DEFINE_integer('num_agent_steps', 4, '')
RESULTS = flags.DEFINE_string('results', 'untracked/eval/RESULTS.md', '')
LOG_DIR = flags.DEFINE_string('eval_log_dir', 'untracked/logs', '')
EXTRA = flags.DEFINE_list('extra', [], 'extra flags passed to run_evaluator.py')

_INTERNAL_TO_NAME = {c.value: c.name.lower() for c in melee.Character}


def model_info(path: str) -> dict:
  """Character and rating a deployed/RL checkpoint was trained to play.

  Handles both the RL checkpoint format (rl_config.agent) and the older deploy
  format (agent_config) via eval_lib.get_agent_config.
  """
  from slippi_ai import eval_lib
  with open(path, 'rb') as f:
    state = pickle.load(f)
  info = dict(character=None, rating=None, step=state.get('step'))
  agent = eval_lib.get_agent_config(state) or {}
  chars = agent.get('char')
  if isinstance(chars, (list, tuple)) and len(chars) == 1:
    info['character'] = str(chars[0]).split('.')[-1].lower()  # 'Character.FOX'
  info['rating'] = agent.get('rating')
  if info['character'] is None:
    allowed = (state.get('config', {}).get('dataset', {}) or {}).get('allowed_characters')
    if allowed and allowed != 'all' and ',' not in allowed:
      info['character'] = allowed
  return info


def resolve(name: str) -> str:
  return name if os.path.exists(name) else os.path.join(MODELS_DIR.value, name)


def parse_summary(log_text: str) -> dict:
  out = {}
  m = re.search(r'completed games: total=(\d+) wins=(\d+) losses=(\d+) ties=(\d+) win_rate=([\d.]+)', log_text)
  if m:
    out.update(total=int(m.group(1)), wins=int(m.group(2)), losses=int(m.group(3)),
               ties=int(m.group(4)), win_rate=float(m.group(5)))
  m = re.search(r'ko diff per minute: ([-\d.]+)', log_text)
  if m:
    out['kdpm'] = float(m.group(1))
  m = re.search(r'NSM: mean=([+\-\d.]+) pooled=([+\-\d.]+)', log_text)
  if m:
    out.update(nsm=float(m.group(1)), pooled_nsm=float(m.group(2)))
  m = re.search(r'final stocks: player=([\d.]+) opponent=([\d.]+)', log_text)
  if m:
    out['stocks'] = (float(m.group(1)), float(m.group(2)))
  m = re.search(r'env_fps: ([\d.]+)', log_text)
  if m:
    out['env_fps'] = float(m.group(1))
  return out


def main(_):
  p = PLAYER.value
  if not p['path']:
    raise ValueError('--player.path is required')
  pinfo = model_info(p['path'])
  rating = p['rating'] if p['rating'] is not None else pinfo['rating']
  tag = p['tag'] or re.sub(r'[^A-Za-z0-9_.-]+', '_', p['path'].strip('/').split('untracked/')[-1])
  os.makedirs(LOG_DIR.value, exist_ok=True)
  os.makedirs(os.path.dirname(RESULTS.value), exist_ok=True)
  for opp in OPPONENTS.value:
    opp_path = resolve(opp)
    oinfo = model_info(opp_path)
    opp_char = oinfo['character'] or 'fox'
    opp_name = os.path.basename(opp_path)
    log_path = os.path.join(LOG_DIR.value, f'eval_{tag}_{opp_name}.log')
    cmd = [
        sys.executable, '-u', 'scripts/run_evaluator.py',
        '--sim_envs', '--async_envs', '--quiet',
        f'--num_envs={NUM_ENVS.value}',
        f'--chunk_length={CHUNK.value}',
        f'--num_agent_steps={BATCH_STEPS.value}',
        f'--player.ai.path={p["path"]}',
        f'--player.character={p["character"]}',
        f'--player.ai.name={p["name"]}',
        f'--opponent.ai.path={opp_path}',
        f'--opponent.character={opp_char}',
        '--opponent.ai.name=Master Player',
    ]
    if rating is not None:
      cmd.append(f'--player.ai.rating={rating}')
    if oinfo['rating'] is not None:
      cmd.append(f'--opponent.ai.rating={oinfo["rating"]}')
    if ROLLOUT_LENGTH.value:
      cmd.append(f'--rollout_length={ROLLOUT_LENGTH.value}')
    else:
      cmd += [f'--num_games={NUM_GAMES.value}', f'--rollout_length={CHUNK.value}']
    cmd += EXTRA.value
    print(f'[{datetime.datetime.now():%H:%M:%S}] {tag} vs {opp_name} ({opp_char}, rating {oinfo["rating"]}) -> {log_path}', flush=True)
    with open(log_path, 'w') as log:
      log.write(' '.join(cmd) + '\n')
      log.flush()
      rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    summary = parse_summary(open(log_path, errors='replace').read())
    line = (f'| {datetime.datetime.now():%Y-%m-%d %H:%M} | {tag} (step {pinfo["step"]}, r{rating}) | '
            f'{opp_name} ({opp_char}, r{oinfo["rating"]}) | rc={rc} | '
            f'games={summary.get("total", 0)} win_rate={summary.get("win_rate", float("nan")):.3f} '
            f'nsm={summary.get("nsm", float("nan")):+.3f} '
            f'kdpm={summary.get("kdpm", float("nan")):+.3f} stocks={summary.get("stocks")} '
            f'env_fps={summary.get("env_fps", 0):.0f} |')
    print(line, flush=True)
    new = not os.path.exists(RESULTS.value)
    with open(RESULTS.value, 'a') as f:
      if new:
        f.write('| when | player | opponent | rc | result |\n|---|---|---|---|---|\n')
      f.write(line + '\n')


if __name__ == '__main__':
  app.run(main)
