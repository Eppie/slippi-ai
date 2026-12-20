"""Play two policies against each other in melee-sim-light and write a .slp.

Example (fastest: an ONNX export at batch size 2, see scripts/export_onnx.py):
  python scripts/sim_replay.py \
    --p1.path pickled_models/fox_d21_ditto_v6.2.b2.onnx \
    --p2.path pickled_models/fox_d21_ditto_v6.2.b2.onnx \
    --output fox_ditto.slp

JAX checkpoints work too (CPU inference by default, ~170 fps vs ~220 for ONNX).
"""

import collections
import datetime
import os
import time
import typing as tp

# A single game needs well under 1 GB of GPU memory. Without this JAX grabs
# 75% of VRAM up front, and a second process (or anything else on the GPU)
# spills into shared system memory over PCIe, which is extremely slow on WSL.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
# A single game is a batch-2 recurrent step per frame: hundreds of tiny kernels
# that are launch-bound on a GPU (~11 ms/frame on an RTX 4090) but run in
# ~2.5 ms on the CPU. Default to CPU unless --use_gpu is given. The platform
# must be chosen before JAX initializes its backends, hence the argv scan.
import sys as _sys
if not any(a in ('--use_gpu', '--use_gpu=true', '--use_gpu=True') for a in _sys.argv):
  os.environ.setdefault('JAX_PLATFORMS', 'cpu')
# Persistent compilation cache: cuts per-run JIT from ~5s to ~1s.
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', os.path.expanduser('~/.cache/slippi_ai_jax'))
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
# Fastest known setup: export the checkpoint with scripts/export_onnx.py
# --batch_size 2 and pass the .onnx as --p1.path/--p2.path. ONNX Runtime has
# ~0.1 ms of host overhead per frame vs ~4 ms for JAX, and with a few threads
# plus --async_inference the sim step overlaps inference (~220 fps vs ~170).
os.environ.setdefault('SLIPPI_ONNX_INTRA_OP_THREADS', '4')

from absl import app, flags, logging
import fancyflags as ff
import jax
import melee
import numpy as np

from slippi_ai import dolphin, eval_lib, saving, utils
from slippi_ai.sim_env import env as sim_env_lib
from slippi_ai.sim_env import slp_writer

PLAYER_FLAGS = dict(
    path=ff.String(None, 'Path to the pickled agent state.'),
    character=ff.EnumClass(melee.Character.FOX, melee.Character, 'Character.'),
    costume=ff.Integer(0, 'Costume index.'),
    name=ff.String(None, 'Nametag override; defaults to the RL training name.'),
    rating=ff.Float(None, 'Rating override for rating-conditioned models.'),
    sample_temperature=ff.Float(1.0, 'Sampling temperature.'),
    display_name=ff.String(None, 'Display name written to the replay.'),
)
P1 = ff.DEFINE_dict('p1', **PLAYER_FLAGS)
P2 = ff.DEFINE_dict('p2', **PLAYER_FLAGS)

STAGE = flags.DEFINE_enum_class(
    'stage', melee.Stage.FINAL_DESTINATION, melee.Stage, 'Stage.')
STOCKS = flags.DEFINE_integer('stocks', 4, 'Starting stocks.')
TIME_LIMIT = flags.DEFINE_integer(
    'time_limit', 8 * 60, 'Game timer in seconds; 0 for no limit.')
SEED = flags.DEFINE_integer('seed', 0, 'Match random seed.')
JAX_SEED = flags.DEFINE_integer('jax_seed', 0, 'Sampling seed.')
DATA_DIR = flags.DEFINE_string(
    'data_dir', None, 'melee-sim-light extracted game data directory.')
OUTPUT = flags.DEFINE_string('output', None, 'Output .slp path.', required=True)
USE_GPU = flags.DEFINE_boolean('use_gpu', False, 'Run inference on the GPU (slower for a single game).')
ASYNC = flags.DEFINE_boolean(
    'async_inference', True,
    'Run the policy in a background thread so inference overlaps the sim step.')
BATCH_STEPS = flags.DEFINE_integer(
    'batch_steps', 0,
    'Frames of observations to batch per policy call. The policy delay hides '
    'this latency; must be <= policy delay + 1. 0 runs the policy every frame.')
SHARE_POLICY = flags.DEFINE_boolean(
    'share_policy', True,
    'When both ports use the same checkpoint, serve them with one batch-2 '
    'agent instead of two separate forward passes per frame.')


class MemoizedDecoder:
  """Decode sampled controller labels through a cache.

  The policy emits a few small integer labels per player and decoding them is
  deterministic, so each distinct label tuple is decoded once with the real
  decoder and reused; per frame this is a dict lookup instead of ~2 ms of
  numpy work.
  """

  def __init__(self, agent):
    self._agent = agent
    self._cache: dict[tuple, tp.Any] = {}

  def __call__(self, controller_state):
    t = time.perf_counter()
    state = jax.device_get(controller_state)
    self.t_get = getattr(self, 't_get', 0.0) + (time.perf_counter() - t)
    leaves = jax.tree.leaves(state)
    batch = int(np.asarray(leaves[0]).shape[0])
    rows = []
    for i in range(batch):
      # Key on the exact bytes: leaves may be floats or packed arrays, and an
      # int() cast would merge distinct actions into one cache entry.
      key = tuple((str(np.asarray(leaf).dtype), np.asarray(leaf)[i].tobytes()) for leaf in leaves)
      row = self._cache.get(key)
      if row is None:
        single = utils.map_nt(lambda x, i=i: np.asarray(x)[i:i + 1], state)
        row = self._agent.decode_controller(single)
        self._cache[key] = row
      rows.append(row)
    if batch == 1:
      return rows[0]
    return utils.map_nt(lambda *xs: np.concatenate(xs, axis=0), *rows)


def _slot_rows(frame) -> list[np.void]:
  """Return both singles fighters in port order while the match is active."""
  slots = frame['slots'][0]
  by_source = {int(slot['source_player']): slot for slot in slots if slot['present']}
  return [by_source[source] for source in (0, 1)]


def _build_agent(port: int, pflags: dict, use_gpu: bool, batch_size: int = 1):
  state = saving.load_state_from_disk(pflags['path'])
  kwargs: dict[str, tp.Any] = dict(
      state=state,
      console_delay=0,
      batch_size=batch_size,
      batch_steps=BATCH_STEPS.value,
      name=pflags['name'],
      rating=pflags['rating'],
      sample_temperature=pflags['sample_temperature'],
      # functionalize: call a pure jitted function on split module state
      # instead of re-flattening the nnx module every step (2-3x cheaper).
      jax=dict(seed=JAX_SEED.value + port, functionalize=True, pack_args=True),
      onnx=dict(seed=JAX_SEED.value + port),
      async_inference=ASYNC.value,
  )
  agent = eval_lib.build_delayed_agent(**kwargs)
  logging.info('port %d: policy delay %d, agent delay %d',
               port, agent.policy.delay, agent.delay)
  return agent, state


def main(_):
  stocks = STOCKS.value
  max_frame_id = -1 if TIME_LIMIT.value == 0 else TIME_LIMIT.value * 60
  stage = STAGE.value

  players = {
      1: dolphin.AI(character=P1.value['character'], costume=P1.value['costume']),
      2: dolphin.AI(character=P2.value['character'], costume=P2.value['costume']),
  }
  agents = {}
  shared_agent = None
  if SHARE_POLICY.value and P1.value['path'] == P2.value['path']:
    # One batch-2 agent: index 0 is port 1's perspective, index 1 is port 2's.
    shared_agent, state = _build_agent(1, P1.value, USE_GPU.value, batch_size=2)
    for port in (1, 2):
      eval_lib.update_character(players[port], state['config'])
  else:
    for port, pflags in ((1, P1.value), (2, P2.value)):
      agents[port], state = _build_agent(port, pflags, USE_GPU.value)
      eval_lib.update_character(players[port], state['config'])

  env = sim_env_lib.CompatSimBatchedEnvironment(
      num_envs=1,
      players=players,
      stage=stage,
      max_frame_id=max_frame_id,
      data_dir=DATA_DIR.value,
      seed_offset=SEED.value,
      stocks=stocks,
      record_pre_frames=True,
  )

  raw = env._env  # melee_sim.EnvBatch
  frame = raw.current_frame
  assert int(frame['frame_id'][0]) == -123, frame['frame_id']

  specs = []
  for port, pflags in ((1, P1.value), (2, P2.value)):
    display = pflags['display_name'] or os.path.basename(pflags['path'])
    specs.append(slp_writer.PlayerSpec(
        internal_character=int(players[port].character.value),
        costume=int(players[port].costume or 0),
        display_name=display[:30],
        stocks=stocks,
    ))
  writer = slp_writer.SlpWriter(
      # Slippi uses external stage ids (shared by melee_sim.Stage), not libmelee's.
      stage_id=int(sim_env_lib._MELEE_TO_SIM_STAGE[stage].value),
      players=specs,
      random_seed=int(frame['frame_pre_random_seed'][0]),
      start_time=datetime.datetime.now(datetime.timezone.utc),
  )

  # Frame -123 is the first frame of the match; record it with neutral inputs.
  slots = _slot_rows(frame)
  writer.write_frame(
      frame=-123,
      random_seed=int(frame['frame_pre_random_seed'][0]),
      pre_frame=raw.replay_pre_frames[0],
      post_slots=slots,
      followers=frame['followers'][0],
      items=frame['items'][0],
      fod_platforms=frame['stage']['fod_platforms'][0],
  )

  output = env.pop()
  start = time.perf_counter()
  steps = 0
  done = False
  terminal = None
  recording = True
  game_batch = env.game_batch_buffers
  timers = collections.defaultdict(float)
  for agent in ([shared_agent] if shared_agent is not None else list(agents.values())):
    agent.start()
  if shared_agent is not None:
    shared_decoder = MemoizedDecoder(shared_agent)
  while not done:
    controllers = {}
    if shared_agent is not None:
      t = time.perf_counter()
      env.write_current_game(game_batch, output.needs_reset)
      timers['observe'] += time.perf_counter() - t; t = time.perf_counter()
      sampled = shared_agent.step(game_batch.game, game_batch.needs_reset)
      timers['agent'] += time.perf_counter() - t; t = time.perf_counter()
      decoded = shared_decoder(sampled.controller_state)
      timers['decode'] += time.perf_counter() - t
      for port in (1, 2):
        controllers[port] = utils.map_nt(
            lambda x, i=port - 1: np.asarray(x)[i:i + 1], decoded)
    else:
      for port, agent in agents.items():
        sampled = agent.step(output.gamestates[port], output.needs_reset)
        controllers[port] = agent.decode_controller(
            jax.device_get(sampled.controller_state))

    t = time.perf_counter()
    # Advance the sim directly: the compat env's step() also builds the next
    # observation, which fails on the terminal frame once a fighter is gone.
    needs_reset = env.advance(controllers)
    terminal = env.last_step_info.terminal[0]
    done = bool(terminal['done'])
    if not done:
      if shared_agent is not None:
        # The shared path reads observations straight from the sim buffers;
        # only the reset flags are needed here, so skip rebuilding Game objects.
        output = output._replace(needs_reset=needs_reset)
      else:
        output = env.current_state(needs_reset=needs_reset)
    post_frame = raw.current_frame
    timers['sim'] += time.perf_counter() - t
    if recording:
      t = time.perf_counter()
      post_slots = _slot_rows(post_frame)
      writer.write_frame(
          frame=int(post_frame['frame_id'][0]),
          random_seed=int(post_frame['frame_pre_random_seed'][0]),
          pre_frame=raw.replay_pre_frames[0],
          post_slots=post_slots,
          followers=post_frame['followers'][0],
          items=post_frame['items'][0],
          fod_platforms=post_frame['stage']['fod_platforms'][0],
      )
      # Retail singles playback ends on the final stock loss. The environment
      # continues the death animation for its own terminal bookkeeping.
      recording = all(slot['stocks'] > 0 for slot in post_slots)
      timers['writer'] += time.perf_counter() - t
    steps += 1
    if recording and steps % 1800 == 0:
      elapsed = time.perf_counter() - start
      s0, s1 = (int(s['stocks']) for s in post_slots)
      p0, p1 = (float(s['percent']) for s in post_slots)
      logging.info(
          'frame %d (%.1fs game time, %.0f fps): P1 %d stocks %.0f%% | P2 %d stocks %.0f%%',
          int(post_frame['frame_id'][0]), (steps) / 60, steps / elapsed, s0, p0, s1, p1)

  games = env.pop_completed_games()
  game = games[-1]
  winner = game['winner_port']
  if game['stockout']:
    method = slp_writer.END_GAME
  elif game['max_frame_reached']:
    method = slp_writer.END_TIME
  else:
    method = slp_writer.END_NO_CONTEST
  if winner is None:
    placements = [0, 0]
  else:
    placements = [0, 1] if winner == 1 else [1, 0]

  writer.save(OUTPUT.value, method=method, placements=placements)
  env.stop()
  for agent in ([shared_agent] if shared_agent is not None else list(agents.values())):
    agent.stop()

  elapsed = time.perf_counter() - start
  if shared_agent is not None:
    timers['decode/device_get'] = shared_decoder.t_get
  print('per-frame ms: ' + ', '.join(
      f'{k}={v / max(steps, 1) * 1000:.2f}' for k, v in sorted(timers.items())))
  print(f'wrote {os.path.abspath(OUTPUT.value)}')
  print(f'frames={game["frames"]} ({game["frames"] / 60:.1f}s of game time) '
        f'in {elapsed:.1f}s wall ({steps / elapsed:.0f} fps)')
  print(f'winner=port {winner} stocks={game["stocks"]} percents={game["percents"]} '
        f'stockout={game["stockout"]} timeout={game["max_frame_reached"]}')


if __name__ == '__main__':
  app.run(main)
