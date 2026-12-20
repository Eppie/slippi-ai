"""Multiprocess wrapper for sharding sim env steps across CPU workers.

The main JAX process owns policy inference plus the shared observation/action
buffers. Each worker owns a normal `SimBatchedEnvironment` shard, waits for the
main process to publish encoded actions, steps its shard, and fills its slice of
the shared `GameBatchBuffers`.
"""

import multiprocessing as mp
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event, Semaphore
import logging
import queue
import time
import traceback
import typing as tp

import melee
import numpy as np

from slippi_ai.sim_env import env as sim_env
from slippi_ai.sim_env.observations import (
    GameBatchBuffer,
    GameBatch,
    trajectory_buffer_from_struct,
)
from slippi_ai.shared_arrays import (
    SharedArraySpec,
    SharedArrayOwner,
    SharedArrayAttacher,
    Allocation,
    allocate,
    alloc_from_specs,
)
from slippi_ai.types import Controller
from slippi_ai.jax.jax_utils import slice_map, fast_map

T = tp.TypeVar('T')

_BARRIER_TIMEOUT_S = 900.0
_FORKSERVER_PRELOAD = 'slippi_ai.sim_env.forkserver_preload'
_ERROR_POLL_S = 1.0


def _copy_into_slice(src: np.ndarray, dst: np.ndarray, dst_slice: slice):
  dst[dst_slice] = src

def _safe_close(process: BaseProcess, timeout: float = 5):
  process.join(timeout=timeout)
  process.terminate()
  process.join(timeout=timeout)
  process.close()

class MultiprocessSimEnvironment:
  """Process-sharded `SimBatchedEnvironment` wrapper for JAX rollout."""

  def __init__(
      self,
      *,
      num_envs: int,
      inner_batch_size: int,
      players: tp.Sequence[sim_env.PlayerConfigs],
      stage: tp.Sequence[melee.Stage],
      runahead: int = 0,  # number of extra actions that can be pushed
      max_frame_id: int = -1,
      data_dir: str | None = None,
      fake: bool = False,
      seeds: tp.Sequence[int] | None = None,
      stocks: tp.Sequence[int] | None = None,
      interim_frames: tp.Sequence[int] = (),
      rest_reward_port: int | None = None,
      tipper_reward_port: int | None = None,
      knee_reward_port: int | None = None,
      capture_four_rest_wins: bool = False,
      capture_four_tipper_wins: bool = False,
      randomize_ports: bool = False,
      rest_scripted_fox_di: bool = False,
      rest_inactivity_grace: int | None = None,
      rest_diagnostics: bool = False,
      rest_safe_ko: bool = False,
      rest_oracle_library: str | None = None,
      rest_fox_min_di_degrees: float = 0.,
      roster_opponent_port: int | None = None,
  ):
    self._num_envs = num_envs
    if capture_four_rest_wins and (rest_reward_port is None or randomize_ports):
      raise ValueError('Replay capture requires a fixed Puff port and Rest attribution')
    if capture_four_tipper_wins and (tipper_reward_port is None or randomize_ports or max_frame_id < 0):
      raise ValueError('Tipper capture needs a fixed Marth port and finite matches')
    if seeds is not None and len(seeds) != num_envs:
      raise ValueError('seeds must have one entry per environment')
    if stocks is not None and len(stocks) != num_envs:
      raise ValueError('stocks must have one entry per environment')
    self._inner_batch_size = inner_batch_size
    # A non-positive size would give num_workers <= 0, spawning no workers at
    # all. The barriers below iterate over per-worker events, so they'd pass
    # trivially and rollouts would silently read never-written buffers.
    if self._inner_batch_size <= 0:
      raise ValueError(
          f'inner_batch_size must be positive, got {self._inner_batch_size}.')
    if self._num_envs % self._inner_batch_size:
      raise ValueError(
          f'num_envs={self._num_envs} must be divisible by '
          f'inner_batch_size={self._inner_batch_size}.')
    self._num_workers = self._num_envs // self._inner_batch_size
    self._closed = False
    self._stage_by_env = np.asarray(stage, dtype=object)

    # Shared buffers are allocated once by the parent. Workers attach to the
    # same blocks and fill only their shard, so rollout can read one global
    # GameBatch without gathering per-worker Python objects every frame.

    self._env_runahead = runahead + 1
    num_players = self._num_envs * 2
    self._player_slices = {
        1: slice(0, num_envs),
        2: slice(num_envs, 2 * num_envs),
    }

    self._obs_alloc = allocate(GameBatch, (self._env_runahead, num_players))
    self._obs_buffer = trajectory_buffer_from_struct(self._obs_alloc.arrays)

    self._action_alloc = allocate(Controller, (self._env_runahead, num_players))
    self._action_buffer = trajectory_buffer_from_struct(self._action_alloc.arrays)

    self._misc_owner = SharedArrayOwner()
    self._episode_ids = self._misc_owner.array((self._num_envs,), np.int64)
    self._rest_events = (None if all(p is None for p in (rest_reward_port, tipper_reward_port, knee_reward_port)) else
                         self._misc_owner.array((self._env_runahead, num_envs), np.uint32))
    # Wanted opponent character per lane (-1: keep); workers read it when a game ends.
    self.opponent_requests = (None if roster_opponent_port is None else
                              self._misc_owner.array((self._num_envs,), np.int16))
    if self.opponent_requests is not None:
      self.opponent_requests[:] = -1

    # Parent sets the target trajectory frame before releasing workers. Workers
    # fill their shard of that frame, then parent marks it current after the
    # observation barrier completes.
    self._obs_index = 0
    self._action_index = 0
    self._pushed_minus_popped = 1

    # Workers are forked from a forkserver that has already imported their
    # modules and loaded melee_sim's game data (see forkserver_preload), so
    # they share those ~400MB copy-on-write instead of each paying for them.
    # Forking the training process itself would be unsafe (JAX/CUDA), but the
    # forkserver is a fresh interpreter.
    self._context = mp.get_context('forkserver')
    self._context.set_forkserver_preload([_FORKSERVER_PRELOAD])

    # Two barriers define one synchronous sim frame: parent publishes actions,
    # workers step their shards, then parent reads the completed observations.
    self._obs_written_events = [
        [self._context.Event() for _ in range(self._num_workers)]
        for _ in range(self._env_runahead)
    ]
    # Actions use semaphores rather than Events: Event.set() takes the
    # condition lock and wakes waiters synchronously (~100us per worker with
    # a waiter), which at 32 workers was 3ms per frame on the rollout thread.
    # Semaphore.release() is a single sem_post.
    self._action_written_sems = [
        [self._context.Semaphore(0) for _ in range(self._num_workers)]
        for _ in range(self._env_runahead)
    ]
    self._stop_event = self._context.Event()
    self._completed_queue = self._context.Queue()
    self._error_queue = self._context.Queue()
    self._processes: list[BaseProcess] = []

    # Each worker gets a contiguous env range. The policy-facing action buffer
    # remains global: [all port-1 perspectives, all port-2 perspectives].
    for worker_id in range(self._num_workers):
      start = worker_id * self._inner_batch_size
      stop = start + self._inner_batch_size

      obs_events = [event[worker_id] for event in self._obs_written_events]
      action_sems = [sem[worker_id] for sem in self._action_written_sems]

      process = self._context.Process(
          target=_worker_main,
          name=f'sim-env-worker-{worker_id}',
          kwargs=dict(
              worker_id=worker_id,
              offset=start,
              batch_size=self._inner_batch_size,
              total_envs=self._num_envs,
              players=players[start:stop],
              stages=stage[start:stop],
              env_runahead=self._env_runahead,
              max_frame_id=max_frame_id,
              interim_frames=interim_frames,
              rest_reward_port=rest_reward_port,
              tipper_reward_port=tipper_reward_port,
              knee_reward_port=knee_reward_port,
              capture_four_rest_wins=capture_four_rest_wins,
              capture_four_tipper_wins=capture_four_tipper_wins,
              randomize_ports=randomize_ports,
              rest_scripted_fox_di=rest_scripted_fox_di,
              rest_inactivity_grace=rest_inactivity_grace,
              rest_diagnostics=rest_diagnostics,
              rest_safe_ko=rest_safe_ko,
              rest_oracle_library=rest_oracle_library,
              rest_fox_min_di_degrees=rest_fox_min_di_degrees,
              roster_opponent_port=roster_opponent_port,
              data_dir=data_dir,
              fake=fake,
              seeds=None if seeds is None else seeds[start:stop],
              stocks=4 if stocks is None else stocks[start:stop],
              obs_specs=self._obs_alloc.specs,
              action_specs=self._action_alloc.specs,
              misc_specs=self._misc_owner.specs,
              obs_written_events=obs_events,
              action_written_sems=action_sems,
              stop_event=self._stop_event,
              completed_queue=self._completed_queue,
              error_queue=self._error_queue,
          ),
      )
      process.start()
      self._processes.append(process)

  def stop(self):
    logging.info('Stopping multiprocess sim environment')
    if self._closed:
      return
    self._closed = True
    self._stop_event.set()
    # free the workers from blocking on actions
    for sems in self._action_written_sems:
      for sem in sems:
        sem.release()
    for process in self._processes:
      _safe_close(process)
    self._obs_alloc.close()
    self._action_alloc.close()
    self._misc_owner.close()
    self._obs_alloc.unlink()
    self._action_alloc.unlink()
    self._misc_owner.unlink()

  # @property
  # def game_batch_buffer(self) -> GameBatchBuffer:
  #   return self._trajectory_buffers.slots[self._current_index]

  def _wait_obs_written(self, index: int, *, clear: bool):
    """Wait until all workers have written their observation shard.

    Workers run up to `runahead` steps behind the pushed actions, so a slot
    may not have been written yet even though its action has been consumed.
    """
    # TODO: is there a more efficient way to do this? A semaphore could work
    # but it doesn't allow you to acquire N at once.
    # Poll in short increments: a worker that raised (error_queue) or died
    # without cleanup (native crash) would otherwise present as a silent
    # hang until the full barrier timeout.
    deadline = time.monotonic() + _BARRIER_TIMEOUT_S
    for worker_id, event in enumerate(self._obs_written_events[index]):
      while not event.wait(timeout=_ERROR_POLL_S):
        self._check_worker_errors()
        process = self._processes[worker_id]
        if not process.is_alive():
          raise RuntimeError(
              f'{process.name} died with exit code {process.exitcode}')
        if time.monotonic() > deadline:
          raise RuntimeError('timed out waiting for worker observations')
      if clear:
        event.clear()

  def pop(self) -> GameBatch:
    self._check_worker_errors()

    self._pushed_minus_popped -= 1
    if self._pushed_minus_popped < 0:
      raise RuntimeError('not enough actions pushed')

    self._wait_obs_written(self._obs_index, clear=True)

    game_batch = self._obs_buffer.slots[self._obs_index]
    if self._rest_events is not None:
      self.current_rest_events = self._rest_events[self._obs_index]
    self._obs_index = (self._obs_index + 1) % self._env_runahead
    return game_batch

  def push(self, controllers: sim_env.Controllers):
    self._check_worker_errors()

    self._pushed_minus_popped += 1
    if self._pushed_minus_popped > self._env_runahead:
      raise RuntimeError('too many actions pushed')

    for port, controller in controllers.items():
      player_slice = self._player_slices[port]
      fast_map(
          lambda src, dst: _copy_into_slice(src, dst, player_slice),
          controller, self._action_buffer.slots[self._action_index])

    for sem in self._action_written_sems[self._action_index]:
      sem.release()

    self._action_index = (self._action_index + 1) % self._env_runahead

  def peek(self) -> GameBatch:
    if not (self._pushed_minus_popped > 0):
      raise RuntimeError('no observations available')
    # Don't clear the events so that a subsequent pop() also completes.
    self._wait_obs_written(self._obs_index, clear=False)
    if self._rest_events is not None:
      self.current_rest_events = self._rest_events[self._obs_index]
    return self._obs_buffer.slots[self._obs_index]

  def active_games(self) -> list[dict[str, int | str]]:
    return [
        {
            'env_id': env_id,
            'episode_id': int(self._episode_ids[env_id]),
            'stage': self._stage_by_env[env_id].name,
            'stage_id': int(self._stage_by_env[env_id].value),
        }
        for env_id in range(self._num_envs)
    ]

  def pop_completed_games(self) -> list[dict[str, tp.Any]]:
    games = []
    while True:
      try:
        games.extend(self._completed_queue.get_nowait())
      except queue.Empty:
        return games

  def _check_worker_errors(self):
    try:
      error = self._error_queue.get_nowait()
    except queue.Empty:
      return
    raise RuntimeError(error)


def _worker_main(
    *,
    worker_id: int,
    offset: int,
    batch_size: int,
    total_envs: int,
    players: tp.Sequence[sim_env.PlayerConfigs],
    stages: tp.Sequence[melee.Stage],
    env_runahead: int,
    max_frame_id: int,
    interim_frames: tp.Sequence[int],
    rest_reward_port: int | None,
    tipper_reward_port: int | None,
    knee_reward_port: int | None,
    capture_four_rest_wins: bool,
    capture_four_tipper_wins: bool,
    randomize_ports: bool,
    rest_scripted_fox_di: bool,
    rest_inactivity_grace: int | None,
    rest_diagnostics: bool,
    rest_safe_ko: bool,
    rest_oracle_library: str | None,
    rest_fox_min_di_degrees: float,
    roster_opponent_port: int | None,
    data_dir: str | None,
    fake: bool,
    seeds: tp.Sequence[int] | None,
    stocks: int | tp.Sequence[int],
    obs_specs: GameBatch,
    action_specs: Controller,
    misc_specs: tp.Sequence[SharedArraySpec],
    obs_written_events: list[Event],
    action_written_sems: list[Semaphore],
    stop_event: Event,
    completed_queue: mp.Queue,
    error_queue: mp.Queue,
):
  obs_alloc = alloc_from_specs(obs_specs)
  action_alloc = alloc_from_specs(action_specs)
  misc_attacher = SharedArrayAttacher(misc_specs)
  env = None
  try:
    obs_buffer = trajectory_buffer_from_struct(obs_alloc.arrays)
    assert len(obs_buffer) == env_runahead
    assert len(obs_written_events) == env_runahead

    game_batch_buffers = [
        GameBatchBuffer(game_batch) for game_batch in obs_buffer.slots]

    action_buffer = trajectory_buffer_from_struct(action_alloc.arrays)
    assert len(action_buffer) == env_runahead
    assert len(action_written_sems) == env_runahead

    episode_ids = misc_attacher.array((total_envs,), np.int64)
    rest_events = (None if all(p is None for p in (rest_reward_port, tipper_reward_port, knee_reward_port)) else
                   misc_attacher.array((env_runahead, total_envs), np.uint32))
    opponent_requests = (None if roster_opponent_port is None else
                         misc_attacher.array((total_envs,), np.int16))
    env = sim_env.SimBatchedEnvironment(
        num_envs=batch_size,
        players=players,
        stage=stages,
        max_frame_id=max_frame_id,
        interim_frames=interim_frames,
        rest_reward_port=rest_reward_port,
        tipper_reward_port=tipper_reward_port,
        knee_reward_port=knee_reward_port,
        randomize_ports=randomize_ports,
        rest_scripted_fox_di=rest_scripted_fox_di,
        rest_inactivity_grace=rest_inactivity_grace,
        rest_diagnostics=rest_diagnostics,
        rest_safe_ko=rest_safe_ko,
        rest_oracle_library=rest_oracle_library,
        rest_fox_min_di_degrees=rest_fox_min_di_degrees,
        roster_opponent_port=roster_opponent_port,
        opponent_requests=(None if opponent_requests is None else
                           opponent_requests[offset:offset + batch_size]),
        data_dir=data_dir,
        fake=fake,
        # Seed matches by global env index so sharding doesn't change games.
        seed_offset=offset,
        seeds=seeds,
        stocks=stocks,
    )
    env_slice = slice(offset, offset + batch_size)
    p1_slice = env_slice
    p2_slice = slice(total_envs + offset, total_envs + offset + batch_size)

    port_slices = {1: p1_slice, 2: p2_slice}

    # Seed the parent-visible GameBatch with the shard's starting state so the
    # first policy inference sees valid observations.
    local_reset = np.ones(batch_size, dtype=np.bool_)
    episode_ids[env_slice] = 0
    inputs = [] if capture_four_rest_wins else None
    wanted_stages = {stage.name for stage in stages} if capture_four_rest_wins or capture_four_tipper_wins else set()
    tape_ring = None
    tape_index = 0
    if capture_four_tipper_wins:
      pads = env._env._input_storage
      tape_ring = np.empty((max_frame_id + 123, *pads.shape), pads.dtype)
    first_games_left = batch_size

    index = 0

    while not stop_event.is_set():
      # The trajectory buffer knows the full batch size, and so can figure out
      # where to write p2's data just from p1's slice.
      env.write_current_game(
          game_batch_buffers[index],
          local_reset,
          env_slice=env_slice,
      )
      # Notify the parent env that obs have been written
      if rest_events is not None:
        rest_events[index, env_slice] = env.finish_tracker.events
      obs_written_events[index].set()

      # The parent has already copied actions into shared_action. This worker
      # consumes only its port-1 and port-2 slices, steps its local EnvBatch, and
      # writes results back into the same global GameBatch buffers.

      action_written_sems[index].acquire()

      if stop_event.is_set():
        break

      controllers = {
          port: slice_map(s, action_buffer.slots[index])
          for port, s in port_slices.items()
      }
      local_reset = env.advance(controllers)

      episode_ids[env_slice] = env.episode_ids
      completed_games = env.pop_completed_games()
      if tape_ring is not None:
        tape_ring[tape_index] = env._env._input_storage
        tape_index = (tape_index + 1) % len(tape_ring)
        for game in completed_games:
          if (game['stage'] in wanted_stages and game['stockout'] and game['tipper_kos'] == 4
              and game['winner_port'] == tipper_reward_port and game['starting_stocks'] == 4):
            # The reset frame belongs to neither match. Take exactly the
            # input frames since this individual lane's most recent reset.
            assert 0 < game['frames'] <= len(tape_ring)
            indices = np.arange(tape_index - game['frames'], tape_index) % len(tape_ring)
            game['replay_inputs'] = tape_ring[indices, game['env_id']]
            wanted_stages.remove(game['stage'])
        if not wanted_stages:
          tape_ring = None
      if inputs is not None:
        inputs.append(env._env._input_storage.copy())
        for game in completed_games:
          if game['episode_id'] != 0:
            continue
          first_games_left -= 1
          if (game['stage'] in wanted_stages and game['stockout'] and
              game['winner_port'] == rest_reward_port and game['rest_kos'] == 4):
            assert len(inputs) == game['frames']
            game['replay_inputs'] = np.stack([pads[game['env_id']] for pads in inputs])
            wanted_stages.remove(game['stage'])
        if first_games_left == 0 or not wanted_stages:
          inputs = None
      if completed_games:
        for game in completed_games:
          game['env_id'] += offset
        completed_queue.put(completed_games)

      index = (index + 1) % env_runahead
  except BaseException:
    error_queue.put(traceback.format_exc())
  finally:
    if env is not None:
      env.stop()
    obs_alloc.close()
    action_alloc.close()
    misc_attacher.close()
