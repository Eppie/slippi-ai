"""Single-process melee-sim-light environment adapter.

This module is the direct bridge from `melee_sim.EnvBatch` native buffers to the
slippi-ai `Game`/`Controller` structures used by policies. It owns the Python
API for a batched sim env, including stage and character-pool setup, reset
handling, terminal side-channel views, and conversion from native SoA buffers to
the libmelee-shaped observation nest.

There are two use modes. `current_state`/`step` preserve the familiar
port-keyed Dolphin env interface for tests and small tools. The high-throughput
path uses `write_current_game` and `step_encoded`: one reusable `GameBatch`
stores all port-1 perspectives followed by all port-2 perspectives, and policy
action buckets are decoded straight into the native action ring. That path avoids
rebuilding Python game objects during rollout and is what the JAX sim pipeline
uses.
"""

import collections
import contextlib
import dataclasses
import itertools
import typing as tp

import melee
import melee_sim
import numpy as np

from slippi_ai import dolphin, utils
from slippi_ai.envs import EnvOutput
from slippi_ai.sim_env.observations import (
    GameBatchBuffer, copy_controller_slice as _copy_controller_slice,
    game_for_port, GameBatch, build_trajectory_buffer, ItemSlotAssigner,
    item_order,
)
from slippi_ai.types import Buttons, Controller, Stick, reify_tuple_type


Port = int
Controllers = tp.Mapping[Port, Controller]

_SUPPORTED_PORTS = (1, 2)
_MELEE_TO_SIM_STAGE = {
    melee.Stage.FOUNTAIN_OF_DREAMS: melee_sim.Stage.FOUNTAIN_OF_DREAMS,
    melee.Stage.POKEMON_STADIUM: melee_sim.Stage.POKEMON_STADIUM,
    melee.Stage.YOSHIS_STORY: melee_sim.Stage.YOSHIS_STORY,
    melee.Stage.DREAMLAND: melee_sim.Stage.DREAM_LAND_N64,
    melee.Stage.BATTLEFIELD: melee_sim.Stage.BATTLEFIELD,
    melee.Stage.FINAL_DESTINATION: melee_sim.Stage.FINAL_DESTINATION,
}
SUPPORTED_STAGES = tuple(_MELEE_TO_SIM_STAGE)
# melee_sim.Character shares libmelee's integer ids (only some names differ),
# so the sim supports exactly the characters its enum lists.
SUPPORTED_CHARACTERS = tuple(
    melee.Character(int(character.value)) for character in melee_sim.Character)
# Accept both libmelee names (e.g. 'cptfalcon') and melee_sim names ('falcon').
_CHARACTER_BY_NAME = {
    character.name.lower(): character for character in SUPPORTED_CHARACTERS
}
_CHARACTER_BY_NAME.update({
    character.name.lower(): melee.Character(int(character.value))
    for character in melee_sim.Character
})

class SimStepInfo(tp.NamedTuple):
  terminal: np.ndarray
  step_t: int

# Frames in the native ring buffer. EnvBatch wraps its own cursor and we copy
# each published frame out before the next advance, so this doesn't need to
# span a rollout -- 1 is functionally sufficient. A small ring is also slightly
# faster than a large one, which doesn't fit in cache.
FRAME_BUFFER_LENGTH = 16


PlayerConfigs = tp.Mapping[int, dolphin.AI]
CharacterPool = str | tp.Sequence[melee.Character | str | int]


class SimBatchedEnvironment:
  """Batched melee_sim-backed environment using slippi-ai Game objects.

  The public env shape mirrors the Dolphin-backed envs: callers pass controller
  actions and receive `EnvOutput` objects. High-throughput paths should use
  `write_current_game` and `step_encoded` to avoid rebuilding per-port Python
  objects while still feeding the same policy-facing fields.
  """

  def __init__(
      self,
      num_envs: int,
      players: PlayerConfigs | tp.Sequence[PlayerConfigs] | None = None,
      *,
      frame_buffer_length: int = FRAME_BUFFER_LENGTH,
      stage: melee.Stage | tp.Sequence[melee.Stage] = melee.Stage.FINAL_DESTINATION,
      character_pool: CharacterPool | None = None,
      max_frame_id: int = -1,
      data_dir: str | None = None,
      fake: bool = False,
      seed_offset: int = 0,
      seeds: tp.Sequence[int] | None = None,
      stocks: int | tp.Sequence[int] = 4,
      ucf_cardinals_1_0: bool = False,
      stadium_transformations: bool = False,
      interim_frames: tp.Sequence[int] = (),
      record_pre_frames: bool = False,
      rest_reward_port: int | None = None,
      tipper_reward_port: int | None = None,
      knee_reward_port: int | None = None,
      randomize_ports: bool = False,
      rest_scripted_fox_di: bool = False,
      rest_inactivity_grace: int | None = None,
      rest_diagnostics: bool = False,
      rest_safe_ko: bool = False,
      rest_oracle_library: str | None = None,
      rest_fox_min_di_degrees: float = 0.,
      roster_opponent_port: int | None = None,
      opponent_requests: np.ndarray | None = None,
  ):
    self._num_envs = num_envs
    self._frame_buffer_length = frame_buffer_length
    self._max_frame_id = max_frame_id
    self._fake = fake
    self.num_steps = 1

    # The sim adapter currently exposes the singles shape used by the policy:
    # port 1 and port 2, no teams, one controlled character per port.
    if players is None:
      default_players = {
          1: dolphin.AI(melee.Character.FOX),
          2: dolphin.AI(melee.Character.FOX),
      }
      self._players_by_env = (default_players,) * self._num_envs
    elif isinstance(players, tp.Mapping):
      self._players_by_env = (players,) * self._num_envs
    else:
      self._players_by_env = tuple(players)
      if len(self._players_by_env) != self._num_envs:
        raise ValueError(f'players sequence must have length num_envs={self._num_envs}')
    self._players = self._players_by_env[0]
    self._ports = tuple(sorted(self._players))
    for player_map in self._players_by_env:
      if tuple(sorted(player_map)) != _SUPPORTED_PORTS:
        raise ValueError('SimBatchedEnvironment currently supports ports 1 and 2.')

    # `stage` can be one value for every lane or an explicit per-env list.
    if isinstance(stage, melee.Stage):
      stages = [stage] * self._num_envs
    else:
      stages = list(stage)
      if len(stages) != self._num_envs:
        raise ValueError(f'stage sequence must have length num_envs={self._num_envs}')
    for item in stages:
      if item not in SUPPORTED_STAGES:
        raise ValueError(f'SimBatchedEnvironment currently supports {SUPPORTED_STAGES}.')
    self._stage_by_env = np.asarray(stages, dtype=object)

    # Default to the explicit player matchup for each lane. If a pool is
    # supplied, cycle lanes through the ordered singles matchup matrix. Resets
    # keep each lane's initial matchup until we intentionally add randomized
    # reset-time assignment later.
    if character_pool is None:
      character_assignments = tuple(
          (
              _coerce_character(player_map[1].character),
              _coerce_character(player_map[2].character),
          )
          for player_map in self._players_by_env
      )
    else:
      if isinstance(character_pool, str):
        characters = tuple(
            _coerce_character(name.strip())
            for name in character_pool.split(',')
            if name.strip())
      else:
        characters = tuple(_coerce_character(character) for character in character_pool)
      pool = tuple(dict.fromkeys(characters))
      if not pool:
        raise ValueError('character pool must not be empty')
      unsupported = tuple(
          character for character in pool if character not in SUPPORTED_CHARACTERS)
      if unsupported:
        raise ValueError(
            f'unsupported sim character pool {pool!r}; '
            f'supported characters are {SUPPORTED_CHARACTERS}')
      matrix = tuple(itertools.product(pool, repeat=2))
      character_assignments = tuple(
          matrix[i % len(matrix)] for i in range(self._num_envs))

    # Seed with the global env index so a process-sharded batch plays out
    # identically to a single-process batch with the same configs. (Without an
    # explicit seed the native env seeds each match with its local lane index,
    # which differs across shardings.)
    if seeds is not None and len(seeds) != self._num_envs:
      raise ValueError('seeds must have one entry per environment')
    self._starting_stocks = np.broadcast_to(stocks, (num_envs,))
    if not np.issubdtype(self._starting_stocks.dtype, np.integer) or np.any(self._starting_stocks < 1):
      raise ValueError('starting stocks must be positive integers')
    match_configs = [
        melee_sim.MatchConfig(
            stage=_MELEE_TO_SIM_STAGE[stage],
            players=(
                melee_sim.PlayerConfig(
                    character=int(char_pair[0].value),
                    costume=_costume(player_map[1])),
                melee_sim.PlayerConfig(
                    character=int(char_pair[1].value),
                    costume=_costume(player_map[2])),
            ),
            max_frame=self._max_frame_id,
            seed=seed_offset + i if seeds is None else int(seeds[i]),
            stocks=int(self._starting_stocks[i]),
            # Slippi netplay/playback ships UCF 0.84; the sim's default enables
            # UCF 1.0 cardinals, which changes dash-back on perfect cardinals.
            ucf_cardinals_1_0_enabled=ucf_cardinals_1_0,
            # Older simulator builds only expose frozen Stadium.
            **({"stadium_transformations": True}
               if stadium_transformations and stage == melee.Stage.POKEMON_STADIUM else {}),
        )
        for i, (stage, char_pair, player_map) in enumerate(
            zip(self._stage_by_env, character_assignments, self._players_by_env))
    ]

    # EnvBatch owns and binds its native rollout ring. Python keeps views into
    # that storage and only writes controller actions / reads observations at
    # the current cursor.
    self._env = melee_sim.EnvBatch(
        batch_size=self._num_envs,
        length=self._frame_buffer_length,
        num_players=2,
        data_dir=data_dir,
        **({"record_pre_frames": True} if record_pre_frames else {}),
    )
    self._randomize_ports = randomize_ports
    # A roster opponent's character can change per lane between games: the
    # trainer writes the wanted character into opponent_requests and a lane
    # picks it up when its game finishes.
    self._roster_opponent = None if roster_opponent_port is None else roster_opponent_port - 1
    self._opponent_requests = opponent_requests
    if self._roster_opponent is not None:
      if randomize_ports or self._roster_opponent not in (0, 1):
        raise ValueError('Per-lane opponent changes need fixed ports and an opponent in port 1 or 2')
      if opponent_requests is not None and len(opponent_requests) != num_envs:
        raise ValueError('opponent_requests must have one entry per environment')
      self._match_configs = list(match_configs)
      self._opponent_chars = np.array(
          [int(m.players[self._roster_opponent].character) for m in match_configs], np.int16)
    if randomize_ports:
      # Keep policy roles fixed while the actual fighter slots, controller
      # priority and stage spawns follow the physical match configuration.
      self._port_configs = [(m, dataclasses.replace(m, players=m.players[::-1], viewpoint_player=1))
                            for m in match_configs]
      self._port_rngs = [np.random.default_rng([int(m.seed), 60493]) for m in match_configs]
      self._draw_ports(range(self._num_envs))
    else:
      self._env.configure_matches(match_configs)
    self._env.reset_all()
    self.rest_tracker = None
    self.tipper_tracker = None
    self.knee_tracker = None
    if sum(p is not None for p in (rest_reward_port, tipper_reward_port, knee_reward_port)) > 1:
      raise ValueError("Select one finish reward per learner")
    if tipper_reward_port is not None:
      from slippi_ai.sim_env.tipper_reward import TipperTracker
      self.tipper_tracker = TipperTracker(self._env.current_frame, self._env.record_damage_hits(),
                                          tipper_reward_port, randomize_ports)
    if knee_reward_port is not None:
      from slippi_ai.sim_env.knee_reward import KneeTracker
      self.knee_tracker = KneeTracker(self._env.current_frame, self._env.record_damage_hits(),
                                      knee_reward_port, randomize_ports)
    self.throw_defense = None
    self.rest_oracle = None
    if rest_reward_port is not None:
      from slippi_ai.sim_env.rest_reward import RestTracker, ThrowDefense
      self.rest_tracker = RestTracker(self._env.current_frame, self._env.hit_credit(),
                                      rest_reward_port, self._env.record_throw_di(),
                                      np.array([melee.stages.EDGE_POSITION[s] for s in stages]),
                                      inactivity_grace=rest_inactivity_grace, role_ordered=randomize_ports,
                                      diagnostics=rest_diagnostics, safe_ko=rest_safe_ko)
      if rest_scripted_fox_di:
        _, opponents = self.rest_tracker.players(self._env.current_frame)
        if not np.all(opponents['char_id'] == melee.Character.FOX.value):
          raise ValueError('Scripted throw DI requires Fox in every opponent lane')
        self.throw_defense = ThrowDefense([m.seed for m in match_configs], min_degrees=rest_fox_min_di_degrees)

    self.finish_tracker = self.tipper_tracker or self.knee_tracker or self.rest_tracker

    # Previous-controller observations are policy-visible, so they live beside
    # the native env and are reset for lanes as games finish.
    self._last_controllers = {
        port: neutral_controllers(self._num_envs) for port in self._ports
    }

    self._last_step_info = SimStepInfo(
        terminal=np.zeros(self._num_envs, dtype=melee_sim.terminal_dtype()),
        step_t=-1,
    )
    self._episode_ids = np.zeros(self._num_envs, dtype=np.int64)
    self._completed_games: list[dict[str, tp.Any]] = []
    self._interim_frames = frozenset(interim_frames)
    self._initial_frames_elapsed = 0
    self._interim_scores = {}

    # Reusable policy-facing observation tree for the high-throughput path.
    # TODO: this is only used in test_sim_env.py and should be removed
    game_batch = utils.map_single_structure(
        lambda dtype: np.empty([self._num_envs * 2], dtype=dtype),
        reify_tuple_type(GameBatch),
    )
    self._game_batch_buffer = GameBatchBuffer(game_batch)
    # Policy item slots follow the replay parser's allocator; see
    # observations.ItemSlotAssigner.
    self._item_assigners = [ItemSlotAssigner() for _ in range(self._num_envs)]

    if rest_oracle_library:
      if self.rest_tracker is None or randomize_ports or fake:
        raise ValueError('Rest oracle requires a native match with a fixed Puff port')
      from slippi_ai.sim_env.rest_oracle import RestOracle
      self.rest_oracle = RestOracle(self._env, self.rest_tracker, rest_oracle_library)

  def stop(self):
    if self.rest_oracle is not None:
      self.rest_oracle.close()
    self._env.close()

  def _draw_ports(self, ids):
    # Config rows are consumed on reset. The terminal observation still
    # contains the old game's viewpoint and physical winner.
    configs = [self._port_configs[i][self._port_rngs[i].integers(2)] for i in ids]
    self._env.configure_matches(configs, env_ids=ids)

  def current_state(self, needs_reset: np.ndarray | None = None) -> EnvOutput:
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_) if needs_reset is None else needs_reset
    return EnvOutput(
        gamestates={
            port: game_for_port(
                self._env.current_frame, port, self._last_controllers, role_ordered=self._randomize_ports)
            for port in self._ports
        },
        needs_reset=np.asarray(needs_reset, dtype=np.bool_),
    )

  @property
  def game_batch_buffers(self) -> GameBatchBuffer:
    return self._game_batch_buffer

  def write_current_game(
      self,
      game_batch: GameBatchBuffer,
      needs_reset: np.ndarray | None = None,
      *,
      env_slice: slice | None = None,  # overridden when inside an MP env
  ):
    """Write the current sim observation into reusable policy input buffers."""
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_) if needs_reset is None else needs_reset
    if env_slice is None:
      env_slice = slice(0, self._num_envs)
    frame = self._env.current_frame
    game_batch.fill_slice(
        frame,
        needs_reset,
        env_slice,
        self._last_controllers,
        item_order=item_order(self._item_assigners, frame['items']),
        role_ordered=self._randomize_ports,
    )

  def reset(self, env_ids: tp.Sequence[int] | np.ndarray | None = None) -> np.ndarray:
    ids = np.arange(self._num_envs, dtype=np.int64) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
    if np.any(ids < 0) or np.any(ids >= self._num_envs):
      raise ValueError('env_ids contains an out-of-range env index')
    if self._randomize_ports:
      self._draw_ports(ids)
    self._env.reset_matches(ids)
    self._finish_reset(ids)
    needs_reset = np.zeros(self._num_envs, dtype=np.bool_)
    needs_reset[ids] = True
    if self.rest_tracker is not None:
      self.rest_tracker.advance(self._env.current_frame, self._env.hit_credit(), needs_reset)
    elif self.finish_tracker is not None:
      self.finish_tracker.advance(self._env.current_frame, needs_reset)
    return needs_reset

  def _finish_reset(self, ids: np.ndarray):
    """Episode bookkeeping for envs whose matches were just reset."""
    self._episode_ids[ids] += 1
    for env_id in ids:
      self._item_assigners[env_id].reset()
    if ids.size:
      neutral = neutral_controllers(ids.size)
      for port in self._ports:
        _copy_controller_slice(
            self._last_controllers[port], neutral, ids)

  @property
  def buffers(self):
    return self._env.buffers

  @property
  def cursor(self) -> int:
    return self._env.t

  @property
  def stages(self) -> np.ndarray:
    return self._stage_by_env.copy()

  @property
  def last_step_info(self) -> SimStepInfo:
    return self._last_step_info

  @property
  def episode_ids(self) -> np.ndarray:
    return self._episode_ids

  def pop_completed_games(self) -> list[dict[str, tp.Any]]:
    completed_games = self._completed_games
    self._completed_games = []
    return completed_games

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

  def advance(self, controllers: Controllers):
    action = self._env.current_action_frame
    for player_index, port in enumerate(self._ports):
      controller = controllers[port]
      if self.throw_defense is not None and port == 2-self.rest_tracker.port:
        puff, fox = self.rest_tracker.players(self._env.current_frame)
        controller = self.throw_defense.apply(controller, puff, fox)
      player = action['players'][:, int(player_index)]
      player['main_stick_x'][:] = controller.main_stick.x
      player['main_stick_y'][:] = controller.main_stick.y
      player['c_stick_x'][:] = controller.c_stick.x
      player['c_stick_y'][:] = controller.c_stick.y
      player['shoulder'][:] = controller.shoulder
      for name in Buttons._fields:
        player['buttons'][name][:] = getattr(controller.buttons, name)
      _copy_controller_slice(
          self._last_controllers[port],
          controller,
          slice(None),
      )
    if self._randomize_ports:
      swapped = self._env.current_frame['viewpoint_player'] == 1
      pads = action['players']
      pads[swapped, :2] = pads[swapped, 1::-1]
    if self._fake:
      needs_reset = np.zeros(self._num_envs, dtype=np.bool_)
      return needs_reset

    # Resets are deferred by one step: a finishing lane publishes its terminal
    # frame (with the game-ending reward intact), then resets on the next
    # advance, publishing the new episode's entry frame flagged is_resetting.
    if self.rest_oracle is not None:
      self.rest_oracle.apply(self._last_controllers[self.rest_tracker.port + 1])
    is_resetting, terminal = self._env.step_and_reset()
    terminal = terminal.copy()
    self._last_step_info = SimStepInfo(terminal=terminal, step_t=self._env.t - 1)
    if self.rest_tracker is not None:
      self.rest_tracker.advance(self._env.current_frame, self._env.hit_credit(), is_resetting)
    elif self.finish_tracker is not None:
      self.finish_tracker.advance(self._env.current_frame, is_resetting)
    if self.rest_oracle is not None:
      self.rest_oracle.confirm(is_resetting)
    if self._interim_frames:
      # The native frame buffer wraps. Count advances from the initial reset
      # separately and record only lanes still playing their first game.
      self._initial_frames_elapsed += 1
      if self._initial_frames_elapsed in self._interim_frames:
        frame = self._env.current_frame
        for lane in np.flatnonzero((self._episode_ids == 0) & ~is_resetting):
          assert int(frame['frame_id'][lane]) + 123 == self._initial_frames_elapsed
          self._interim_scores.setdefault(int(lane), {})[self._initial_frames_elapsed] = (
              _score_position(frame['slots'][lane]))
    self._record_completed_games(terminal, self._env.current_frame)
    ids = np.flatnonzero(is_resetting)
    if ids.size:
      self._finish_reset(ids)
    return is_resetting

  def _record_completed_games(self, terminal: np.ndarray, frame: np.ndarray):
    done_ids = np.flatnonzero(terminal['done'])
    if done_ids.size == 0:
      return
    for env_id in done_ids:
      env_id = int(env_id)
      position = _score_position(frame['slots'][env_id])
      terminal_row = terminal[env_id]
      stage = self._stage_by_env[env_id]
      self._completed_games.append({
          'env_id': env_id,
          'episode_id': int(self._episode_ids[env_id]),
          'stage': stage.name,
          'stage_id': int(stage.value),
          'frame_id': int(terminal_row['frame_id']),
          'frames': max(0, int(terminal_row['frame_id']) + 123),
          'starting_stocks': int(self._starting_stocks[env_id]),
          **position,
          'match_ended': bool(terminal_row['match_ended']),
          'stockout': bool(terminal_row['stockout']),
          'max_frame_reached': bool(terminal_row['max_frame_reached']),
      })
      if self._roster_opponent is not None:
        self._completed_games[-1]['opponent_character'] = melee.Character(
            int(self._opponent_chars[env_id])).name
      if self._interim_frames and self._episode_ids[env_id] == 0:
        self._completed_games[-1]['interim_scores'] = self._interim_scores.pop(env_id, {})
      if self.rest_tracker is not None:
        game = self._completed_games[-1]
        if self.rest_oracle is not None:
          game['assisted_rest_frames'] = self.rest_oracle.frames[env_id].copy()
        if self._randomize_ports:
          game['puff_port'] = self.rest_tracker.physical_port(env_id)
        game['rest_foul'] = bool(self.rest_tracker.fouled[env_id])
        game['rest_kos'] = int(self.rest_tracker.rest_kos[env_id])
        game['upthrows'] = self.rest_tracker.throws[env_id]
        game['fox_deaths'] = self.rest_tracker.deaths[env_id]
        game['rest_ko_pre_hit'] = self.rest_tracker.rest_ko_pre_hit[env_id]
        if self.rest_tracker.diagnostics is not None:
          game['rest_diagnostics'] = self.rest_tracker.diagnostics.result(env_id)
        self.rest_tracker.finish(env_id, game['winner_port'])
        if self.rest_tracker.safe_finish is not None:
          game['safe_rest_kos'] = int(self.rest_tracker.safe_finish.count[env_id])
      elif self.finish_tracker is not None:
        learner_slot = self.finish_tracker.learner_slot
        port = int(frame['slots'][env_id, learner_slot]['source_player']) + 1
        self.finish_tracker.finish(env_id, self._completed_games[-1], port)
    if self._randomize_ports:
      self._draw_ports(done_ids)
    if self._roster_opponent is not None and self._opponent_requests is not None:
      self._apply_opponent_requests(done_ids)

  def _apply_opponent_requests(self, done_ids: np.ndarray):
    """Finished lanes take their requested opponent character for the next game.

    Config rows are consumed on reset, which follows on the next advance.
    """
    wanted = self._opponent_requests[done_ids]
    change = (wanted >= 0) & (wanted != self._opponent_chars[done_ids])
    ids = done_ids[change]
    if not ids.size:
      return
    k = self._roster_opponent
    configs = []
    for env_id, char in zip(ids, wanted[change]):
      if _coerce_character(int(char)) not in SUPPORTED_CHARACTERS:
        raise ValueError(f'unsupported requested opponent character {int(char)}')
      old = self._match_configs[env_id]
      players = list(old.players)
      players[k] = dataclasses.replace(players[k], character=int(char))
      self._match_configs[env_id] = dataclasses.replace(old, players=tuple(players))
      configs.append(self._match_configs[env_id])
    self._env.configure_matches(configs, env_ids=ids)
    self._opponent_chars[ids] = wanted[change]


def _score_position(slots):
  # The simulator can remove a player on the last-stock frame.
  players = []
  for source in (0, 1):
    slot = _slot_for_source_or_none(slots, source)
    players.append((0, 0.) if slot is None else (int(slot['stocks']), float(slot['percent'])))
  stocks, percents = zip(*players)
  ranks = [(stock, -percent) for stock, percent in players]
  winner = None if ranks[0] == ranks[1] else (1 if ranks[0] > ranks[1] else 2)
  return dict(stocks=stocks, percents=percents, winner_port=winner)

class CompatSimBatchedEnvironment(SimBatchedEnvironment):
  """Presents an interface compatible with slippi_ai.envs.BatchedEnvironment"""

  def __init__(
      self,
      num_envs: int,
      players: PlayerConfigs | tp.Sequence[PlayerConfigs] | None = None,
      *,
      frame_buffer_length: int = FRAME_BUFFER_LENGTH,
      stage: melee.Stage | tp.Sequence[melee.Stage] = melee.Stage.FINAL_DESTINATION,
      character_pool: CharacterPool | None = None,
      max_frame_id: int = -1,
      data_dir: str | None = None,
      fake: bool = False,
      seed_offset: int = 0,
      stocks: int = 4,
      ucf_cardinals_1_0: bool = False,
      record_pre_frames: bool = False,
  ):
    super().__init__(
        num_envs=num_envs,
        record_pre_frames=record_pre_frames,
        players=players,
        frame_buffer_length=frame_buffer_length,
        stage=stage,
        character_pool=character_pool,
        max_frame_id=max_frame_id,
        data_dir=data_dir,
        fake=fake,
        seed_offset=seed_offset,
        stocks=stocks,
        ucf_cardinals_1_0=ucf_cardinals_1_0,
    )

    # Old (slower) async interface.
    # Match the existing env push/pop contract by seeding an initial observation.
    self._output_queue = collections.deque([
        self.current_state(needs_reset=np.ones(self._num_envs, dtype=np.bool_))
    ])

  @contextlib.contextmanager
  def run(self):
    try:
      yield self
    finally:
      self.stop()

  def reset(self, env_ids: tp.Sequence[int] | np.ndarray | None = None) -> EnvOutput:
    needs_reset = super().reset(env_ids)
    return self.current_state(needs_reset=needs_reset)

  def push(self, controllers: Controllers):
    self._output_queue.append(self.step(controllers))

  def pop(self) -> EnvOutput:
    return self._output_queue.popleft()

  def peek(self) -> EnvOutput:
    return self._output_queue[0]

  def step(self, controllers: Controllers) -> EnvOutput:
    needs_reset = self.advance(controllers)
    return self.current_state(needs_reset=needs_reset)

  def multi_step(self, controllers: list[Controllers]) -> list[EnvOutput]:
    return [self.step(c) for c in controllers]


# We use two different subclasses to avoid type signature clash on push/pop
class AsyncSimBatchedEnvironment(SimBatchedEnvironment):
  """Synchronously implements new async interface."""

  def __init__(
      self,
      num_envs: int,
      players: PlayerConfigs | tp.Sequence[PlayerConfigs] | None = None,
      *,
      frame_buffer_length: int = FRAME_BUFFER_LENGTH,
      stage: melee.Stage | tp.Sequence[melee.Stage] = melee.Stage.FINAL_DESTINATION,
      character_pool: CharacterPool | None = None,
      max_frame_id: int = -1,
      data_dir: str | None = None,
      fake: bool = False,
      runahead: int = 0,  # number of extra actions that can be pushed
      seeds: tp.Sequence[int] | None = None,
      stocks: int | tp.Sequence[int] = 4,
      interim_frames: tp.Sequence[int] = (),
      rest_reward_port: int | None = None,
      tipper_reward_port: int | None = None,
      knee_reward_port: int | None = None,
      randomize_ports: bool = False,
      rest_scripted_fox_di: bool = False,
      rest_inactivity_grace: int | None = None,
      rest_diagnostics: bool = False,
      rest_safe_ko: bool = False,
      rest_fox_min_di_degrees: float = 0.,
      roster_opponent_port: int | None = None,
  ):
    self.opponent_requests = (None if roster_opponent_port is None else
                              np.full(num_envs, -1, np.int16))
    # The native ring doesn't need to span a rollout: EnvBatch wraps its cursor
    # on its own (carrying the current observation to slot 0), we only ever
    # read `current_frame`, and each published frame is copied into
    # `_trajectory_buffer` before the next advance. The length therefore only
    # sets how often the cursor wraps, so it just needs headroom over the
    # runahead. Sizing it by rollout length instead costs ~1KB of resident
    # memory per env-frame for nothing: 3.5 GiB at 512 envs x 7200 steps.
    frame_buffer_length = max(frame_buffer_length, runahead + 2)

    super().__init__(
        num_envs=num_envs,
        players=players,
        frame_buffer_length=frame_buffer_length,
        stage=stage,
        character_pool=character_pool,
        max_frame_id=max_frame_id,
        data_dir=data_dir,
        fake=fake,
        seeds=seeds,
        stocks=stocks,
        interim_frames=interim_frames,
        rest_reward_port=rest_reward_port,
        tipper_reward_port=tipper_reward_port,
        knee_reward_port=knee_reward_port,
        randomize_ports=randomize_ports,
        rest_scripted_fox_di=rest_scripted_fox_di,
        rest_inactivity_grace=rest_inactivity_grace,
        rest_diagnostics=rest_diagnostics,
        rest_safe_ko=rest_safe_ko,
        rest_fox_min_di_degrees=rest_fox_min_di_degrees,
        roster_opponent_port=roster_opponent_port,
        opponent_requests=self.opponent_requests,
    )

    self._needs_reset = np.ones(self._num_envs, dtype=np.bool_)

    # New async interface
    self._capacity = runahead + 1
    self._rest_event_ring = (None if self.finish_tracker is None else
                             np.zeros((self._capacity, num_envs), np.uint32))
    self._read_index = 0
    self._write_index = 0
    self._pushed_minus_popped = 1
    self._trajectory_buffer = build_trajectory_buffer(
        GameBatch,
        batch_size=num_envs * 2,
        rollout_length=self._capacity,
    )
    self._game_batch_buffers = [
        GameBatchBuffer(game_batch)
        for game_batch in self._trajectory_buffer.slots
    ]
    self.write_current_game(
        self._game_batch_buffers[self._write_index], self._needs_reset)

  def pop(self) -> GameBatch:
    self._pushed_minus_popped -= 1
    if self._pushed_minus_popped < 0:
      raise RuntimeError('not enough actions pushed')

    obs = self._trajectory_buffer.slots[self._read_index]
    if self._rest_event_ring is not None:
      self.current_rest_events = self._rest_event_ring[self._read_index]
    self._read_index = (self._read_index + 1) % self._capacity
    return obs

  def push(self, controllers: Controllers):
    self._pushed_minus_popped += 1
    if self._pushed_minus_popped > self._capacity:
      raise RuntimeError('too many actions pushed')

    self._needs_reset = self.advance(controllers)
    self._write_index = (self._write_index + 1) % self._capacity
    if self._rest_event_ring is not None:
      self._rest_event_ring[self._write_index] = self.finish_tracker.events
    self.write_current_game(
        self._game_batch_buffers[self._write_index], self._needs_reset)

  def peek(self) -> GameBatch:
    if not (self._pushed_minus_popped > 0):
      raise RuntimeError('no observations available')
    if self._rest_event_ring is not None:
      self.current_rest_events = self._rest_event_ring[self._read_index]
    return self._trajectory_buffer.slots[self._read_index]


def neutral_controllers(batch_size: int) -> Controller:
  shape = (int(batch_size),)
  return Controller(
      main_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      c_stick=Stick(
          x=np.full(shape, 0.5, dtype=np.float32),
          y=np.full(shape, 0.5, dtype=np.float32),
      ),
      shoulder=np.zeros(shape, dtype=np.float32),
      buttons=Buttons(**{
          name: np.zeros(shape, dtype=np.bool_)
          for name in Buttons._fields
      }),
  )


def _slot_for_source(slots: np.ndarray, source_player: int) -> np.ndarray:
  for slot_index in range(slots.shape[1]):
    slot = slots[:, slot_index]
    present = slot['present'].astype(np.bool_)
    source = slot['source_player']
    if np.all((~present) | (source == int(source_player))) and np.any(present):
      return slot
  raise RuntimeError(f'melee_sim gamestate did not contain source player {source_player}')


def _slot_for_source_or_none(slots: np.ndarray, source_player: int):
  """One env's slot for a source player, or None if that player is gone."""
  for slot in slots:
    if slot['present'] and int(slot['source_player']) == int(source_player):
      return slot
  return None


def _costume(player: dolphin.Player) -> int:
  """Costume index for a player config; the sim defaults to 0."""
  costume = getattr(player, 'costume', None)
  return 0 if costume is None else int(costume)


def _coerce_character(character) -> melee.Character:
  if isinstance(character, melee.Character):
    return character
  if isinstance(character, str):
    try:
      return _CHARACTER_BY_NAME[character.lower()]
    except KeyError as exc:
      raise ValueError(f'unsupported character {character!r}') from exc
  return melee.Character(character)
