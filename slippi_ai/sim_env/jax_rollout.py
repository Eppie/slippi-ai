"""JAX rollout assembly for single-process melee-sim-light envs.

The generic evaluator path builds slippi-ai Game/controller Python objects once
per port per frame. This worker uses
`SimBatchedEnvironment.current_game_batch()` and `step_encoded()` instead: one
reusable observation tree is filled from native sim buffers, JAX samples both
port perspectives, and the resulting trajectory is split back into the port
entries expected by the learner.
"""

import collections
import contextlib
import itertools
import logging
import time
import typing as tp

import jax
import jax.numpy as jnp
import melee
import numpy as np

from slippi_ai import eval_lib
from slippi_ai import reward
from slippi_ai import sim_env
from slippi_ai import utils
from slippi_ai.sim_env.observations import build_trajectory_buffer
from slippi_ai.controller_heads import SampleOutputs
from slippi_ai.evaluators import (
    Port, Timings, Trajectory, RolloutMetrics, AbstractRolloutWorker)
from slippi_ai.jax.jax_utils import fast_map, slice_map, jit
from slippi_ai.policies import Platform

T = tp.TypeVar('T')

Agent = eval_lib.DelayedAgent | eval_lib.AsyncDelayedAgent

class AgentInfo(tp.NamedTuple):
  agent: Agent
  ports: tuple[Port, ...]
  env_slice: tp.Any  # slice or a fixed array of player indices
  env_to_port_slices: tuple[tp.Any, ...]
  agent_to_port_slices: tuple[slice, ...]
  controller_indices: tp.Optional[tuple[np.ndarray | slice, ...]] = None
  learnable: bool = True
  # Adaptive roster only: the lane each agent slot currently plays (-1: idle).
  slots: tp.Optional[np.ndarray] = None
  # buffer: _TrajectoryStateBuffer

def jax_stack(list_of_trees: list[T]) -> T:
  """Stack a list of pytrees into a single pytree with an extra leading axis."""
  print('tracing jax_stack')
  return utils.map_nt(lambda *xs: jnp.stack(xs, axis=0), *list_of_trees)

jax_stack_cpu = jit(jax_stack, backend='cpu')
jax_stack_gpu = jit(jax_stack)

class JaxSimRolloutWorker(AbstractRolloutWorker):
  """RolloutWorker-compatible adapter for JAX policies on one sim batch."""

  ports: tuple[Port, Port] = (1, 2)

  def __init__(
      self,
      *,
      agent_kwargs: tp.Mapping[int | tuple[int, ...], dict],
      dolphin_kwargs: tp.Union[dict, tp.Sequence[dict]],
      num_envs: int,
      rollout_length: int,
      per_agent_outputs: bool = True,
      use_fake_envs: bool = False,
      async_envs: bool = False,
      inner_batch_size: tp.Optional[int] = None,
      # NOTE: if copy_data is False, calling rollout a second time invalidates
      # the first rollout's trajectory data.
      copy_data: bool = True,
      keep_agent_outputs_on_device: bool = True,
      keep_frozen_logits: bool = True,
      pool_archive=None,
      pool_layout=None,
      frozen_groups: tp.Optional[tp.Sequence[tuple[int, dict]]] = None,
      trainable_roster_group: tp.Optional[int] = None,
      # Adaptive roster: every frozen opponent is built with this many slots
      # and lanes move between opponents at game boundaries.
      roster_capacity: tp.Optional[int] = None,
      roster_characters: tp.Optional[tp.Sequence[melee.Character]] = None,
      seeds: tp.Optional[tp.Sequence[int]] = None,
      max_frames: tp.Optional[int] = None,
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
  ):
    self._num_envs = num_envs
    self._num_players = self._num_envs * len(self.ports)
    self._roster = None
    self._rollout_length = rollout_length
    self._finish_events_key = ("tipper_events" if tipper_reward_port is not None else
                               "knee_events" if knee_reward_port is not None else
                               "rest_events" if rest_reward_port is not None else None)
    self._per_agent_outputs = per_agent_outputs
    self._copy_data = copy_data
    self._keep_agent_outputs_on_device = keep_agent_outputs_on_device

    self._batch_slice_by_port = {
        port: slice(i * self._num_envs, (i + 1) * self._num_envs)
        for i, port in enumerate(self.ports)
    }
    if isinstance(dolphin_kwargs, dict):
      dolphin_kwargs = [dolphin_kwargs.copy() for _ in range(self._num_envs)]
    elif self._num_envs != len(dolphin_kwargs):
      raise ValueError(
          f'num_envs={self._num_envs} does not match '
          f'{len(dolphin_kwargs)} dolphin kwargs entries.')
    else:
      dolphin_kwargs = list(dolphin_kwargs)


    self._agents: list[AgentInfo] = []
    self._port_to_agent: dict[Port, Agent] = {}
    given_ports = set[Port]()

    self.pool = None
    if pool_layout is not None:
      from slippi_ai.sim_env.opponent_pool import FrozenPoolAgent
      if num_envs != pool_layout.num_envs or set(agent_kwargs) != {(1, 2)}:
        raise ValueError('Pool layout requires one merged current-policy agent')
      kwargs = agent_kwargs[(1, 2)]
      current = eval_lib.build_delayed_agent(
          console_delay=0, batch_size=2 * pool_layout.learner_envs, **kwargs)
      frozen_envs = pool_layout.env_indices(frozen=True)
      frozen_kwargs = kwargs.copy()
      if isinstance(kwargs.get('name'), (list, tuple)):
        if len(set(kwargs['name'])) != 1:
          raise ValueError('The initial opponent pool supports a single conditioned name')
        frozen_kwargs['name'] = [kwargs['name'][0]] * (2 * pool_layout.frozen_per_port)
      self.pool = FrozenPoolAgent(
          pool_archive, frozen_kwargs, 2 * pool_layout.frozen_per_port,
          np.concatenate(frozen_envs),
          np.r_[np.full(len(frozen_envs[0]), 2), np.full(len(frozen_envs[1]), 1)])
      self._port_to_agent[1] = current
      for frozen, agent in [(False, current), (True, self.pool)]:
        indices = pool_layout.env_indices(frozen)
        count = len(indices[0])
        self._agents.append(AgentInfo(
            agent=agent, ports=(1, 2),
            env_slice=pool_layout.player_indices(frozen),
            env_to_port_slices=(indices[0], num_envs + indices[1]),
            agent_to_port_slices=(slice(0, count), slice(count, 2 * count)),
            controller_indices=indices, learnable=not frozen))
      given_ports.update(self.ports)

    for ports, kwargs in (agent_kwargs.items() if pool_layout is None else []):
      if isinstance(ports, int):
        ports = (ports,)

      for port in ports:
        if port not in self.ports:
          raise ValueError(f'Invalid port {port} in agent_kwargs, expected one of {self.ports}')
        if port in given_ports:
          raise ValueError(f'Multiple entries for port {port} in agent_kwargs')
        given_ports.add(port)

      for p1, p2 in zip(ports, ports[1:]):
        if p2 != p1 + 1:
          raise ValueError(f'Agent ports must be consecutive, got {ports}')

      # TODO: use agent's observation_config
      # TODO: check that agent's character matches the env
      agent = eval_lib.build_delayed_agent(
          console_delay=0,
          batch_size=len(ports) * self._num_envs,
          **kwargs)
      self._port_to_agent[ports[0]] = agent
      if rollout_length % agent.batch_steps != 0:
        raise ValueError(f'agent batch steps ({agent.batch_steps}) must divide rollout length ({rollout_length})')

      start_index = (ports[0] - 1)  # ports are 1-indexed
      end_index = start_index + len(ports)
      env_slice = slice(
          start_index * self._num_envs,
          end_index * self._num_envs,
      )

      env_to_port_slices = tuple(
          slice((port - 1) * self._num_envs, port * self._num_envs)
          for port in ports
      )

      agent_to_port_slices = tuple(
          slice(i * self._num_envs, (i + 1) * self._num_envs)
          for i in range(len(ports))
      )

      self._agents.append(AgentInfo(
          agent=agent,
          ports=ports,
          env_slice=env_slice,
          env_to_port_slices=env_to_port_slices,
          agent_to_port_slices=agent_to_port_slices,
      ))

    if trainable_roster_group is not None and (
        frozen_groups is None or not 0 <= trainable_roster_group < len(frozen_groups)
        or not per_agent_outputs):
      raise ValueError('A trainable roster group requires per-agent trajectories and a valid index')
    if frozen_groups is not None:
      if len(given_ports) != 1 or sum(n for n, _ in frozen_groups) != num_envs:
        raise ValueError('A frozen roster must cover every lane opposite a single learner')
      opponent_port = 3 - next(iter(given_ports))
      opponent_offset = (opponent_port - 1) * num_envs
      start = 0
      if roster_capacity is not None:
        capacity = min(roster_capacity, num_envs)
        if (trainable_roster_group is not None or randomize_ports or roster_characters is None
            or len(set(roster_characters)) != len(frozen_groups)
            or any(count > capacity for count, _ in frozen_groups)):
          raise ValueError('An adaptive roster needs frozen opponents with distinct characters, '
                           'fixed ports and lane counts within the capacity')
        self._roster = dict(
            offset=opponent_offset, port=opponent_port, capacity=capacity, checked=False,
            chars=np.array([int(c.value) for c in roster_characters], np.int16),
            lane_group=np.empty(num_envs, np.int64), lane_slot=np.empty(num_envs, np.int64),
            request=np.empty(num_envs, np.int64), slots=[], indices=[],
            rng=np.random.default_rng(0 if seeds is None else int(seeds[0])))
      for index, (count, kwargs) in enumerate(frozen_groups):
        if count < 1:
          raise ValueError('Each frozen opponent must have at least one lane')
        learnable = index == trainable_roster_group
        if not keep_frozen_logits and not learnable:
          kwargs = dict(kwargs, jax=dict(kwargs.get('jax', {}), return_logits=False))
        if self._roster is not None:
          capacity = self._roster['capacity']
          kwargs = dict(kwargs, name=[kwargs['name'][0]] * capacity)
          agent = eval_lib.build_delayed_agent(console_delay=0, batch_size=capacity, **kwargs)
          lanes = np.arange(start, start + count)
          slots = np.full(capacity, -1, np.int64)
          slots[:count] = lanes
          # Idle slots read lane 0 so every slot always has a valid observation.
          indices = np.full(capacity, opponent_offset, np.int64)
          indices[:count] = opponent_offset + lanes
          self._roster['lane_group'][lanes] = index
          self._roster['request'][lanes] = index
          self._roster['lane_slot'][lanes] = np.arange(count)
          self._roster['slots'].append(slots)
          self._roster['indices'].append(indices)
          self._agents.append(AgentInfo(
              agent=agent, ports=(opponent_port,), env_slice=indices, env_to_port_slices=(indices,),
              agent_to_port_slices=(slice(0, capacity),), controller_indices=(slots,),
              learnable=False, slots=slots))
          start += count
          continue
        agent = eval_lib.build_delayed_agent(console_delay=0, batch_size=count, **kwargs)
        if learnable:
          self._port_to_agent[opponent_port] = agent
        lane = slice(start, start + count)
        perspective = slice(opponent_offset + start, opponent_offset + start + count)
        self._agents.append(AgentInfo(
            agent=agent, ports=(opponent_port,), env_slice=perspective, env_to_port_slices=(perspective,),
            agent_to_port_slices=(slice(0, count),), controller_indices=(lane,), learnable=learnable))
        start += count
      given_ports.add(opponent_port)
    if given_ports != set(self.ports):
      raise ValueError(f'Got agent kwargs for ports {given_ports}, expected {self.ports}')
    for info in self._agents:
      if rollout_length % info.agent.batch_steps:
        raise ValueError('Every agent batch_steps must divide rollout_length')

    # Initialize prev_agent_outputs queues with a single dummy action
    self._prev_agent_outputs = collections.deque[list[SampleOutputs]]()
    self._prev_agent_outputs.append([
        agent_info.agent.dummy_sample_outputs
        for agent_info in self._agents
    ])

    # Translate the Dolphin-style environment config into the smaller sim env
    # config. The sim path still accepts the same high-level launch config as
    # the generic rollout worker.
    dolphin_kwargs_0 = dolphin_kwargs[0]
    stages = [kwargs['stage'] for kwargs in dolphin_kwargs]
    if any(stage is melee.Stage.RANDOM_STAGE for stage in stages):
      stages = list(itertools.islice(
          itertools.cycle(sim_env.SUPPORTED_STAGES),
          self._num_envs,
      ))

    # Get the environment to run ahead as much as possible.
    # Because we push env states to the agents once per main loop iteration,
    # we need to leave each agent with at least batch_steps - 1 actions in its
    # buffer. This ensures that the agent will have enough env states pushed to
    # take a multi_step just as its output queue runs out.
    max_env_runahead = min(
        info.agent.delay - (info.agent.batch_steps - 1)
        for info in self._agents)

    # We always want a second agent multi_step to be in flight before we start
    # retrieving the results of the first multi_step. This allows jax to overlap
    # the execution of the first multi_step with the pushing of env states for
    # the second multi_step. We accomplish this by giving each agent at least
    # batch_steps slack.
    target_env_runahead = min(
        info.agent.delay - (2 * info.agent.batch_steps - 1)
        for info in self._agents)
    target_env_runahead = max(target_env_runahead, 1)

    self._env_runahead = min(max_env_runahead, target_env_runahead)
    logging.info("env_runahead=%d", self._env_runahead)

    self._async_envs = async_envs
    self._inner_batch_size = inner_batch_size
    self._env_kwargs = dict(
        num_envs=self._num_envs,
        players=[kwargs['players'] for kwargs in dolphin_kwargs],
        stage=stages,
        max_frame_id=(
            -1 if dolphin_kwargs_0['infinite_time'] else 8 * 60 * 60 - 123),
        fake=use_fake_envs,
        # Note: we deliberately don't set frame_buffer_length. The env sizes
        # its own ring from the runahead; it has nothing to do with the
        # rollout length.
        runahead=self._env_runahead,
        randomize_ports=randomize_ports,
    )
    if seeds is not None:
      self._env_kwargs['seeds'] = seeds
    if self._roster is not None:
      self._env_kwargs['roster_opponent_port'] = self._roster['port']
    if capture_four_rest_wins:
      if not async_envs:
        raise ValueError('Evaluation input capture requires a process-sharded rollout')
      self._env_kwargs['capture_four_rest_wins'] = True
    if capture_four_tipper_wins:
      if not async_envs:
        raise ValueError('Evaluation input capture requires a process-sharded rollout')
      self._env_kwargs['capture_four_tipper_wins'] = True
    if rest_oracle_library:
      if not capture_four_rest_wins or randomize_ports or rest_reward_port is None:
        raise ValueError('The Rest oracle requires a fixed-port replay capture')
      self._env_kwargs['rest_oracle_library'] = rest_oracle_library
    if any('stocks' in lane for lane in dolphin_kwargs):
      self._env_kwargs['stocks'] = [lane.get('stocks', 4) for lane in dolphin_kwargs]
    if interim_frames:
      self._env_kwargs['interim_frames'] = interim_frames
    if knee_reward_port is not None:
      self._env_kwargs['knee_reward_port'] = knee_reward_port
    if tipper_reward_port is not None:
      self._env_kwargs['tipper_reward_port'] = tipper_reward_port
    if rest_reward_port is not None:
      self._env_kwargs['rest_reward_port'] = rest_reward_port
      self._env_kwargs['rest_scripted_fox_di'] = rest_scripted_fox_di
      self._env_kwargs['rest_inactivity_grace'] = rest_inactivity_grace
      self._env_kwargs['rest_diagnostics'] = rest_diagnostics
      self._env_kwargs['rest_safe_ko'] = rest_safe_ko
      self._env_kwargs['rest_fox_min_di_degrees'] = rest_fox_min_di_degrees
    if max_frames is not None:
      if max_frames <= 0:
        raise ValueError('max_frames must be positive')
      self._env_kwargs['max_frame_id'] = max_frames - 123

    self._build_env()
    self._needs_reset = np.ones(self._num_envs, dtype=np.bool_)
    # TODO: consider per-agent buffers to avoid some extra slicing
    self._state_buffer = build_trajectory_buffer(
        sim_env.GameBatch,
        batch_size=self._num_players,
        rollout_length=self._rollout_length + 1)

    # Start env runahead
    for _ in range(self._env_runahead):
      self._push_actions()

  def start(self):
    pass

  @contextlib.contextmanager
  def run(self):
    try:
      self.start()
      yield
    finally:
      self.stop()

  def stop(self):
    self._env.stop()

  def active_sim_games(self) -> list[dict[str, int | str]]:
    return self._env.active_games()

  def reset_env(self):
    self.stop()
    self._build_env()
    self._needs_reset[:] = True

    # Start env runahead
    # TODO: properly reset the agents with dummy actions instead of reusing
    # delayed actions from the previous rollout.
    raise NotImplementedError  # not difficult, just lazy
    # Code below is copied from evaluators.py
    assert len(self._prev_agent_outputs) == 1 + self._env_runahead
    for agent_outputs in list(self._prev_agent_outputs)[1:]:
      decoded_actions = {
          port: self._agents[port].decode_controller(output.controller_state)
          for port, output in agent_outputs.items()
      }
      with self._env_push_profiler:
        self._env.push(decoded_actions)

  def update_variables(self, updates: tp.Mapping[Port, tp.Any]):
    for port, update in updates.items():
      # When using merged agents, we key the agent only by its first port, but
      # the learner doesn't know this and will send updates for all ports.
      # TODO: make the merged agent interface explicit. Currently we need to
      # "hide" it because the dolphin evaluator doesn't support it.
      if port not in self._port_to_agent:
        continue
      # Through the agent, which casts to its dtype (float16 here): set on
      # the policy directly, the learner's float32 parameters made every
      # inference call convert them all again.
      self._port_to_agent[port].set_policy_state(update)

  def _push_actions(self, timings: tp.Optional[dict] = None):
    """Pop actions from the agents and push them to the environment."""
    pop_start = time.perf_counter()
    # Pop every agent before the shared controller transfer. The optional GPU
    # selector can then queue its work before that copy blocks the host.
    # Policy inference itself was already dispatched by agent.push.
    agent_outputs = [info.agent.pop() for info in self._agents]
    if not self._keep_agent_outputs_on_device:
      agent_outputs = jax.device_get(agent_outputs)
    host_controllers = jax.device_get([
        output.controller_state for output in agent_outputs])
    controllers: sim_env.Controllers = {}

    for agent_info, controller in zip(self._agents, host_controllers):
      agent = agent_info.agent

      # Note: game_batch contains mutable views: the agent should write these
      # into its own internal state if it needs to reference them later, e.g.
      # if it batches steps across time.
      decoded_controllers = agent.decode_controller(controller)
      # TODO: send actions to the environment without slicing by port
      for j, (port, port_slice) in enumerate(zip(
          agent_info.ports, agent_info.agent_to_port_slices)):
        decoded = slice_map(port_slice, decoded_controllers)
        if agent_info.controller_indices is None:
          controllers[port] = decoded
        else:
          if port not in controllers:
            controllers[port] = fast_map(
                lambda x: np.empty((self._num_envs,) + x.shape[1:], x.dtype), decoded)
          indices = agent_info.controller_indices[j]
          if agent_info.slots is not None:
            # Only occupied slots drive a lane; idle slots' outputs are dropped.
            active = agent_info.slots >= 0
            lanes = agent_info.slots[active]
            fast_map(lambda dst, src: dst.__setitem__(lanes, src[active]), controllers[port], decoded)
            continue
          fast_map(lambda dst, src: dst.__setitem__(indices, src), controllers[port], decoded)

    if timings is not None:
      elapsed_per_port = (time.perf_counter() - pop_start) / len(self.ports)
      for port in self.ports:
        timings['agent_pop'][port] += elapsed_per_port

    self._prev_agent_outputs.append(agent_outputs)

    push_start = time.perf_counter()
    self._env.push(controllers)
    if timings is not None:
      timings['env_push'] += time.perf_counter() - push_start

  def rollout(
      self,
      num_steps: int,
      verbose: bool = False,
  ) -> tuple[tp.Mapping[Port, Trajectory], Timings]:
    return self._rollout(num_steps, verbose=verbose, build_trajectories=True)

  def rollout_metrics(
      self,
      num_steps: int,
      verbose: bool = False,
  ) -> tuple[tp.Mapping[Port, RolloutMetrics], Timings]:
    """Like `rollout`, but only returns per-port reward sums.

    Skips the two things that make a full Trajectory expensive: the per-step
    agent outputs (the logits dominate) and the encoded states. Memory then
    scales with the env state buffer alone, which matters for long rollouts
    with many envs. Use this when the caller only evaluates, i.e. never learns
    from the trajectory.
    """
    return self._rollout(num_steps, verbose=verbose, build_trajectories=False)

  def rollout_games(self, num_steps: int) -> list[dict]:
    """Advance both agents and return completed games without copying trajectories."""
    _, metrics = self._rollout(num_steps, verbose=False, build_trajectories=False, games_only=True)
    return metrics['completed_games']

  def _rollout(
      self,
      num_steps: int,
      verbose: bool,
      build_trajectories: bool,
      games_only: bool = False,
  ) -> tuple[tp.Mapping[Port, tp.Union[Trajectory, RolloutMetrics]], Timings]:
    timings: dict = collections.defaultdict(float)
    for key in ['agent_step', 'agent_pop']:
      timings[key] = collections.defaultdict(float)

    if num_steps != self._rollout_length:
      raise ValueError(
          f'JaxSimRolloutWorker was built for rollout_length={self._rollout_length}, '
          f'got rollout({num_steps}).')

    state_buffer = self._state_buffer
    rest_events = (None if self._finish_events_key is None else
                   np.empty((num_steps+1, self._num_envs), np.uint32))

    action_buffers: list[list[SampleOutputs]] = [
        [] for _ in self._agents
    ]

    initial_states = [
        agent_info.agent.hidden_state if agent_info.learnable else None
        for agent_info in self._agents
    ] if build_trajectories else None

    if verbose:
      import tqdm
      step_iter = tqdm.trange(num_steps, desc='Rollout', unit='step')
    else:
      step_iter = range(num_steps)

    def record_state(
        game_batch: sim_env.GameBatch,
        prev_agent_outputs: list[SampleOutputs],
        t: int,
    ):
      copy_start = time.perf_counter()

      fast_map(np.copyto, state_buffer.slots[t], game_batch)
      if rest_events is not None:
        rest_events[t] = self._env.current_rest_events

      if build_trajectories:
        for info, buffer, output in zip(self._agents, action_buffers, prev_agent_outputs):
          if info.learnable:
            buffer.append(output)

      timings['state_copy'] += time.perf_counter() - copy_start

    for t in step_iter:
      env_pop_start = time.perf_counter()
      game_batch = self._env.pop()
      timings['env_pop'] += time.perf_counter() - env_pop_start
      if self._roster is not None:
        self._follow_roster_resets(game_batch)

      for agent_info in self._agents:
        agent = agent_info.agent

        if len(self._agents) == 1:
          # If there's only one agent, we can skip the slicing.
          agent_inputs = game_batch
        else:
          agent_inputs = slice_map(agent_info.env_slice, game_batch)

        # Note: game_batch contains mutable views: the agent should write these
        # into its own internal state if it needs to reference them later, e.g.
        # if it batches steps across time.
        # The agent may mutate the state in-place based on its observation
        # filter. We pick up the filtered state by recording after pushing.
        push_start = time.perf_counter()
        agent.push(agent_inputs.game, agent_inputs.needs_reset)
        if isinstance(agent_info.env_slice, np.ndarray) and agent_info.learnable:
          # Advanced indexing copied the input: preserve observation filtering
          # in the states subsequently recorded for the learner.
          fast_map(lambda dst, src: dst.__setitem__(agent_info.env_slice, src),
                   game_batch.game, agent_inputs.game)

        elapsed = time.perf_counter() - push_start
        elapsed_per_port = elapsed / len(agent_info.ports)
        for port in agent_info.ports:
          timings['agent_step'][port] += elapsed_per_port

      previous_outputs = self._prev_agent_outputs.popleft()
      if not games_only:
        record_state(game_batch, previous_outputs, t)

      # Feed the actions from the agents into the environment.
      self._push_actions(timings)

    # Capture the T+1 terminal observation and assemble the learner trajectory
    # trees expected by the existing PPO path.
    # TODO: properly filter this state
    final_observation = self._env.peek()
    if games_only:
      for agent_info in self._agents:
        agent_info.agent.peek_n(agent_info.agent.delay - self._env_runahead)
      games = self._env.pop_completed_games()
      if self.pool is not None:
        self.pool.record_games(games)
        self.pool.try_refresh()
      return {}, {'completed_games': games}
    record_state(final_observation, self._prev_agent_outputs[0], num_steps)

    build_start = time.perf_counter()
    rewards = reward.ko_diff(state_buffer.time_major.game)

    assert len(self._prev_agent_outputs) == 1 + self._env_runahead

    if not build_trajectories:
      results: dict[Port, RolloutMetrics] = {}
      for agent_info in self._agents:
        # Note: peek_n forces the agent to process all of the `num_steps` states
        # that it's been fed, which is what leaves its hidden state correct for
        # the next rollout. It must happen even though we discard the actions.
        agent_info.agent.peek_n(agent_info.agent.delay - self._env_runahead)
        if not agent_info.learnable:
          continue

        # Slice rewards exactly as the trajectory path does, so that this mode
        # reports the same numbers as RolloutMetrics.from_trajectory.
        if self._per_agent_outputs:
          reward_slices = [(agent_info.ports[0], agent_info.env_slice)]
        else:
          reward_slices = list(
              zip(agent_info.ports, agent_info.env_to_port_slices))

        for port, env_slice in reward_slices:
          results[port] = RolloutMetrics(
              reward=np.sum(rewards[:, env_slice], dtype=np.float32))

      return results, self._build_metrics(timings, num_steps, build_start)

    # Record the delayed actions.
    remaining_actions = list(self._prev_agent_outputs)[1:]

    trajectories: dict[Port, Trajectory] = {}
    for i, agent_info in enumerate(self._agents):
      if not agent_info.learnable:
        agent_info.agent.peek_n(agent_info.agent.delay - self._env_runahead)
        continue
      initial_state = initial_states[i]
      agent = agent_info.agent
      env_slice = agent_info.env_slice

      actions = action_buffers[i]
      if agent.policy.platform is Platform.JAX:
        # Keep jax SampleOutputs on device for consumption by the learner.
        stack_fn = jax_stack_gpu if self._keep_agent_outputs_on_device else jax_stack_cpu
        actions = stack_fn(actions)
      else:
        actions = fast_map(utils.stack, *actions)

      delayed_actions = [actions[i] for actions in remaining_actions]
      num_left = agent_info.agent.delay - self._env_runahead
      delayed_actions.extend(agent_info.agent.peek_n(num_left))

      if self._per_agent_outputs:
        if self._copy_data:
          slice_trajectory = lambda x: x[:, env_slice].copy()
        else:
          slice_trajectory = lambda x: x[:, env_slice]
        states = fast_map(slice_trajectory, state_buffer.time_major)
        batch_size = (len(env_slice) if isinstance(env_slice, np.ndarray)
                      else env_slice.stop - env_slice.start)
        trajectories[agent_info.ports[0]] = Trajectory(
            states=agent.policy.encode_game(states.game),
            name=np.broadcast_to(
                agent.name_code,
                [num_steps + 1, batch_size]),
            rating=np.full(
                [num_steps + 1, batch_size],
                agent.rating, dtype=np.float32),
            actions=actions,
            rewards=rewards[:, env_slice].astype(np.float32),
            is_resetting=states.needs_reset,
            initial_state=initial_state,
            delayed_actions=delayed_actions,
        )
      else:
        for port, env_to_port_slice, agent_to_port_slice in zip(
            agent_info.ports, agent_info.env_to_port_slices, agent_info.agent_to_port_slices):

          if self._copy_data:
            slice_trajectory = lambda x: x[:, env_to_port_slice].copy()
          else:
            slice_trajectory = lambda x: x[:, env_to_port_slice]

          states = fast_map(slice_trajectory, state_buffer.time_major)
          batch_size = agent_to_port_slice.stop - agent_to_port_slice.start

          trajectories[port] = Trajectory(
              states=agent.policy.encode_game(states.game),
              name=np.broadcast_to(
                  agent.name_code[agent_to_port_slice],
                  [num_steps + 1, batch_size]),
              rating=np.full(
                  [num_steps + 1, batch_size],
                  agent.rating, dtype=np.float32),
              actions=slice_map((slice(None), agent_to_port_slice), actions),
              rewards=rewards[:, env_to_port_slice].astype(np.float32),
              is_resetting=states.needs_reset,
              initial_state=slice_map(agent_to_port_slice, initial_state),
              delayed_actions=slice_map(agent_to_port_slice, delayed_actions),
          )

    metrics = self._build_metrics(timings, num_steps, build_start)
    if rest_events is not None:
      metrics[self._finish_events_key] = rest_events[1:]
    return trajectories, metrics

  def _follow_roster_resets(self, game_batch: sim_env.GameBatch):
    """Move a lane to the opponent whose character its new game starts with.

    The env is the source of truth: a lane changes character only when a game
    ends, and the entry frame of the new game (flagged needs_reset) shows it.
    The new slot's recurrent state is reset by that same flag, and the few
    stale delayed actions it still holds land in the pre-game countdown.
    """
    r = self._roster
    offset = r['offset']
    observed = game_batch.game.p0.character[offset:offset + self._num_envs]
    if not r['checked']:
      if not np.array_equal(observed, r['chars'][r['lane_group']]):
        raise ValueError('Roster lanes do not start with their opponents\' characters')
      r['checked'] = True
    resets = np.flatnonzero(game_batch.needs_reset[offset:offset + self._num_envs])
    for lane in resets:
      matches = np.flatnonzero(r['chars'] == observed[lane])
      if matches.size != 1:
        raise ValueError(f'Lane {lane} started a game with an unknown opponent character {observed[lane]}')
      new, old = int(matches[0]), int(r['lane_group'][lane])
      if new == old:
        continue
      slot = r['lane_slot'][lane]
      r['slots'][old][slot] = -1
      r['indices'][old][slot] = offset
      free = np.flatnonzero(r['slots'][new] < 0)
      if not free.size:
        raise RuntimeError('Adaptive roster ran out of slots for an opponent')
      r['slots'][new][free[0]] = lane
      r['indices'][new][free[0]] = offset + lane
      r['lane_group'][lane] = new
      r['lane_slot'][lane] = free[0]

  def roster_lane_counts(self) -> list[int]:
    """Lanes each roster opponent is playing right now."""
    return np.bincount(self._roster['lane_group'], minlength=len(self._roster['chars'])).tolist()

  def set_roster_targets(self, targets: tp.Sequence[int]):
    """Request lane counts per roster opponent; lanes switch as their games end."""
    r = self._roster
    groups = len(r['chars'])
    targets = np.asarray(targets, np.int64)
    if len(targets) != groups or targets.sum() != self._num_envs or np.any(targets > r['capacity']):
      raise ValueError('Roster targets must cover every lane within each opponent\'s capacity')
    request, actual = r['request'], r['lane_group']
    counts = np.bincount(request, minlength=groups)
    # Slots an opponent needs while lanes are in transit: those still playing
    # it plus those on their way to it.
    held = np.array([np.count_nonzero((actual == g) | (request == g)) for g in range(groups)])
    released = []
    for g in np.flatnonzero(counts > targets):
      lanes = np.flatnonzero(request == g)
      lanes = lanes[r['rng'].permutation(len(lanes))]
      # Cancel moves that have not happened yet before disturbing settled lanes.
      lanes = lanes[np.argsort(actual[lanes] == g, kind='stable')]
      released.extend(lanes[:counts[g] - targets[g]].tolist())
    need = np.maximum(targets - counts, 0)
    for lane in released:
      here = int(actual[lane])
      options = [h for h in np.flatnonzero(need > 0) if h == here or held[h] < r['capacity']]
      if not options:
        continue
      new = here if here in options else int(options[int(np.argmax(need[options]))])
      old = int(request[lane])
      if old != here:
        held[old] -= 1
      if new != here:
        held[new] += 1
      request[lane] = new
      need[new] -= 1
    self._env.opponent_requests[:] = r['chars'][request]

  def _build_metrics(
      self, timings: dict, num_steps: int, build_start: float) -> Timings:
    timings['trajectory_build'] = time.perf_counter() - build_start
    games = self._env.pop_completed_games()
    if self.pool is not None:
      self.pool.record_games(games)
      self.pool.try_refresh()
    metrics = {
        'timing': jax.tree.map(lambda x: x / num_steps, timings),
        'unexpected_reset': self._state_buffer.time_major.needs_reset[
            1:, :self._num_envs].copy(),
        'completed_games': games,
    }
    if self.pool is not None:
      metrics['pool'] = self.pool.metrics()
    return metrics

  def _build_env(self):
    if self._async_envs:
      assert self._inner_batch_size is not None
      self._env = sim_env.MultiprocessSimEnvironment(
          **self._env_kwargs,
          inner_batch_size=self._inner_batch_size,
      )
    else:
      self._env = sim_env.AsyncSimBatchedEnvironment(**self._env_kwargs)
