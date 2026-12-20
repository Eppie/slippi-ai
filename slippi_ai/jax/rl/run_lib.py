"""JAX RL training loop — single-agent version."""

import contextlib
import dataclasses
import enum
import itertools
import json
import hashlib
import logging
import math
import os
import pickle
import typing as tp

import melee
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

from slippi_ai.types import Action, Game
from slippi_ai import (
    dolphin as dolphin_lib,
    eval_lib,
    evaluators,
    flag_utils,
    nametags,
    reward,
    saving as generic_saving,
    utils,
)
from slippi_ai.jax.agents import DType
from slippi_ai.jax import jax_utils
from slippi_ai.jax.rl_lib import discount_from_halflife
from slippi_ai.jax import train_vf
from slippi_ai.jax import saving as jax_saving
from slippi_ai.jax import train_lib
from slippi_ai.jax.rl import learner as learner_lib
from slippi_ai.jax.rl import metrics as metrics_lib
from slippi_ai.jax.rl import opponents as opponents_lib
from slippi_ai.jax import train_policy
from slippi_ai.jax.networks import RecurrentState

Rank2 = tuple[int, int]

field = lambda f: dataclasses.field(default_factory=f)


@dataclasses.dataclass
class RuntimeConfig:
  expt_root: str = 'experiments/jax/rl'
  expt_dir: tp.Optional[str] = None
  tag: tp.Optional[str] = None

  max_step: int = 10
  max_runtime: tp.Optional[int] = None
  log_interval: int = 10   # seconds between logging
  save_interval: int = 300  # seconds between saving to disk

  reset_every_n_steps: tp.Optional[int] = None
  burnin_steps_after_reset: int = 0

  # Trace complete RL iterations in [profile_start, profile_stop), counting
  # from this process's start (also when resuming a checkpoint). Written to
  # expt_dir/profile for Perfetto/TensorBoard. Leave time for JIT warmup first.
  profile_start: tp.Optional[int] = None
  profile_stop: tp.Optional[int] = None
  reduce_metrics_on_device: bool = True
  # Detailed self-play statistics require stacking every observation field.
  log_game_stats: bool = True

  def __post_init__(self):
    if self.profile_start is None and self.profile_stop is None:
      return
    if self.profile_start is None or self.profile_stop is None:
      raise ValueError('profile_start and profile_stop must be set together')
    if not 0 <= self.profile_start < self.profile_stop <= self.max_step:
      raise ValueError(
          'Expected 0 <= profile_start < profile_stop <= max_step')


@dataclasses.dataclass
class ActorConfig:
  randomize_ports: bool = False  # Draw physical ports separately for every new simulator match.
  knee_ko_reward: bool = False  # Only direct Falcon forward-air stocks earn reward.
  tipper_ko_reward: bool = False  # Credit direct Marth smash-tipper finishes.
  rest_ko_reward: bool = False  # Direct Rest finishes for Puff against a roster of opponents.
  rest_safe_ko_bonus: float = 0.  # Extra credit for a direct Rest KO with safe recovery.
  rest_require_four_ko_win: bool = False  # Strict match bonus for four-stock Rest sweeps.
  rest_share_target: float = 0.  # Positive enables all wins plus a stock-share constraint.
  rest_weight_cap: float = 5.
  rest_initial_weight: float = 1.2
  rest_percent_potential: float = 0.  # Reward per percentage point of capped damage advantage.
  rest_one_stock_lanes: int = 0  # Additional last-stock practice in the Puff matchup.
  rest_scripted_fox_di: bool = False
  rest_fox_min_di_degrees: float = 0.
  rest_inactivity_grace: int = 150
  rest_inactivity_cost_per_second: float = 0
  rollout_length: int = 64
  num_envs: int = 1
  async_envs: bool = False
  num_env_steps: int = 0
  inner_batch_size: int = 1
  gpu_inference: bool = True
  use_fake_envs: bool = False
  use_sim_envs: bool = False
  keep_agent_outputs_on_device: bool = True
  keep_frozen_logits: bool = True

  def get_inner_batch_size(self) -> int:
    if self.inner_batch_size == -1:
      cpu_count = os.cpu_count()
      if cpu_count is None:
        raise OSError('Could not determine CPU count for inner_batch_size=-1')

      if self.num_envs % cpu_count != 0:
        raise ValueError(
            f'num_envs={self.num_envs} must be divisible by CPU count={cpu_count} '
            'for inner_batch_size=-1')

      return self.num_envs // cpu_count

    return self.inner_batch_size

@dataclasses.dataclass
class JaxAgentConfig:
  pack_args: bool = True
  dtype: DType = DType.FP32
  # Local device to run inference on; None uses the default device.
  device_index: tp.Optional[int] = None
  time_major_inputs: bool = False
  functionalize: bool = False

@dataclasses.dataclass
class AgentConfig:
  path: tp.Optional[str] = None  # Only used for static opponents
  compile: bool = True
  name: list[str] = field(lambda: [nametags.DEFAULT_NAME])
  # Rating to condition the agent on. Required when the teacher was trained
  # with ratings (embed.with_rating); ignored otherwise.
  rating: tp.Optional[float] = None
  char: tp.Optional[list[melee.Character]] = None
  batch_steps: int = 0
  async_inference: bool = False
  jax: JaxAgentConfig = field(JaxAgentConfig)

  def __post_init__(self):
    if self.char is not None and len(self.char) != len(self.name) and len(self.name) > 1 and len(self.char) > 1:
      raise ValueError(
          f'Number of characters {len(self.char)} does not match '
          f'number of names {len(self.name)}')

  def get_kwargs(self) -> dict:
    kwargs: dict[str, tp.Any] = dict(
        compile=self.compile,
        batch_steps=self.batch_steps,
        async_inference=self.async_inference,
        rating=self.rating,
        jax=dataclasses.asdict(self.jax),
    )
    if self.path:
      state = generic_saving.load_state_from_disk(self.path)
      self.check_allowed_chars(state)
      kwargs['state'] = state
    return kwargs

  def check_allowed_chars(self, state: dict):
    allowed_chars = eval_lib.allowed_characters(state['config'])
    if allowed_chars is None:
      if self.char is None:
        raise ValueError('Character must be specified if teacher allows all.')
      return
    if self.char is None:
      self.char = allowed_chars
      logging.info(f'Training on {[c.name for c in self.char]}')
    else:
      for char in self.char:
        if char not in allowed_chars:
          raise ValueError(f'Character {char} not in {allowed_chars}')


class OpponentType(enum.Enum):
  CPU = 'cpu'
  SELF = 'self'
  OTHER = 'other'


@dataclasses.dataclass
class OpponentConfig:
  type: OpponentType = OpponentType.CPU
  other: AgentConfig = field(AgentConfig)
  roster: tp.Optional[str] = None  # JSON array of frozen opponents and their lane counts.
  roster_seed: tp.Optional[int] = None  # Reproducible match, action and stage assignments.
  roster_learner_port: int = 1
  # Move lanes toward the roster opponents the learner loses to most, while
  # training runs. Share is proportional to (1 - recent win rate) + floor.
  roster_adaptive: bool = False
  roster_min_lanes: int = 32
  roster_max_lanes: int = 256
  roster_update_steps: int = 20  # Learner steps between target updates.
  roster_winrate_halflife: float = 150.  # In finished games per opponent.
  roster_weight_floor: float = .15
  co_training_mix: tp.Optional[str] = None  # A trainable specialist and the remaining frozen lane counts.
  specialist_learning_rate: tp.Optional[float] = None  # Defaults to the main learner's policy rate.

  update_interval: tp.Optional[int] = None
  # Note: not training or updating when type=self is equivalent to setting
  # type=other and other.path to the teacher checkpoint.
  train: bool = True

  def should_update(self, step: int):
    if self.type is not OpponentType.SELF:
      return False
    if self.train:
      return True
    if self.update_interval is None:
      return False
    return step % self.update_interval == 0

  def should_train(self):
    return self.type is OpponentType.SELF and self.train


def load_frozen_roster(path, template, batch_size, co_training_mix=None):
  with open(path) as stream:
    specs = json.load(stream)
  if co_training_mix is not None:
    specs = [co_training_mix['specialist']] + [
        dict(spec, lanes=count) for spec, count in zip(
            specs, co_training_mix['frozen_lanes'], strict=True)]
  counts = [s['lanes'] for s in specs]
  if any(type(n) is not int or n < 1 for n in counts) or sum(counts) != batch_size:
    raise ValueError('Frozen opponent lane counts must be positive and sum to the actor batch size')
  groups, characters = [], []
  for s, count in zip(specs, counts):
    with open(s['path'], 'rb') as stream:
      if hashlib.file_digest(stream, 'sha256').hexdigest() != s['sha256']:
        raise ValueError(f"Frozen opponent changed: {s['path']}")
      stream.seek(0)
      state = generic_saving.CustomUnpickler(stream).load()
    chars = [melee.Character[c] for c in s['characters']]
    if not chars:
      raise ValueError('Frozen opponent needs a character')
    config = dataclasses.replace(template, path=None, char=chars, name=[s['name']], rating=s['rating'])
    config.check_allowed_chars(state)
    state['state'] = {'policy': state['state']['policy']}
    kwargs = dict(config.get_kwargs(), state=state, name=[s['name']] * count)
    groups.append((count, kwargs))
    characters.extend(itertools.islice(itertools.cycle(chars), count))
    logging.info('Frozen opponent %s plays %d lanes with %s', s['path'], count, chars)
  return groups, characters


class RosterBalancer:
  """Recent win rate per roster opponent and the lane counts that follow from it."""

  def __init__(self, names, lanes, config: 'OpponentConfig', restored=None):
    self.names = list(names)
    self._index = {name: i for i, name in enumerate(self.names)}
    self._total = int(sum(lanes))
    self._lo, self._hi = config.roster_min_lanes, config.roster_max_lanes
    self._floor = config.roster_weight_floor
    self._decay = .5 ** (1 / config.roster_winrate_halflife)
    self.wins = np.zeros(len(self.names))
    self.games = np.zeros(len(self.names))
    if restored is not None and restored['names'] == self.names:
      self.wins[:] = restored['wins']
      self.games[:] = restored['games']

  @staticmethod
  def restored_lanes(restored, names, total, lo, hi):
    if restored is None or restored['names'] != list(names):
      return None
    lanes = [int(n) for n in restored['lanes']]
    return lanes if sum(lanes) == total and all(lo <= n <= hi for n in lanes) else None

  def record(self, games, port):
    for game in games:
      i = self._index[game['opponent_character']]
      winner = game['winner_port']
      self.wins[i] = self.wins[i] * self._decay + (.5 if winner is None else float(winner == port))
      self.games[i] = self.games[i] * self._decay + 1

  def win_rates(self):
    return (self.wins + 1) / (self.games + 2)

  def targets(self):
    weights = 1 - self.win_rates() + self._floor
    share = np.zeros(len(weights))
    fixed = np.zeros(len(weights), bool)
    # Proportional shares with each opponent held inside [lo, hi].
    for _ in range(len(weights)):
      trial = (self._total - share[fixed].sum()) * weights / weights[~fixed].sum()
      low = ~fixed & (trial < self._lo)
      high = ~fixed & (trial > self._hi)
      if not (low.any() or high.any()):
        break
      if (self._lo - trial[low]).sum() >= (trial[high] - self._hi).sum():
        share[low] = self._lo
        fixed |= low
      else:
        share[high] = self._hi
        fixed |= high
      if fixed.all():
        break
    if not fixed.all():
      share[~fixed] = (self._total - share[fixed].sum()) * weights[~fixed] / weights[~fixed].sum()
    lanes = np.floor(share + 1e-9).astype(np.int64)
    for i in np.argsort(-(share - lanes), kind='stable'):
      if lanes.sum() == self._total:
        break
      if lanes[i] < self._hi:
        lanes[i] += 1
    if lanes.sum() != self._total or lanes.min() < self._lo or lanes.max() > self._hi:
      raise ValueError('Roster lane bounds cannot cover the batch')
    return lanes.tolist()

  def checkpoint(self, lanes):
    return dict(names=self.names, wins=self.wins.tolist(), games=self.games.tolist(), lanes=list(lanes))


def assign_roster_stages(characters, stages, seed):
  """Spread each character across different stages before repeating any pair."""
  counts = {}
  offsets = {}
  assignments = []
  for character in characters:
    offset = offsets.setdefault(character, len(offsets))
    occurrence = counts.get(character, 0)
    assignments.append(stages[(seed + offset + occurrence) % len(stages)])
    counts[character] = occurrence + 1
  return assignments


@dataclasses.dataclass
class Config:
  runtime: RuntimeConfig = field(RuntimeConfig)

  dolphin: dolphin_lib.DolphinConfig = field(dolphin_lib.DolphinConfig)
  learner: learner_lib.LearnerConfig = field(learner_lib.LearnerConfig)
  actor: ActorConfig = field(ActorConfig)
  agent: AgentConfig = field(AgentConfig)
  opponent: OpponentConfig = field(OpponentConfig)
  pool: opponents_lib.PoolConfig = field(opponents_lib.PoolConfig)

  # One of these must be set.
  teacher: tp.Optional[str] = None
  restore: tp.Optional[str] = None

  # Will override a value function in the teacher checkpoint. Necessary if the
  # teacher has no value function i.e. was produced by policy-only training.
  value_function: tp.Optional[str] = None

  remat: bool = False
  override_delay: tp.Optional[int] = None


DEFAULT_CONFIG = Config()
DEFAULT_CONFIG.dolphin.console_timeout = 30

cast_floats = jax_utils.jit(
  jax_utils.cast_floats_to_dtype,
  static_argnames='dtype')


class RosterSpecialist:
  """Independent PPO state for one opponent playing a subset of the same games."""

  def __init__(self, teacher_state, seed_sha, count, config, restored):
    if restored is not None and restored['seed_sha'] != seed_sha:
      raise ValueError('The specialist recovery belongs to a different starting policy')
    self.seed_sha = seed_sha
    self.step = restored['step'] if restored is not None else 0
    self.count = count
    # Microbatches must divide the specialist's own lane count.
    def batch(size):
      return math.gcd(size, count) if size else 0
    policy_rate = config.opponent.specialist_learning_rate
    if policy_rate is None:
      policy_rate = config.learner.learning_rate
    elif not math.isfinite(policy_rate) or policy_rate <= 0:
      raise ValueError('specialist_learning_rate must be positive and finite')
    cfg = dataclasses.replace(config.learner,
        learning_rate=policy_rate,
        value_learning_rate=config.learner.value_learning_rate or policy_rate,
        microbatch_size=batch(config.learner.microbatch_size),
        value_mbs=batch(config.learner.value_mbs), teacher_mbs=batch(config.learner.teacher_mbs),
        ppo=dataclasses.replace(config.learner.ppo,
                                eval_batch_size=min(config.learner.ppo.eval_batch_size, count)))
    training_config = flag_utils.dataclass_from_dict(train_lib.Config, teacher_state['config'])
    policy = jax_saving.load_policy_from_state(teacher_state)
    self.learner = learner_lib.Learner(config=cfg, policy=policy,
        teacher=jax_saving.load_policy_from_state(teacher_state),
        value_function=train_lib.value_function_from_config(training_config, rngs=nnx.Rngs(0)))
    if restored is not None:
      self.learner.restore_from_imitation(restored['state'])
    self.hidden = self.learner.initial_state(count)
    self.converter = learner_lib.FrameSkipConverter(
        frame_skip=policy.frame_skip, batch_shape=(count,),
        dummy_sample_outputs=policy.controller_head.dummy_sample_outputs([count]),
        reward_config=cfg.reward, skip_delay=self.learner.skip_delay)

  def trajectory(self, trajectory, per_frame_rewards=None):
    result = self.converter.convert(trajectory, per_frame_rewards=per_frame_rewards)
    return jax.device_put(result._replace(initial_state=cast_floats(
        result.initial_state, dtype=jnp.float32)))

  def train(self, batches):
    self.hidden, metrics = self.learner.ppo(batches, self.hidden, step=self.step)
    self.learner.check_actor_kl(metrics)
    self.step += 1
    return metrics['post_update']['actor_kl']['mean']

  def checkpoint(self):
    return dict(seed_sha=self.seed_sha, lanes=self.count, step=self.step, state=self.learner.get_state())

class LearnerManager(tp.Generic[Action]):

  def __init__(
      self,
      learner: learner_lib.Learner[Action],
      config: Config,
      build_actor: tp.Callable[[], evaluators.AbstractRolloutWorker],
      port: int,
      enemy_port: int,
      practice_mask: np.ndarray,
      exit_stack: tp.Optional[contextlib.ExitStack] = None,
      specialist: tp.Optional[RosterSpecialist] = None,
      roster_balancer: tp.Optional[RosterBalancer] = None,
  ):
    self._config = config
    self.roster_balancer = roster_balancer
    self.roster_targets = None
    self._learner = learner
    self.specialist = specialist
    self.practice_mask = practice_mask
    self.rest_weight = min(config.actor.rest_initial_weight, config.actor.rest_weight_cap)
    self._build_actor = build_actor
    self._unroll_length = config.actor.rollout_length
    self._port = port
    self._enemy_port = enemy_port
    self._num_ppo_batches = config.learner.ppo.num_batches
    self._burnin_steps_after_reset = config.runtime.burnin_steps_after_reset

    self._agent_dtype = config.agent.jax.dtype.dtype
    self._learner_dtype = jnp.float32

    self.batch_size = config.actor.num_envs
    if config.opponent.should_train():
      self.batch_size *= 2
    self._hidden_state = learner.initial_state(self.batch_size)

    self.update_profiler = utils.Profiler(burnin=0)
    self.learner_profiler = utils.Profiler()
    self.rollout_profiler = utils.Profiler()
    self.reset_profiler = utils.Profiler(burnin=0)

    self.frame_skip = learner.policy.frame_skip
    self._converter = learner_lib.FrameSkipConverter(
        frame_skip=self.frame_skip,
        batch_shape=(self.batch_size,),
        dummy_sample_outputs=learner.policy.controller_head.dummy_sample_outputs(
            [self.batch_size]),
        reward_config=config.learner.reward,
        skip_delay=learner.skip_delay,
        discount=(discount_from_halflife(config.learner.reward_halflife)
                  if config.actor.rest_percent_potential else 1.),
    )

    with self.reset_profiler:
      self.actor = self._build_actor()
      self.actor.start()

      if exit_stack is not None:
        exit_stack.callback(self.actor.stop)

      for _ in range(self._burnin_steps_after_reset):
        self.unroll()

  def reset_env(self):
    with self.reset_profiler:
      self.actor.reset_env()
      for _ in range(self._burnin_steps_after_reset):
        self.unroll()

  def _rollout(self):
    trajectories, timings = self.actor.rollout(self._unroll_length)

    # The sim-env rollout worker directly returns batched trajectories.
    if self._config.opponent.should_train() and len(trajectories) == 2:
      ports = [self._port, self._enemy_port]
      trajectory = evaluators.Trajectory.batch(
          [trajectories[p] for p in ports])
    else:
      trajectory = trajectories[self._port]

    trajectory: evaluators.Trajectory[Rank2, Action, RecurrentState]

    per_frame_rewards = None
    specialist_rewards = None
    if self._config.actor.knee_ko_reward:
      from slippi_ai.sim_env import knee_reward
      events = timings.pop('knee_events')
      per_frame_rewards = knee_reward.rewards(events, self._config.learner.reward.stock_value)
      timings['knee_counts'] = {k: int(np.count_nonzero(events & bit))
                                for k, bit in knee_reward.EVENTS.items()}
    elif self._config.actor.tipper_ko_reward:
      from slippi_ai.sim_env import tipper_reward
      events = timings.pop('tipper_events')
      cfg = self._config.learner.reward
      per_frame_rewards = tipper_reward.rewards(events, cfg.stock_value, cfg.win_bonus)
      timings['tipper_counts'] = {k: int(np.count_nonzero(events & bit))
                                  for k, bit in tipper_reward.EVENTS.items()}
    elif self._config.actor.rest_ko_reward:
      from slippi_ai.sim_env.rest_reward import EVENTS, SAFE_REST_KO, stock_rewards, fox_stock_rewards, next_rest_weight
      events = timings.pop('rest_events')
      cfg = self._config.learner.reward
      target = self._config.actor.rest_share_target
      per_frame_rewards = stock_rewards(events, cfg.stock_value, cfg.win_bonus, cfg.ledge_grab_penalty,
                                        self._config.actor.rest_inactivity_cost_per_second,
                                        rest_target=target, rest_weight=self.rest_weight,
                                        require_four_rest=self._config.actor.rest_require_four_ko_win,
                                        safe_ko_bonus=self._config.actor.rest_safe_ko_bonus)
      if self.specialist is not None:
        specialist_rewards = fox_stock_rewards(events[:, :self.specialist.count],
                                              cfg.stock_value, cfg.win_bonus if target else 0.)
      timings['rest_counts'] = {name: int(np.count_nonzero(events & bit)) for name, bit in EVENTS.items()}
      counts = timings['rest_counts']
      if self._config.actor.rest_safe_ko_bonus:
        counts['safe_rest_kos'] = int(np.count_nonzero(events & SAFE_REST_KO))
      if scale := self._config.actor.rest_percent_potential:
        from slippi_ai.sim_env.rest_reward import percent_shaping
        shaping = percent_shaping(
            trajectory.states.p0.percent, trajectory.states.p1.percent, events,
            trajectory.is_resetting, scale, discount_from_halflife(self._config.learner.reward_halflife))
        per_frame_rewards += shaping
        counts['percent_reward'] = float(shaping.sum(dtype=np.float64))
      if target:
        n = counts['rest_kos'] + counts['other_kos'] + counts['unattributed']
        counts['rest_weight'] = self.rest_weight
        counts['share_reward'] = self.rest_weight * (counts['rest_kos'] - target * n)
        regulation = events
        stock_counts = counts
        if self._config.actor.rest_one_stock_lanes:
          regulation = events[:, ~self.practice_mask]
          stock_counts = {key: np.count_nonzero(regulation & EVENTS[key])
                          for key in ('rest_kos', 'other_kos', 'unattributed')}
        self.rest_weight = next_rest_weight(
            self.rest_weight, target, stock_counts, regulation.size, cap=self._config.actor.rest_weight_cap)
    fs_trajectory = self._converter.convert(trajectory, per_frame_rewards=per_frame_rewards)

    if self._learner_dtype != self._agent_dtype:
      fs_trajectory = fs_trajectory._replace(
          initial_state=cast_floats(
              fs_trajectory.initial_state, dtype=self._learner_dtype))

    # Transfer the trajectory to the device once. Left as numpy, every jitted
    # learner call would upload it again while the previous call's temp
    # buffers are still in flight, fragmenting the allocator arena.
    fs_trajectory = jax.device_put(fs_trajectory)

    other = (self.specialist.trajectory(trajectories[self._enemy_port], specialist_rewards)
             if self.specialist is not None else None)
    return fs_trajectory, trajectory, timings, other

  def unroll(self):
    """Advance hidden state without training (e.g. for burnin)."""
    trajectory, _, _, other = self._rollout()
    _, self._hidden_state = self._learner.unroll(
        trajectory, self._hidden_state)
    if self.specialist is not None:
      _, self.specialist.hidden = self.specialist.learner.unroll(other, self.specialist.hidden)

  def step(
      self,
      step: int,
  ) -> tuple[list[evaluators.Trajectory], dict]:
    with self.update_profiler, jax.profiler.TraceAnnotation('rl/actor_update'):
      # Note: the parameters returned with to_numpy=False will be invalidated
      # by jax buffer donation on the next learner update, but we don't need to
      # make a copy because we use them only for the next rollout.
      # TODO: we could also avoid the update entirely by sharing the Policy
      # object and its parameters between the learner and actor.
      variables = {self._port: self._learner.policy_variables(to_numpy=False)}
      if self._config.opponent.should_update(step):
        variables[self._enemy_port] = self._learner.policy_variables(to_numpy=False)
      if self.specialist is not None:
        variables[self._enemy_port] = self.specialist.learner.policy_variables(to_numpy=False)
      self.actor.update_variables(variables)

    with self.rollout_profiler, jax.profiler.TraceAnnotation('rl/rollout'):
      fs_trajectories: list[learner_lib.FrameSkipTrajectory[Action]] = []
      trajectories: list[evaluators.Trajectory[Rank2, Action, RecurrentState]] = []
      actor_metrics = []
      specialist_batches = []
      for _ in range(self._num_ppo_batches):
        fs_trajectory, trajectory, timings, other = self._rollout()
        if other is not None:
          specialist_batches.append(other)
        fs_trajectories.append(fs_trajectory)
        trajectories.append(trajectory)
        actor_metrics.append(timings)

      # A completed game's terminal stocks are host data. Preserve the lane
      # and episode for roster diagnostics before averaging numeric metrics.
      for metrics in actor_metrics:
        games = metrics.pop('completed_games', None)
        if 'knee_counts' in metrics:
          print('knee_progress:', json.dumps(dict(step=int(step), **metrics.pop('knee_counts'))))
        if 'tipper_counts' in metrics:
          print('tipper_progress:', json.dumps(dict(step=int(step), **metrics.pop('tipper_counts'))))
        if 'rest_counts' in metrics:
          counts = metrics.pop('rest_counts')
          games = games or []
          def puff_won(g):
            return g['winner_port'] == g.get('puff_port', self._port)
          wins = [g for g in games if puff_won(g)]
          counts.update(step=int(step), games=len(games),
                        wins=len(wins), clean_wins=sum(not g['rest_foul'] for g in wins),
                        fouled_games=sum(g['rest_foul'] for g in games))
          if self._config.actor.rest_one_stock_lanes:
            for stocks in (1, 4):
              cohort = [g for g in games if g['starting_stocks'] == stocks]
              prefix = f'stocks{stocks}_'
              counts.update({prefix+'games': len(cohort), prefix+'wins': sum(map(puff_won, cohort)),
                             prefix+'rest': sum(g['rest_kos'] for g in cohort),
                             prefix+'taken': sum(len(g['fox_deaths']) for g in cohort)})
          if self._config.actor.randomize_ports:
            for port in (1, 2):
              port_wins = [g for g in wins if g['puff_port'] == port]
              counts[f'p{port}_games'] = sum(g['puff_port'] == port for g in games)
              counts[f'p{port}_wins'] = len(port_wins)
              counts[f'p{port}_clean'] = sum(not g['rest_foul'] for g in port_wins)
          counts['matchups'] = {}
          label = 'scripted' if self._config.actor.rest_scripted_fox_di else 'native'
          groups = {label: games} if self.specialist is None else {
              'learning': [g for g in games if g['env_id'] < self.specialist.count],
              'frozen': [g for g in games if g['env_id'] >= self.specialist.count]}
          for label, group in groups.items():
            if self.specialist is not None:
              regulation_games = [g for g in group if g['starting_stocks'] == 4]
              counts.update({label+'_reg_games': len(regulation_games),
                             label+'_reg_wins': sum(map(puff_won, regulation_games)),
                             label+'_reg_rest': sum(g['rest_kos'] for g in regulation_games),
                             label+'_reg_taken': sum(len(g['fox_deaths']) for g in regulation_games)})
            wins = [g for g in group if puff_won(g)]
            counts['matchups'][label] = dict(games=len(group), wins=len(wins),
                clean=sum(not g['rest_foul'] for g in wins),
                upthrows=[u for g in group for u in g['upthrows']],
                deaths=[d for g in group for d in g['fox_deaths']])
          print('rest_progress:', json.dumps(counts, separators=(',', ':')))
        if self.roster_balancer is not None:
          balancer = self.roster_balancer
          balancer.record(games or [], self._port)
          if self.roster_targets is None or step % self._config.opponent.roster_update_steps == 0:
            self.roster_targets = balancer.targets()
            self.actor.set_roster_targets(self.roster_targets)
            print('roster_lanes:', json.dumps(dict(
                step=int(step), names=balancer.names, target=self.roster_targets,
                playing=self.actor.roster_lane_counts(),
                win_rate=[round(float(x), 4) for x in balancer.win_rates()],
                games=[round(float(x), 1) for x in balancer.games]), separators=(',', ':')))
        if games and self._config.opponent.roster and self._config.runtime.log_game_stats:
          port_key = 'puff_port' if self._config.actor.rest_ko_reward else 'learner_port'
          logged_ports = (dict(learner_ports=[g[port_key] for g in games])
                          if self._config.actor.randomize_ports else dict(learner_port=self._port))
          print('roster_games:', json.dumps(
              dict(step=int(step), games=games, **logged_ports), separators=(',', ':')))
      actor_metrics = utils.map_nt(
          lambda *xs: np.mean(xs), *actor_metrics)

    with self.learner_profiler, jax.profiler.TraceAnnotation('rl/learner'):

      self._hidden_state, metrics = self._learner.ppo(
          fs_trajectories, self._hidden_state, step=step)
      with jax.profiler.TraceAnnotation('rl/kl_check'):
        self._learner.check_actor_kl(metrics)
      if self.specialist is not None:
        metrics['specialist_actor_kl'] = self.specialist.train(specialist_batches)

    return trajectories, dict(learner=metrics, actor=actor_metrics)

class Logger:

  def __init__(self, reduce_on_device: bool = True):
    self.buffer: list[dict] = []
    self._reduce_on_device = reduce_on_device

  def _pull_last_from_device(self):
    last = self.buffer.pop()
    if self._reduce_on_device:
      last = metrics_lib.to_host_means(last)
    else:
      last = jax.device_get(last)
      last = jax.tree.map(train_policy.mean, last)
    self.buffer.append(last)

  def record(self, to_log):
    if self.buffer:
      self._pull_last_from_device()

    self.buffer.append(to_log)

  def flush(self, step: int, extras: dict = {}) -> tp.Optional[dict]:
    if not self.buffer:
      return None

    self._pull_last_from_device()

    to_log = utils.map_nt(
        lambda *xs: np.mean(xs), *self.buffer)
    to_log.update(extras)
    train_lib.log_stats(to_log, step)
    self.buffer.clear()
    return to_log


def concise_name(name: str) -> str:
  if name == 'Master Player':
    return 'MP'
  return name

def reset_optimizer_steps(imitation_state: dict):
  for key in ['policy_optimizer', 'value_optimizer']:
    if key in imitation_state['state']:
      imitation_state['state'][key]['step'] = 0
    else:
      logging.warning(
          'Imitation checkpoint is missing %s state; using a fresh optimizer.',
          key)


def run(config: Config):
  with contextlib.ExitStack() as exit_stack:
    _run(config, exit_stack)

def _run(config: Config, exit_stack: contextlib.ExitStack):
  tag = config.runtime.tag or train_lib.get_experiment_tag()
  expt_dir = config.runtime.expt_dir
  if expt_dir is None:
    expt_dir = os.path.join(config.runtime.expt_root, tag)
    os.makedirs(expt_dir, exist_ok=True)
  logging.info('experiment directory: %s', expt_dir)

  if config.agent.path is not None:
    raise ValueError('Main agent path is not used, use `restore` instead')

  # Restore from existing checkpoint if it exists.
  restore_path = None
  restore_from_checkpoint = False
  pickle_path = os.path.join(expt_dir, 'latest.pkl')
  if os.path.exists(pickle_path):
    logging.info('Restoring from checkpoint %s', pickle_path)
    restore_path = pickle_path
    restore_from_checkpoint = True
  elif config.restore:
    restore_path = config.restore

  if config.teacher and config.restore:
    raise ValueError('Must pass exactly one of "teacher" and "restore".')

  if restore_path:
    rl_state = jax_saving.load_state_from_disk(restore_path)

    previous_config = flag_utils.dataclass_from_dict(
        Config, rl_state['rl_config'])

    if (restore_from_checkpoint and previous_config.restore
        and previous_config.restore != config.restore):
      raise ValueError(
          'Requested restore path does not match checkpoint: '
          f'{config.restore} (requested) != {previous_config.restore} (checkpoint)')

    previous_teacher = previous_config.teacher
    assert previous_teacher is not None

    if config.teacher and config.teacher != previous_teacher:
      assert restore_from_checkpoint
      logging.warning(
          'Overriding previous teacher in checkpoint: '
          f'{config.teacher} (requested) != {previous_teacher} (checkpoint)')

    if config.teacher is None:
      logging.info(f'Using teacher: {previous_teacher}')
      config.teacher = previous_teacher

    del previous_teacher
    teacher_state = jax_saving.load_state_from_disk(config.teacher)

    rl_delay = rl_state['config']['policy']['delay']
    teacher_delay = teacher_state['config']['policy']['delay']
    if rl_delay != teacher_delay:
      raise ValueError(
          'Teacher delay does not match RL state delay: '
          f'{teacher_delay} != {rl_delay}.')

    step = rl_state['step']
    logging.info('Restored at step %d', step)
  else:
    if not config.teacher:
      raise ValueError('Must pass "teacher" if not restoring.')

    logging.info(f'Initializing from teacher: {config.teacher}')
    teacher_state = jax_saving.load_state_from_disk(config.teacher)
    rl_state = teacher_state
    step = 0

    if config.value_function:
      if 'value_function' in teacher_state['config']:
        logging.warning(
            'Overriding existing teacher value function with %s', config.value_function)

      vf_state = jax_saving.load_state_from_disk(config.value_function)
      errors = train_vf.check_compatibility(vf_state, rl_state)
      if errors:
        raise ValueError('Incompatible Policy and VF:\n' + '\n'.join(errors))

      # TODO: share code with the merge_checkpoints script
      for key in vf_state['state']:
        if key in rl_state['state']:
          logging.warning(f'State "{key}" is being overridden from {config.value_function}')

      rl_state['state'].update(vf_state['state'])  # key names are compatible
      rl_state['config']['value_function'] = dict(
          separate_network_config=True,
          network=vf_state['config']['network'],
      )
    elif 'value_function' not in teacher_state['config']:
      raise ValueError('teacher was not trained with a value function')

    reset_optimizer_steps(rl_state)

  # This is a bit hacky, pretraining could be policy-only i.e. from
  # train_policy instead of train_lib but it works in practice.
  pretraining_config = flag_utils.dataclass_from_dict(
      train_lib.Config, rl_state['config'])
  value_function = train_lib.value_function_from_config(
      pretraining_config, rngs=nnx.Rngs(0))

  if config.override_delay is not None:
    for state in [rl_state, teacher_state]:
      state['config']['policy']['delay'] = config.override_delay

  teacher_policy = jax_saving.load_policy_from_state(teacher_state)
  policy = jax_saving.load_policy_from_state(rl_state)

  if config.remat:
    policy.enable_remat()

  learner = learner_lib.Learner(
      config=config.learner,
      teacher=teacher_policy,
      policy=policy,
      value_function=value_function,
  )

  learner.restore_from_imitation(rl_state['state'])

  PORT = config.opponent.roster_learner_port
  if not math.isfinite(config.actor.rest_weight_cap) or config.actor.rest_weight_cap < 0:
    raise ValueError('Rest weight cap must be finite and nonnegative')
  if not math.isfinite(config.actor.rest_initial_weight) or config.actor.rest_initial_weight < 0:
    raise ValueError('Initial Rest weight must be finite and nonnegative')
  if not math.isfinite(config.actor.rest_safe_ko_bonus) or config.actor.rest_safe_ko_bonus < 0:
    raise ValueError('Safe Rest KO bonus must be finite and nonnegative')
  if config.actor.rest_safe_ko_bonus and not config.actor.rest_ko_reward:
    raise ValueError('Safe Rest KO bonus requires native Rest scoring')
  if not math.isfinite(config.actor.rest_percent_potential) or config.actor.rest_percent_potential < 0:
    raise ValueError('Percent potential must be finite and nonnegative')
  if config.actor.rest_percent_potential and not config.actor.rest_ko_reward:
    raise ValueError('Percent potential requires Rest scoring')
  if config.actor.rest_one_stock_lanes and (
      not config.actor.rest_ko_reward or not 0 < config.actor.rest_one_stock_lanes < config.actor.num_envs):
    raise ValueError('Last-stock practice needs a Puff matchup with full-game lanes')
  if not 0 <= config.actor.rest_share_target <= 1 or (config.actor.rest_share_target and not config.actor.rest_ko_reward):
    raise ValueError('A positive Rest share target requires Rest scoring and must be at most 1')
  if config.actor.tipper_ko_reward and config.actor.knee_ko_reward:
    raise ValueError('Select one finish reward per learner')
  direct_ko = config.actor.tipper_ko_reward or config.actor.knee_ko_reward
  if direct_ko and (
      config.actor.rest_ko_reward or not config.actor.use_sim_envs or
      config.opponent.type != OpponentType.OTHER or config.opponent.train or
      config.opponent.co_training_mix or config.pool.enabled):
    raise ValueError('Direct KO scoring requires simulator singles with frozen opponents')
  if config.actor.randomize_ports and not (config.actor.rest_ko_reward or direct_ko):
    raise ValueError('Random learner ports require simulator finish scoring')
  if config.actor.rest_scripted_fox_di and (not config.actor.rest_ko_reward or config.opponent.co_training_mix):
    raise ValueError('Scripted throw DI requires a frozen Fox and Rest scoring')
  if config.actor.rest_ko_reward and (
      not config.actor.use_sim_envs or config.opponent.type != OpponentType.OTHER
      or config.opponent.train or config.pool.enabled):
    raise ValueError('Rest KO reward requires simulator singles with a Puff learner and an opponent roster')
  if PORT not in (1, 2) or (PORT == 2 and not config.opponent.roster):
    raise ValueError('roster_learner_port must be 1 or 2 for a frozen roster')
  ENEMY_PORT = 3 - PORT

  pool_archive = None
  pool_layout = None
  if config.pool.enabled:
    config.pool.validate()
    if not config.actor.use_sim_envs or not config.opponent.should_train():
      raise ValueError('Opponent pools require sim self-play with both current players training')
    if config.dolphin.infinite_time:
      raise ValueError('Opponent pools require finite matches: set dolphin.infinite_time=False')
    if len(config.agent.name) != 1 or len(config.agent.char or []) != 1:
      raise ValueError('The initial opponent pool supports one character and conditioned name')
    pool_archive = opponents_lib.Archive(
        config.pool.directory or os.path.join(expt_dir, 'opponents'), config.pool)
    for path in config.pool.history:
      pool_archive.import_path(path, 'history')
    for path in config.pool.anchors or [config.teacher]:
      pool_archive.import_path(path, 'anchor')
    if not config.pool.validated_snapshots_only:
      pool_archive.add_state(rl_state, 'history', f'step{step}', step)
    exit_stack.callback(pool_archive.flush)
    quantum = math.lcm(
        (os.cpu_count() or 1) if config.actor.async_envs and config.actor.inner_batch_size == -1
        else config.actor.get_inner_batch_size() if config.actor.async_envs else 1,
        64 if config.actor.gpu_inference else 1)
    pool_layout = opponents_lib.PoolLayout.build(
        config.actor.num_envs, config.pool.self_play, quantum)
    logging.info(
        'Opponent pool: %d self games + %d frozen games = %d sim envs; '
        'learner batch remains %d (self fraction %.3f)',
        pool_layout.self_envs, 2 * pool_layout.frozen_per_port,
        pool_layout.num_envs, 2 * config.actor.num_envs,
        pool_layout.self_envs / pool_layout.num_envs)

  batch_size = config.actor.num_envs
  frozen_groups = None
  specialist = None
  co_training_mix = None
  if config.opponent.co_training_mix:
    if not config.opponent.roster or config.opponent.train or config.pool.enabled:
      raise ValueError('Co-training requires a distinct opponent group in a roster')
    with open(config.opponent.co_training_mix) as stream:
      co_training_mix = json.load(stream)
  match_seeds = None
  roster_balancer = None
  group_chars = None
  if config.opponent.roster_adaptive and not config.opponent.roster:
    raise ValueError('roster_adaptive requires a frozen roster')
  roster_seed = config.opponent.roster_seed
  if roster_seed is not None and (roster_seed < 0 or not config.opponent.roster):
    raise ValueError('roster_seed requires a frozen roster and a nonnegative seed')
  if config.opponent.roster:
    if not config.actor.use_sim_envs or config.opponent.type != OpponentType.OTHER or pool_layout:
      raise ValueError('A frozen roster requires simulator training with a fixed opponent')
    frozen_groups, roster_chars = load_frozen_roster(
        config.opponent.roster, config.opponent.other, batch_size, co_training_mix)
    if config.opponent.roster_adaptive:
      opp = config.opponent
      group_chars, start = [], 0
      for count, _ in frozen_groups:
        if len(set(roster_chars[start:start + count])) != 1:
          raise ValueError('An adaptive roster needs one character per opponent')
        group_chars.append(roster_chars[start])
        start += count
      groups = len(frozen_groups)
      if (co_training_mix is not None or config.actor.randomize_ports or config.actor.rest_ko_reward
          or config.actor.rest_one_stock_lanes or len(set(group_chars)) != groups
          or not 1 <= opp.roster_min_lanes <= opp.roster_max_lanes
          or not groups * opp.roster_min_lanes <= batch_size <= groups * opp.roster_max_lanes
          or opp.roster_update_steps < 1 or opp.roster_winrate_halflife <= 0 or opp.roster_weight_floor <= 0):
        raise ValueError('An adaptive roster needs fixed ports, distinct frozen opponents and lane bounds that fit the batch')
      roster_names = [c.name for c in group_chars]
      restored_roster = rl_state.pop('roster_balancer', None)
      lanes = (RosterBalancer.restored_lanes(restored_roster, roster_names, batch_size,
                                             opp.roster_min_lanes, opp.roster_max_lanes)
               or [min(max(count, opp.roster_min_lanes), opp.roster_max_lanes) for count, _ in frozen_groups])
      if sum(lanes) != batch_size:
        raise ValueError('Starting roster lanes must lie within the adaptive lane bounds')
      # Resume with the lane counts the run had reached.
      frozen_groups = [(n, kwargs) for n, (_, kwargs) in zip(lanes, frozen_groups)]
      roster_chars = [c for c, n in zip(group_chars, lanes) for _ in range(n)]
      roster_balancer = RosterBalancer(roster_names, lanes, opp, restored_roster)
      logging.info('Adaptive roster starts with lanes %s', dict(zip(roster_names, lanes)))
    if co_training_mix is not None:
      count, actor_args = frozen_groups[0]
      restored = rl_state.pop('roster_learner', None)
      if rl_state.get('rl_config', {}).get('opponent', {}).get('co_training_mix') and restored is None:
        raise ValueError('Cannot resume co-training without the specialist optimizer and policy')
      seed_sha = co_training_mix['specialist']['sha256']
      # When rotating, resume this opponent's own optimizer and critic. A restart
      # within the same rotation always uses the joint checkpoint's newer state.
      if 'rotate_from' in co_training_mix and (restored is None or restored['seed_sha'] != seed_sha):
        recovery_path = co_training_mix['rotate_from']
        restored = None
        if recovery_path is not None:
          with open(recovery_path, 'rb') as recovery:
            restored = generic_saving.CustomUnpickler(recovery).load()
      specialist = RosterSpecialist(actor_args['state'], seed_sha, count, config, restored)
      if restored is not None:
        actor_args['state'] = dict(actor_args['state'], state={'policy': restored['state']['policy']})
      logging.info('Co-training %s on %d of %d lanes, specialist step %d',
                   co_training_mix['specialist']['characters'], count, batch_size, specialist.step)

  main_players = [dolphin_lib.AI() for _ in range(batch_size)]
  if config.opponent.type == OpponentType.CPU:
    opponent_players = [dolphin_lib.CPU() for _ in range(batch_size)]
  else:
    opponent_players = [dolphin_lib.AI() for _ in range(batch_size)]

  main_agent_kwargs = config.agent.get_kwargs()
  config.agent.check_allowed_chars(rl_state)
  main_agent_kwargs['state'] = rl_state
  agent_kwargs = {PORT: main_agent_kwargs}

  if config.opponent.type == OpponentType.CPU:
    names = itertools.islice(itertools.cycle(config.agent.name), batch_size)
    main_agent_kwargs['name'] = list(names)
    if config.agent.char is not None:
      chars = itertools.islice(itertools.cycle(config.agent.char), batch_size)
      for char, player in zip(chars, main_players):
        player.character = char
  else:
    if config.opponent.type == OpponentType.SELF:
      opponent_kwargs = main_agent_kwargs.copy()
      opponent_names = config.agent.name
      opponent_chars = config.agent.char
    elif config.opponent.type == OpponentType.OTHER:
      opponent_kwargs = {} if frozen_groups else config.opponent.other.get_kwargs()
      opponent_names = config.opponent.other.name
      opponent_chars = config.opponent.other.char
    else:
      raise ValueError(f'Unknown opponent type: {config.opponent.type}')

    name_combinations = list(itertools.product(
        config.agent.name, opponent_names))
    name_combination_batch = list(itertools.islice(
        itertools.cycle(name_combinations), batch_size))

    main_agent_names, opp_names = zip(*name_combination_batch)
    main_agent_kwargs['name'] = list(main_agent_names)
    opponent_kwargs['name'] = list(opp_names)

    agent_kwargs[ENEMY_PORT] = opponent_kwargs

    main_chars = [None] if config.agent.char is None else config.agent.char
    opp_chars_list = [None] if opponent_chars is None else opponent_chars

    char_combinations = list(itertools.product(main_chars, opp_chars_list))
    char_combination_batch = list(itertools.islice(
        itertools.cycle(char_combinations), batch_size))

    main_agent_chars, opp_agent_chars = zip(*char_combination_batch)
    for player, char in zip(main_players, main_agent_chars):
      if char is not None:
        player.character = char
    for player, char in zip(opponent_players, opp_agent_chars):
      if char is not None:
        player.character = char

  dolphin_kwargs = [
      dict(
          players={
              PORT: main_players[i],
              ENEMY_PORT: opponent_players[i],
          },
          **config.dolphin.to_kwargs(),
      ) for i in range(batch_size)
  ]
  practice_mask = np.zeros(batch_size, dtype=bool)
  if frozen_groups:
    del agent_kwargs[ENEMY_PORT]
    # Distribute last-stock starts proportionally across the roster. Contiguous
    # slices within each group preserve its six-stage rotation.
    offset = 0
    for count, _ in frozen_groups:
      budget = config.actor.rest_one_stock_lanes
      practice_count = round(budget * (offset+count)/batch_size) - round(budget * offset/batch_size)
      practice_mask[offset:offset+practice_count] = True
      offset += count
    for lane in np.flatnonzero(practice_mask):
      dolphin_kwargs[lane]['stocks'] = 1
    for player, character in zip(opponent_players, roster_chars):
      player.character = character
    if roster_seed is not None:
      from slippi_ai.sim_env.env import SUPPORTED_STAGES
      rng = np.random.default_rng(roster_seed)
      match_seeds = rng.integers(0, 2**31, size=batch_size).tolist()
      main_agent_kwargs['jax']['seed'] = int(rng.integers(2**31))
      start = 0
      for count, kwargs in frozen_groups:
        kwargs['jax']['seed'] = int(rng.integers(2**31))
        if config.dolphin.stage is melee.Stage.RANDOM_STAGE:
          stages = assign_roster_stages(
              roster_chars[start:start + count], SUPPORTED_STAGES, roster_seed)
          for lane, stage in enumerate(stages, start):
            dolphin_kwargs[lane]['stage'] = stage
        start += count
      logging.info('Seeded frozen roster with seed %d', roster_seed)

  env_kwargs: dict[str, tp.Any] = dict(swap_ports=False)
  if config.actor.async_envs:
    env_kwargs.update(
        num_steps=config.actor.num_env_steps,
        inner_batch_size=config.actor.get_inner_batch_size(),
    )

  build_actor = lambda: evaluators.RolloutWorker(
      agent_kwargs=agent_kwargs,
      dolphin_kwargs=dolphin_kwargs,
      env_kwargs=env_kwargs,
      num_envs=config.actor.num_envs,
      async_envs=config.actor.async_envs,
      use_gpu=config.actor.gpu_inference,
      use_fake_envs=config.actor.use_fake_envs,
  )

  if config.actor.use_sim_envs:
    if config.opponent.type == OpponentType.CPU:
      raise ValueError('Sim env only supports AI-vs-AI opponents.')
    if config.actor.async_envs:
      if config.actor.num_envs % config.actor.get_inner_batch_size():
        raise ValueError(
            f'num_envs={config.actor.num_envs} must be divisible by '
            f'inner_batch_size={config.actor.get_inner_batch_size()} for sim RL.')
    if config.agent.batch_steps > policy.delay:
      raise ValueError(
          f'agent.batch_steps={config.agent.batch_steps} exceeds policy delay '
          f'{policy.delay} for sim RL.')
    if config.actor.rollout_length % max(1, config.agent.batch_steps):
      raise ValueError('agent.batch_steps must divide rollout_length for sim RL.')

    def build_actor() -> evaluators.AbstractRolloutWorker:
      from slippi_ai.sim_env import jax_rollout

      rollout_agent_kwargs: dict[int | tuple[int, ...], dict]
      if config.opponent.should_train():
        merged_kwargs = agent_kwargs[PORT].copy()
        merged_kwargs['name'] = main_agent_names + opp_names  # type: ignore
        rollout_agent_kwargs = {(1, 2): merged_kwargs}
      else:
        rollout_agent_kwargs = {k: v for k, v in agent_kwargs.items()}

      return jax_rollout.JaxSimRolloutWorker(
          agent_kwargs=rollout_agent_kwargs,
          dolphin_kwargs=(list(itertools.islice(itertools.cycle(dolphin_kwargs),
                                               pool_layout.num_envs))
                          if pool_layout else dolphin_kwargs),
          num_envs=pool_layout.num_envs if pool_layout else config.actor.num_envs,
          rollout_length=config.actor.rollout_length,
          use_fake_envs=config.actor.use_fake_envs,
          async_envs=config.actor.async_envs,
          inner_batch_size=(pool_layout.num_envs // (os.cpu_count() or 1)
                            if pool_layout and config.actor.inner_batch_size == -1
                            else config.actor.get_inner_batch_size()),
          # When there's a single ppo batch we immediately use the trajectory
          # data without invalidating it by calling rollout again, so there's
          # no need to make a copy of the data. TODO: we could always avoid
          # the copy only on the last rollout.
          copy_data=config.learner.ppo.num_batches > 1,
          keep_agent_outputs_on_device=config.actor.keep_agent_outputs_on_device,
          keep_frozen_logits=config.actor.keep_frozen_logits,
          # The pool's current agent already contains both learner ports in
          # order. Return it intact: splitting and Trajectory.batch would use
          # NumPy to pull all logits to the host, then upload them again.
          per_agent_outputs=True,
          pool_archive=pool_archive,
          pool_layout=pool_layout,
          frozen_groups=frozen_groups,
          trainable_roster_group=0 if specialist is not None else None,
          roster_capacity=config.opponent.roster_max_lanes if roster_balancer is not None else None,
          roster_characters=group_chars,
          seeds=match_seeds,
          rest_reward_port=PORT if config.actor.rest_ko_reward else None,
          knee_reward_port=PORT if config.actor.knee_ko_reward else None,
          tipper_reward_port=PORT if config.actor.tipper_ko_reward else None,
          randomize_ports=config.actor.randomize_ports,
          rest_safe_ko=bool(config.actor.rest_safe_ko_bonus),
          rest_scripted_fox_di=config.actor.rest_scripted_fox_di,
          rest_fox_min_di_degrees=config.actor.rest_fox_min_di_degrees,
          rest_inactivity_grace=(config.actor.rest_inactivity_grace
                                 if config.actor.rest_inactivity_cost_per_second else None),
      )

  learner_manager = LearnerManager(
      config=config,
      learner=learner,
      port=PORT,
      enemy_port=ENEMY_PORT,
      practice_mask=practice_mask,
      build_actor=build_actor,
      exit_stack=exit_stack,
      specialist=specialist,
      roster_balancer=roster_balancer,
  )
  if config.actor.rest_share_target:
    previous_target = rl_state.get('rl_config', {}).get('actor', {}).get('rest_share_target')
    restored_weight = (0. if previous_target is not None and previous_target != config.actor.rest_share_target
                       else float(rl_state.get('rest_share_weight', learner_manager.rest_weight)))
    learner_manager.rest_weight = min(restored_weight, config.actor.rest_weight_cap)
  if pool_archive:
    pool_archive.prune(learner_manager.actor.pool.protected_ids())

  pool_frames_per_step = ((2 if config.opponent.should_train() else 1) *
                          config.actor.num_envs * config.actor.rollout_length *
                          config.learner.ppo.num_batches)
  last_pool_snapshot = last_pool_refresh = step

  def update_pool(current_step):
    nonlocal last_pool_snapshot, last_pool_refresh
    if pool_archive is None:
      return
    pool = learner_manager.actor.pool
    if (not config.pool.validated_snapshots_only and
        (current_step - last_pool_snapshot) * pool_frames_per_step >= config.pool.snapshot_frames):
      state = dict(config=rl_state['config'], name_map=rl_state['name_map'],
                   state={'policy': learner.policy_variables()}, rl_config=dataclasses.asdict(config))
      pool_archive.add_state(state, 'history', f'step{current_step}', current_step)
      last_pool_snapshot = current_step
      pool.request_refresh()
    if (current_step - last_pool_refresh) * pool_frames_per_step >= config.pool.refresh_frames:
      pool.request_refresh()
      last_pool_refresh = current_step
    pool.try_refresh()
    pool_archive.prune(pool.protected_ids())
    pool_archive.flush()

  step_profiler = utils.Profiler()

  MINUTES_PER_FRAME = 60 * 60

  if config.opponent.type == OpponentType.SELF:
    rev = lambda x: x[::-1]
    ordered_name_combinations: list[tuple[str, str]] = []
    for i, n1 in enumerate(config.agent.name):
      for j, n2 in enumerate(config.agent.name):
        if i < j:
          ordered_name_combinations.append((n1, n2))

    ordered_name_combination_indices: dict[tuple[str, str], list[int]] = {
        nc: [] for nc in ordered_name_combinations
    }
    reversed_name_combination_indices: dict[tuple[str, str], list[int]] = {
        nc: [] for nc in ordered_name_combinations
    }

    for i, nc in enumerate(name_combination_batch):
      if nc in ordered_name_combination_indices:
        ordered_name_combination_indices[nc].append(i)
      elif rev(nc) in reversed_name_combination_indices:
        reversed_name_combination_indices[rev(nc)].append(i)

    def get_name_matchup_stats(states: Game) -> dict:
      tm_kos = reward.ko_diff(states)  # [T, P, B]
      bm_kos = tm_kos.mean(axis=(0, 1))  # [B]
      stats = {}
      for nc, indices in ordered_name_combination_indices.items():
        key = '_'.join(map(concise_name, nc))
        ko_diff = np.concatenate([
            bm_kos[indices],
            -bm_kos[reversed_name_combination_indices[nc]],
        ], axis=0).mean() * MINUTES_PER_FRAME
        stats[key] = dict(ko_diff=ko_diff)
      return stats

  def get_log_data(
      trajectories: list[evaluators.Trajectory],
      metrics: dict,
  ) -> dict:
    step_time = step_profiler.mean_time()
    sps = 1 / step_time
    frames_per_rollout = config.actor.num_envs * config.actor.rollout_length
    if config.opponent.should_train():
      frames_per_rollout *= 2
    fps = len(trajectories) * frames_per_rollout * sps
    mps = fps / (60 * 60)

    timings = dict(
        rollout=learner_manager.rollout_profiler.mean_time(),
        learner_total=learner_manager.learner_profiler.mean_time(),
        reset=learner_manager.reset_profiler.mean_time(),
        total=step_time,
        sps=sps,
        fps=fps,
        mps=mps,
    )
    if pool_layout is not None:
      timings['sim_fps'] = (len(trajectories) * pool_layout.num_envs *
                            config.actor.rollout_length * sps)
    timings['actor'] = utils.map_nt(
        lambda x: x * 1000, metrics['actor'].pop('timing'))

    # non-fused learner
    if 'timing' in metrics['learner']:
      timings['learner'] = metrics['learner'].pop('timing')

    if not config.runtime.log_game_stats and config.opponent.type == OpponentType.SELF:
      metrics['timings'] = timings
      return metrics

    states: Game = utils.map_nt(
        lambda *xs: np.stack(xs, axis=1),
        *[t.states for t in trajectories])

    p0_stats = reward.player_stats(
        states.p0, states.p1, states.stage,
        stalling_threshold=config.learner.reward.stalling_threshold)

    if config.opponent.type == OpponentType.SELF:
      deduplicated_states = utils.map_single_structure(
          lambda x: x[:, :, :batch_size], states)
      metrics['by_name'] = get_name_matchup_stats(deduplicated_states)
    else:
      metrics['ko_diff'] = reward.ko_diff(states) * MINUTES_PER_FRAME

    metrics.update(
        timings=timings,
        p0=p0_stats,
    )
    return metrics

  logger = Logger(reduce_on_device=config.runtime.reduce_metrics_on_device)
  steps_per_epoch = config.learner.ppo.num_batches
  frames_per_step = config.actor.num_envs * config.actor.rollout_length
  starting_step = step

  def flush(epoch: int):
    total_steps = epoch * steps_per_epoch
    total_frames = total_steps * frames_per_step
    extras = dict(
        total_frames=total_frames,
        run_learner_frames=max(0, epoch - starting_step + 1) * pool_frames_per_step,
        run_sim_frames=(max(0, epoch - starting_step + 1) * steps_per_epoch *
                        config.actor.rollout_length *
                        (pool_layout.num_envs if pool_layout else config.actor.num_envs)),
    )
    if specialist is not None:
      extras['run_specialist_frames'] = (
          max(0, epoch - starting_step + 1) * steps_per_epoch *
          config.actor.rollout_length * specialist.count)

    metrics = logger.flush(total_steps, extras=extras)
    if metrics is None:
      return

    for profiler in [
        step_profiler, learner_manager.rollout_profiler,
        learner_manager.learner_profiler, learner_manager.reset_profiler,
    ]:
      profiler.reset()

    print('\nStep:', epoch)

    timings: dict = metrics['timings']
    timings = utils.map_nt(lambda v: f'{v:.3f}', timings)
    print(timings)

    learner_metrics = metrics['learner']
    post_update = learner_metrics['post_update']
    mean_actor_kl = post_update['actor_kl']['mean']
    max_actor_kl = post_update['actor_kl']['max']
    print(f'actor_kl: mean={mean_actor_kl:.3g} max={max_actor_kl:.3g}')
    if config.actor.rest_ko_reward:
      opt_stats = dict(
          step=int(epoch), policy_updates=int(learner.policy_optimizer.step[...]),
          actor_kl=float(mean_actor_kl), teacher_kl=float(post_update['teacher_kl']))
      if specialist is not None:
        opt_stats.update(fox_updates=int(specialist.learner.policy_optimizer.step[...]),
                         fox_kl=float(learner_metrics['specialist_actor_kl']))
      print('rest_optimizer:', json.dumps(opt_stats))
    if specialist is not None:
      print(f'specialist_step: {specialist.step} lanes={specialist.count} '
            f'actor_kl={learner_metrics["specialist_actor_kl"]:.3g} '
            f'specialist_policy_updates={int(specialist.learner.policy_optimizer.step[...])} '
            f'primary_policy_updates={int(learner.policy_optimizer.step[...])}')
    teacher_kl = post_update['teacher_kl']
    print(f'teacher_kl: {teacher_kl:.3g}')
    if 'entropy' in post_update:
      print(f'policy_entropy: {post_update["entropy"]:.3g}')
    if 'advantages' in learner_metrics:
      print('advantages:', learner_metrics['advantages'])
    gradient_norms = [m['grad_global_norm'] for m in learner_metrics['ppo_step'].values()
                      if 'grad_global_norm' in m]
    if gradient_norms:
      print(f'policy_grad_norm: {max(gradient_norms):.3g}')
    print(f'uev: {learner_metrics["value"]["uev"]:.3f}')
    if 'p0' in metrics:
      print('player_stats:', metrics['p0'])
    if pool_archive is not None:
      print('opponent_pool:', learner_manager.actor.pool.metrics())
    if config.opponent.type is not OpponentType.SELF:
      print(f'ko_diff: {metrics["ko_diff"]:.3f}')

  maybe_flush = utils.Periodically(flush, config.runtime.log_interval)

  rl_config_dict = dataclasses.asdict(config)

  def save(step: int):
    combined_state = dict(
        state=learner.get_state(),
        # Must be rl_state's config, not the teacher's: the two differ when a
        # separate value function is merged in (config.value_function), and
        # saving the teacher's config would drop that override, breaking the
        # next restore.
        config=rl_state['config'],
        name_map=rl_state['name_map'],
        step=step,
        rl_config=rl_config_dict,
    )
    if specialist is not None:
      combined_state['roster_learner'] = specialist.checkpoint()
    if roster_balancer is not None:
      combined_state['roster_balancer'] = roster_balancer.checkpoint(
          learner_manager.roster_targets or learner_manager.actor.roster_lane_counts())
    if config.actor.rest_share_target:
      combined_state['rest_share_weight'] = learner_manager.rest_weight
    pickled_state = pickle.dumps(combined_state)
    logging.info('saving state to %s', pickle_path)
    # Write then rename, so that being killed mid-write doesn't leave a
    # truncated checkpoint.
    tmp_path = pickle_path + '.tmp'
    with open(tmp_path, 'wb') as f:
      f.write(pickled_state)
    os.replace(tmp_path, pickle_path)

  maybe_save = utils.Periodically(save, config.runtime.save_interval)

  reset_interval = config.runtime.reset_every_n_steps
  if reset_interval:
    reset_interval = reset_interval // steps_per_epoch

  if not config.dolphin.infinite_time:
    logging.info('Finite time mode, disabling env resets')
    reset_interval = None
  elif config.actor.use_sim_envs:
    logging.info('Sim envs, disabling env resets')
    reset_interval = None

  profile_dir = os.path.join(expt_dir, 'profile')
  profile_active = False

  def stop_profile():
    nonlocal profile_active
    if profile_active:
      profile_active = False
      logging.info('Stopping jax profiler trace')
      jax.profiler.stop_trace()

  # Export a partial capture on a graceful stop or an exception, too.
  exit_stack.callback(stop_profile)

  # The first SIGINT/SIGTERM ends the loop below, which then saves.
  stop = exit_stack.enter_context(train_policy.StopOnSignal())

  for i in range(config.runtime.max_step):
    if stop.signal is not None:
      logging.info(
          'Received %s at step %d, stopping.', stop.signal.name, step)
      break

    if i == config.runtime.profile_start:
      logging.info('Starting jax profiler trace in %s', profile_dir)
      profile_options = jax.profiler.ProfileOptions()
      # NNX's many Python calls fill the trace event buffer in ~one step.
      # Keep explicit phase markers and device events without tracing every
      # Python call; collect Python/native stacks in a separate CPU profile.
      profile_options.python_tracer_level = 0
      profile_options.raise_error_on_start_failure = True
      jax.profiler.start_trace(
          profile_dir, create_perfetto_trace=True,
          profiler_options=profile_options)
      profile_active = True
    elif i == config.runtime.profile_stop:
      stop_profile()

    with jax.profiler.StepTraceAnnotation('rl_step', step_num=step):
      with step_profiler:
        if i > 0 and reset_interval and i % reset_interval == 0:
          logging.info('Resetting environments')
          learner_manager.reset_env()

        if step == config.learner.optimizer_burnin_epochs + config.learner.value_burnin_epochs:
          logging.info('Burnin complete, starting policy updates')
          # metrics change shape b/c ppo steps goes from 1 to 2
          flush(step-1)
        elif step == config.learner.value_burnin_epochs:
          logging.info('Policy optimizer burnin')
          # metrics change shape b/c ppo steps goes from 0 to 1
          flush(step-1)
        elif step == 0:
          logging.info('Value function burnin')

        trajectories, metrics = learner_manager.step(step)

      with jax.profiler.TraceAnnotation('rl/metrics'):
        logger.record(get_log_data(trajectories, metrics))
        maybe_flush(step)

      step += 1
      with jax.profiler.TraceAnnotation('rl/checkpoint'):
        update_pool(step)
        maybe_save(step)

  stop_profile()
  save(step)
