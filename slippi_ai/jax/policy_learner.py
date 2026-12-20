
import dataclasses
import logging
import math
from typing import Optional
import typing as tp
import types

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from slippi_ai import data as data_lib, reward as reward_lib
from slippi_ai.data import Frames
from slippi_ai.jax.policies import Policy, ControllerType
from slippi_ai.jax.networks import RecurrentState
from slippi_ai.jax import jax_utils, rl_lib
from slippi_ai.jax.jax_utils import swap_axes


Array = jax.Array

@dataclasses.dataclass
class LRDecayConfig:
  # Allow float for scientific notation at the command line.
  steps: tp.Optional[float] = None
  alpha: float = 0.1  # final lr multiplier

@dataclasses.dataclass
class AWRConfig:
  """Advantage-weighted regression, a form of offline RL.

  Weights each step of the imitation loss by exp(advantage / beta), where the
  advantage is the discounted return that followed the action, summed to the
  end of the game, minus a prediction of it. The rewards come from the training
  config's reward and the discount from reward_halflife.

  The prediction comes from the value function when one is being trained
  (learner.Learner), which is then regressed on those same returns. Otherwise
  (PolicyLearner) it comes from a small value head on the policy network's
  outputs, which costs far less than a value function to train.

  The defaults are HAL's (https://ericyuegu.com/hillclimbing-melee), with beta
  rescaled like the reward in reward.RewardConfig.hal.
  """
  enabled: bool = False
  # Temperature, in units of reward. Lower concentrates the weight on the
  # highest advantages.
  beta: float = 150 / reward_lib.HAL_REWARD_SCALE
  # Cap on the weights, applied before they are normalized to have mean 1.
  max_weight: float = 10
  # Number of policy updates before the weights take effect, so that the value
  # function has had time to become a useful baseline.
  start_step: int = 4096
  # Hidden size of the value head, which is used when no value function is
  # being trained.
  value_head_size: int = 256

  def validate(self):
    if self.beta <= 0:
      raise ValueError(f'AWR beta must be positive, got {self.beta}.')
    if self.max_weight <= 1:
      raise ValueError(
          f'AWR max_weight must be greater than 1, got {self.max_weight}.')

@dataclasses.dataclass
class LearnerConfig:
  learning_rate: float = 1e-4
  lr_decay: LRDecayConfig = dataclasses.field(default_factory=LRDecayConfig)
  weight_decay: float = 0
  nesterov_momentum: bool = False
  # Linear warmup from 0 over this many steps (0 disables); applied before
  # the (optional) cosine decay.
  lr_warmup_steps: float = 0
  # Global-norm gradient clipping (0 disables).
  max_grad_norm: float = 0
  use_shard_map: bool = True
  combined: bool = False
  explicit_pmean: bool = False
  smap_optimizer: bool = True
  pack_data: bool = False
  bf16: bool = False
  remat: bool = False
  # Half-life of the rewards, in seconds, for the value function and AWR.
  reward_halflife: float = rl_lib.DEFAULT_HALFLIFE_SECONDS
  awr: AWRConfig = dataclasses.field(default_factory=AWRConfig)

  def return_discount(self) -> Optional[float]:
    """Per-frame discount for the returns that the data source must provide."""
    if not self.awr.enabled:
      return None
    return rl_lib.discount_from_halflife(self.reward_halflife)


def make_lr_schedule(config: 'LearnerConfig'):
  """Constant or cosine-decayed learning rate with optional linear warmup."""
  warmup = int(config.lr_warmup_steps)
  if config.lr_decay.steps is None:
    if warmup == 0:
      return config.learning_rate
    return optax.join_schedules(
        [optax.linear_schedule(0.0, config.learning_rate, warmup),
         optax.constant_schedule(config.learning_rate)], [warmup])
  if warmup == 0:
    return optax.cosine_decay_schedule(
        init_value=config.learning_rate,
        decay_steps=int(config.lr_decay.steps),
        alpha=config.lr_decay.alpha)
  return optax.warmup_cosine_decay_schedule(
      init_value=0.0, peak_value=config.learning_rate,
      warmup_steps=warmup, decay_steps=int(config.lr_decay.steps),
      end_value=config.learning_rate * config.lr_decay.alpha)


def make_optimizer(config: 'LearnerConfig') -> optax.GradientTransformation:
  """AdamW on the configured schedule, with optional global-norm clipping."""
  tx = optax.adamw(
      make_lr_schedule(config),
      weight_decay=config.weight_decay,
      nesterov=config.nesterov_momentum)
  if config.max_grad_norm > 0:
    tx = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), tx)
  return tx

# TODO: move to jax_utils
P = tp.ParamSpec('P')
T = tp.TypeVar('T')

def jit_method(
    method: tp.Callable,
    *,
    donate_argnums: Optional[int | tuple[int, ...]] = None,
    static_argnames: tp.Optional[tp.Iterable[str]] = None,
) -> tp.Callable:
  if not isinstance(method, types.MethodType):
    raise TypeError('jit_method can only be applied to methods.')

  if donate_argnums is None:
    donate_argnums = ()
  elif isinstance(donate_argnums, int):
    donate_argnums = (donate_argnums,)

  jitted = nnx.jit(
      donate_argnums=(0,) + tuple(i+1 for i in donate_argnums),
      static_argnames=static_argnames,
  )(method.__func__)

  return nnx.cached_partial(jitted, method.__self__)

Metrics = dict[str, tp.Any]

def _policy_loss_fn(
    policy: Policy, frames: Frames, initial_states: RecurrentState,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState]:
  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  tm_loss, tm_metrics, final_states = policy.imitation_loss(tm_frames, initial_states)
  bm_loss = jnp.mean(tm_loss, axis=0)
  bm_metrics = jax.tree.map(swap_axes, tm_metrics)
  return bm_loss, bm_metrics, final_states

def awr_weights(
    advantages: Array,
    beta: float,
    max_weight: float,
    active: Array | bool = True,
) -> tuple[Array, Metrics]:
  """Computes the weights exp(advantage / beta), capped and with mean 1.

  Args:
    advantages: Advantages of any shape.
    beta: Temperature, in the units of the advantages.
    max_weight: Cap on the weights, applied before normalization.
    active: If false the weights are all 1; the metrics still describe the
      weights that would have been used.

  Returns:
    The weights and metrics, all with the shape of the advantages.
  """
  advantages = advantages.astype(jnp.float32)
  max_log_weight = math.log(max_weight)
  log_weights = jnp.minimum(advantages / beta, max_log_weight)
  # Normalizing in log space, relative to the largest weight, stays finite and
  # accurate even if every weight would underflow.
  relative = log_weights - jnp.max(log_weights)
  log_mean_weight = jax.nn.logsumexp(relative) - math.log(relative.size)
  weights = jnp.exp(relative - log_mean_weight)

  # Effective sample size as a fraction of the batch.
  ess = 1 / jnp.mean(jnp.square(weights))

  broadcast = lambda x: jnp.full(weights.shape, x, dtype=jnp.float32)
  metrics = dict(
      advantage=advantages,
      abs_advantage=jnp.abs(advantages),
      capped=(log_weights >= max_log_weight).astype(jnp.float32),
      max_weight=broadcast(jnp.max(weights)),
      ess=broadcast(ess),
      active=broadcast(active),
  )

  weights = jnp.where(active, weights, jnp.ones_like(weights))
  return weights, metrics

ValueHeadParams = tuple[Array, Array, Array, Array]

def value_head_apply(params: ValueHeadParams, outputs: Array) -> Array:
  """Applies a ValueHead with the given parameters to network outputs."""
  hidden_kernel, hidden_bias, output_kernel, output_bias = params
  hidden = jax.nn.gelu(outputs.astype(jnp.float32) @ hidden_kernel + hidden_bias)
  return jnp.squeeze(hidden @ output_kernel + output_bias, -1)

class ValueHead(nnx.Module):
  """Predicts returns from the policy network's outputs, for AWR.

  This is the baseline for the advantages when no value function is being
  trained. It isn't part of the policy and doesn't pass gradients to it, so
  it affects the policy only through the AWR weights.
  """

  def __init__(self, input_size: int, hidden_size: int, rngs: nnx.Rngs):
    self.hidden = nnx.Linear(input_size, hidden_size, rngs=rngs)
    self.output = nnx.Linear(hidden_size, 1, rngs=rngs)

  def params(self) -> ValueHeadParams:
    return (
        self.hidden.kernel[...], self.hidden.bias[...],
        self.output.kernel[...], self.output.bias[...],
    )

  def __call__(self, outputs: Array) -> Array:
    return value_head_apply(self.params(), outputs)

def _train_value_head(
    value_head: ValueHead,
    optimizer: nnx.Optimizer,
    outputs: Array,
    returns: Array,
):
  """Regresses the value head on the returns that followed some outputs."""
  def loss_fn(value_head: ValueHead):
    return jnp.mean(jnp.square(returns - value_head(outputs)))

  optimizer.update(value_head, nnx.grad(loss_fn)(value_head))

def _awr_loss_fn(
    policy: Policy,
    frames: Frames,
    initial_states: RecurrentState,
    value_head_params: ValueHeadParams,
    active: Array | bool,
    awr: AWRConfig,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState, Array, Array]:
  """Imitation loss weighted by advantages relative to a value head.

  The policy at state t predicts the action that takes effect after its
  delay, and is credited with the return from there on (see
  data.delayed_frames). The value head predicts that return from the policy
  network's output at state t, so it knows just what the policy knew.

  The reported policy loss stays unweighted so that it is comparable to
  plain imitation; the loss that is actually minimized is the weighted_loss.

  Returns:
    The loss [B], metrics [B, T], final states, and the network outputs
    [B, T, O] and returns [B, T] for training the value head.
  """
  if isinstance(frames.returns, tuple):
    raise ValueError(
        'AWR needs frames with returns; see Batch.to_frames(with_returns=True).')

  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  tm_frames = data_lib.delayed_frames(tm_frames, policy.skip_delay)
  unroll = policy.unroll_with_outputs(tm_frames, initial_states)

  outputs = jax.lax.stop_gradient(unroll.outputs)
  values = value_head_apply(value_head_params, outputs)
  # The returns are kept in float32 as they don't work well in bf16.
  returns = tm_frames.returns.astype(jnp.float32)
  advantages = returns - values

  weights, awr_metrics = awr_weights(
      advantages, awr.beta, awr.max_weight, active)
  weighted_loss = unroll.imitation_loss.astype(jnp.float32) * weights

  value_loss = jnp.square(advantages)
  _, variance = jax_utils.mean_and_variance(returns)

  tm_metrics = dict(
      policy=dict(unroll.metrics, weighted_loss=weighted_loss),
      value={
          'loss': value_loss,
          # Note: full_like raises an error due to pvary.
          'variance': jnp.full(value_loss.shape, variance),
          'uev': value_loss / (variance + 1e-8),  # unexplained variance
      },
      awr=awr_metrics,
  )

  bm_loss = jnp.mean(weighted_loss, axis=0)
  bm_metrics = jax.tree.map(swap_axes, tm_metrics)
  return (
      bm_loss, bm_metrics, unroll.final_state,
      swap_axes(outputs), swap_axes(returns),
  )


def check_compute_dtypes(policy: Policy[ControllerType]) -> dict[str, str]:
  """Return a dict of component name -> compute dtype for key parts of the policy.

  Useful to verify that bf16 is actually flowing through the intended components.
  Uses jax.eval_shape so no actual computation is done.
  Simulates bf16 compute by casting params to bf16 first.
  """
  policy = jax_utils.cast_params_to_dtype(policy, jnp.bfloat16)
  rngs = nnx.Rngs(0)
  B = (1,)
  dummy_sa = policy.network.dummy(B)

  results = {}

  from slippi_ai.jax import networks
  assert isinstance(policy.network, networks.SimpleEmbedNetwork)

  # Enhanced embed output before the compute_dtype cast. The simple embed
  # module is not an nnx.Module, which nnx.eval_shape needs.
  if isinstance(policy.network._embed_module, nnx.Module):
    results['enhanced_embed_out'] = str(
        jax_utils.eval_shape_method(policy.network._embed_module.__call__, dummy_sa).dtype)

  # After compute_dtype cast in _embed
  results['embed_out'] = str(
      jax_utils.eval_shape_method(policy.network._embed, dummy_sa).dtype)

  # Main network (TransformerLike) output
  init_state = policy.network.initial_state(B, rngs)
  net_out, _ = jax_utils.eval_shape_method(policy.network.step, dummy_sa, init_state)
  results['network_out'] = str(net_out.dtype)

  # Controller head encoder output
  from slippi_ai.jax import controller_heads
  ctrl_head = policy._controller_head
  if isinstance(ctrl_head, controller_heads.AutoRegressive):
    enc_out = jax_utils.eval_shape_method(ctrl_head.encoder.__call__, net_out)
    enc_leaves = jax.tree_util.tree_leaves(enc_out)
    if enc_leaves:
      results['controller_head_encoder_out'] = str(enc_leaves[0].dtype)

  # ControllerRNN (if present)
  embed_mod = policy.network._embed_module
  if isinstance(embed_mod, networks.EnhancedEmbedModule) and embed_mod._use_controller_rnn:
    crnn = embed_mod._controller_rnns[0]
    crnn_out = jax_utils.eval_shape_method(crnn.unroll, dummy_sa.action)
    results['controller_rnn_out'] = str(crnn_out.dtype)

  return results


class PolicyLearner(nnx.Module):

  def __init__(
      self,
      policy: Policy,
      config: LearnerConfig,
      mesh: tp.Optional[jax.sharding.Mesh] = None,
      compile: bool = True,
      rngs: tp.Optional[nnx.Rngs] = None,
  ):
    self.policy = policy
    self.compile = compile
    self.config = config

    if config.bf16:
      dtypes = check_compute_dtypes(policy)
      logging.info('bf16 compute dtypes: %s', dtypes)

    if config.remat:
      logging.info('Enabling remat for policy')
      self.policy.enable_remat()

    self.policy_optimizer = nnx.Optimizer(
        policy, make_optimizer(config), wrt=nnx.Param)

    awr = config.awr
    if awr.enabled:
      awr.validate()

      self.value_head = ValueHead(
          policy.network.output_size, awr.value_head_size,
          rngs or nnx.Rngs(0))
      self.value_head_optimizer = nnx.Optimizer(
          self.value_head, optax.adamw(config.learning_rate), wrt=nnx.Param)

      # Not a functools.partial, as nnx.grad can't resolve its signature.
      def awr_loss_fn(
          policy: Policy,
          frames: Frames,
          initial_states: RecurrentState,
          value_head_params: ValueHeadParams,
          active: Array,
      ):
        return _awr_loss_fn(
            policy, frames, initial_states, value_head_params, active, awr)

      # Everything that the jitted steps use has to be set before they are
      # built, as nnx.cached_partial doesn't see attributes added afterwards.
      self._awr_loss_fn = awr_loss_fn
      self.jit_awr_step = jit_method(self._awr_step, static_argnames=('train',))

    self.jit_step = jit_method(self._step, static_argnames=('train',))

    if mesh is not None:
      jax_utils.replicate_module(self, mesh)

    if config.use_shard_map:
      if mesh is None:
        raise ValueError('mesh must be provided when use_shard_map is True.')

      loss_fn = (jax_utils.with_bf16_compute(_policy_loss_fn)
                 if config.bf16 else _policy_loss_fn)
      train_dtype = jnp.bfloat16 if config.bf16 else None

      self.sharded_train = jax_utils.data_parallel_train(
          module=self.policy,
          optimizer=self.policy_optimizer,
          loss_fn=_policy_loss_fn,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
          dtype=train_dtype,
      )

      self.sharded_run = jax_utils.shard_map_loss_fn(
          module=self.policy,
          loss_fn=loss_fn,
          mesh=mesh,
      )

      if awr.enabled:
        # The policy also outputs what the value head trains on, the network
        # outputs and returns, both split by batch. The weights are
        # normalized within each device's share of the batch.
        value_head_specs = (jax_utils.data_spec(0), jax_utils.data_spec(0))

        self.sharded_train_awr = jax_utils.data_parallel_train(
            module=self.policy,
            optimizer=self.policy_optimizer,
            loss_fn=self._awr_loss_fn,
            mesh=mesh,
            extra_out_specs=value_head_specs,
            explicit_pmean=config.explicit_pmean,
            smap_optimizer=config.smap_optimizer,
            pack_data=config.pack_data,
            dtype=train_dtype,
        )

        self.sharded_run_awr = jax_utils.shard_map_loss_fn(
            module=self.policy,
            loss_fn=(jax_utils.with_bf16_compute(self._awr_loss_fn)
                     if config.bf16 else self._awr_loss_fn),
            mesh=mesh,
            extra_out_specs=value_head_specs,
        )

        self.jit_train_value_head = nnx.cached_partial(
            nnx.jit(_train_value_head, donate_argnums=(0, 1)),
            self.value_head, self.value_head_optimizer)

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    state = self.policy.initial_state(batch_size, rngs)
    if self.config.bf16:
      state = jax_utils.cast_floats_to_dtype(state, jnp.bfloat16)
    return state

  def _step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for policy."""
    tm_frames: Frames = jax.tree.map(swap_axes, bm_frames)

    def loss_fn(policy: Policy):
      if self.config.bf16:
        policy = jax_utils.cast_params_to_dtype(policy, jnp.bfloat16)
      loss, metrics, final_states = policy.imitation_loss(tm_frames, initial_states)
      loss = jnp.mean(loss)
      return loss, (metrics, final_states)

    if train:
      (loss, (tm_metrics, final_states)), grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.policy)
      self.policy_optimizer.update(self.policy, grads)
    else:
      loss, (tm_metrics, final_states) = loss_fn(self.policy)

    bm_metrics = jax.tree.map(swap_axes, tm_metrics)
    return loss, bm_metrics, final_states

  def _awr_is_active(self) -> Array:
    """Whether the policy has had enough updates for the weights to apply."""
    return self.policy_optimizer.step[...] >= self.config.awr.start_step

  def _awr_step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[dict, RecurrentState]:
    """Single AWR training/eval step, without shard_map."""
    # The value head as it was before this step gives the advantages.
    value_head_params = jax.lax.stop_gradient(self.value_head.params())
    active = self._awr_is_active()

    def loss_fn(policy: Policy):
      if self.config.bf16:
        policy = jax_utils.cast_params_to_dtype(policy, jnp.bfloat16)
      loss, *aux = self._awr_loss_fn(
          policy, bm_frames, initial_states, value_head_params, active)
      return jnp.mean(loss), aux

    if train:
      (_, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(self.policy)
      self.policy_optimizer.update(self.policy, grads)
    else:
      _, aux = loss_fn(self.policy)

    metrics, final_states, outputs, returns = aux

    if train:
      _train_value_head(
          self.value_head, self.value_head_optimizer, outputs, returns)

    return metrics, final_states

  def _sharded_awr_step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[dict, RecurrentState]:
    """Like _awr_step, but with the policy run under shard_map."""
    step_fn = self.sharded_train_awr if train else self.sharded_run_awr

    # Read the step count before the policy update increments it.
    with jax.profiler.TraceAnnotation("sharded_awr_policy"):
      metrics, final_states, outputs, returns = step_fn(
          bm_frames, initial_states,
          self.value_head.params(), self._awr_is_active())

    if train:
      with jax.profiler.TraceAnnotation("train_value_head"):
        self.jit_train_value_head(outputs, returns)

    return metrics, final_states

  def step(
      self,
      frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    compile = self.compile if compile is None else compile

    if self.config.awr.enabled:
      if compile and self.config.use_shard_map:
        return self._sharded_awr_step(frames, initial_states, train=train)
      step_fn = self.jit_awr_step if compile else self._awr_step
      return step_fn(frames, initial_states, train=train)

    if compile and self.config.use_shard_map:
      if train:
        with jax.profiler.TraceAnnotation("sharded_train_policy"):
          metrics, final_states = self.sharded_train(frames, initial_states)
      else:
        with jax.profiler.TraceAnnotation("sharded_run_policy"):
          metrics, final_states = self.sharded_run(frames, initial_states)
    elif compile:
      _, metrics, final_states = self.jit_step(frames, initial_states, train=train)
    else:
      _, metrics, final_states = self._step(frames, initial_states, train=train)

    return {'policy': metrics}, final_states
