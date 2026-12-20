
import dataclasses
import logging
from typing import Optional
import typing as tp

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from slippi_ai import utils
from slippi_ai.data import Frames
from slippi_ai.jax.policies import Policy
from slippi_ai.jax.networks import RecurrentState
from slippi_ai.jax import rl_lib, value_function as vf_lib
from slippi_ai.jax import jax_utils
from slippi_ai.jax.jax_utils import swap_axes
from slippi_ai.jax.policy_learner import (
    AWRConfig, LRDecayConfig, LearnerConfig as PolicyLearnerConfig,
    jit_method, Metrics, _policy_loss_fn, awr_weights,
)
from slippi_ai.jax.vf_learner import value_loss_fn


PS = jax.sharding.PartitionSpec
Array = jax.Array

# The policy learner's config has everything that the combined learner needs.
LearnerConfig = PolicyLearnerConfig

def _value_loss_fn(
    value_function: vf_lib.ValueFunction,
    frames: Frames,
    initial_states: RecurrentState,
    discount: float,
    skip_delay: int,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState]:
  """Value loss on batch-major frames, bootstrapped at the end of the unroll.

  With skip-delay Ds the data source overlaps consecutive unrolls by Ds + 1
  steps, for the policy's delayed actions. The value function isn't delayed,
  so it leaves out the last Ds steps, which the next unroll starts with.
  """
  if skip_delay > 0:
    frames = jax.tree.map(lambda t: t[:, :t.shape[1] - skip_delay], frames)
  return value_loss_fn(value_function, frames, initial_states, discount)

def _awr_value_loss_fn(
    value_function: vf_lib.ValueFunction,
    frames: Frames,
    initial_state: RecurrentState,
    skip_delay: int,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState, Array]:
  """Regresses the value function on the returns and computes advantages.

  With skip-delay Ds the data source overlaps consecutive unrolls by Ds + 1
  steps, so the batch-major frames hold states [0, U + Ds] and the returns
  that follow states [0, U + Ds). The policy at state t predicts action
  t + Ds + 1, which is credited with the advantage of step t + Ds (see
  rl.learner.Learner.ppo_loss), so the policy's U steps need the advantages of
  steps [Ds, U + Ds).

  The value function is trained on steps [0, U) and its final state is the
  one preceding step U, where the next unroll starts. It is then run over the
  overlap [U, U + Ds), which the next unroll will train on, only to get the
  baselines for the remaining advantages.

  Returns:
    The loss [B], metrics [B, U], final state, and advantages [B, U].
  """
  if isinstance(frames.returns, tuple):
    raise ValueError(
        'AWR needs frames with returns; see Batch.to_frames(with_returns=True).')

  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  state_action = tm_frames.state_action
  is_resetting = tm_frames.is_resetting
  # The returns are kept in float32 as they don't work well in bf16.
  returns = tm_frames.returns.astype(jnp.float32)

  num_steps = returns.shape[0]  # U + Ds
  unroll_length = num_steps - skip_delay  # U

  values, final_state = value_function.unroll(
      utils.map_nt(lambda t: t[:unroll_length], state_action),
      is_resetting[:unroll_length], initial_state)
  values = values.astype(jnp.float32)

  value_targets = returns[:unroll_length]
  value_loss = jnp.square(value_targets - values)

  if skip_delay > 0:
    overlap_values, _ = value_function.unroll(
        utils.map_nt(lambda t: t[unroll_length:num_steps], state_action),
        is_resetting[unroll_length:num_steps], final_state)
    values = jnp.concatenate(
        [values, overlap_values.astype(jnp.float32)], axis=0)

  advantages = jax.lax.stop_gradient(returns - values)[skip_delay:]

  _, variance = jax_utils.mean_and_variance(value_targets)
  tm_metrics = {
      'loss': value_loss,
      # Note: full_like raises an error due to pvary.
      'variance': jnp.full(value_loss.shape, variance),
      'uev': value_loss / (variance + 1e-8),  # unexplained variance
  }

  bm_loss = jnp.mean(value_loss, axis=0)
  bm_metrics = jax.tree.map(swap_axes, tm_metrics)
  return bm_loss, bm_metrics, final_state, swap_axes(advantages)

def _awr_policy_loss_fn(
    policy: Policy,
    frames_and_weights: tuple[Frames, Array],
    initial_states: RecurrentState,
) -> tuple[jax_utils.Loss, Metrics, RecurrentState]:
  """Imitation loss with each step weighted; everything is batch-major.

  The reported loss stays unweighted so that it is comparable to plain
  imitation; the loss that is actually minimized is the weighted_loss.
  """
  frames, weights = frames_and_weights
  tm_frames: Frames = jax.tree.map(swap_axes, frames)
  tm_loss, tm_metrics, final_states = policy.imitation_loss(
      tm_frames, initial_states)
  bm_weighted_loss = swap_axes(tm_loss).astype(jnp.float32) * weights
  bm_loss = jnp.mean(bm_weighted_loss, axis=1)
  bm_metrics = jax.tree.map(swap_axes, tm_metrics)
  bm_metrics['weighted_loss'] = bm_weighted_loss
  return bm_loss, bm_metrics, final_states

class Learner(nnx.Module):

  def __init__(
      self,
      policy: Policy,
      value_function: vf_lib.ValueFunction,
      config: LearnerConfig,
      mesh: tp.Optional[jax.sharding.Mesh] = None,
      compile: bool = True,
  ):
    self.policy = policy
    self.value_function = value_function
    # Per step, which with frame skip is several frames.
    self.discount = rl_lib.discount_from_halflife(
        config.reward_halflife, frame_skip=policy.frame_skip)
    self.compile = compile
    self.config = config

    if config.lr_decay.steps is None:
      schedule = config.learning_rate
    else:
      schedule = optax.cosine_decay_schedule(
          init_value=config.learning_rate,
          decay_steps=int(config.lr_decay.steps),
          alpha=config.lr_decay.alpha,
      )

    self.policy_optimizer = nnx.Optimizer(
        policy,
        optax.adamw(
            schedule,
            weight_decay=config.weight_decay,
            nesterov=config.nesterov_momentum),
        wrt=nnx.Param)

    self.value_optimizer = nnx.Optimizer(
        self.value_function, optax.adamw(config.learning_rate), wrt=nnx.Param)

    discount = self.discount
    skip_delay = policy.skip_delay

    # The loss functions are closures rather than functools.partials, as
    # nnx.grad can't resolve the signature of a partial. They, like everything
    # else that the jitted steps use, have to be set before those steps are
    # built, as nnx.cached_partial doesn't see attributes added afterwards.
    def vf_loss_fn(
        value_function: vf_lib.ValueFunction,
        frames: Frames,
        initial_states: RecurrentState,
    ):
      return _value_loss_fn(
          value_function, frames, initial_states, discount, skip_delay)

    if config.bf16:
      vf_loss_fn = jax_utils.with_bf16_compute(vf_loss_fn)
    self._value_loss_fn = vf_loss_fn

    awr = config.awr
    if awr.enabled:
      awr.validate()
      if config.pack_data:
        raise NotImplementedError('AWR is not implemented with pack_data.')

      def awr_value_loss_fn(
          value_function: vf_lib.ValueFunction,
          frames: Frames,
          initial_state: RecurrentState,
      ):
        return _awr_value_loss_fn(
            value_function, frames, initial_state, skip_delay)

      awr_policy_loss_fn = _awr_policy_loss_fn
      if config.bf16:
        awr_value_loss_fn = jax_utils.with_bf16_compute(awr_value_loss_fn)
        awr_policy_loss_fn = jax_utils.with_bf16_compute(awr_policy_loss_fn)

      self._awr_value_loss_fn = awr_value_loss_fn
      self._awr_policy_loss_fn = awr_policy_loss_fn
      self.jit_awr_step = jit_method(self._awr_step, static_argnames=('train',))

    self.jit_step = jit_method(self._step, static_argnames=('train', 'compile'))
    self.jit_step_policy = jit_method(
        self._step_policy, static_argnames=('train',))
    self.jit_step_value_function = jit_method(
        self._step_value_function, static_argnames=('train',))

    if mesh is not None:
      jax_utils.replicate_module(self, mesh)

    if config.use_shard_map:
      if mesh is None:
        raise ValueError('mesh must be provided when use_shard_map is True.')

      if config.combined:
        raise NotImplementedError('Combined shard_map not implemented yet.')

      # Train and run functions using shard_map. Empirically these have better
      # performance for the frame_tx network than the above "jit_step" methods,
      # which let XLA handle sharding automatically.
      policy_loss_fn = (jax_utils.with_bf16_compute(_policy_loss_fn)
                        if config.bf16 else _policy_loss_fn)

      self.sharded_train_policy = jax_utils.data_parallel_train(
          module=self.policy,
          optimizer=self.policy_optimizer,
          loss_fn=policy_loss_fn,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run_policy = jax_utils.shard_map_loss_fn(
          module=self.policy,
          loss_fn=policy_loss_fn,
          mesh=mesh,
      )

      self.sharded_train_value_function = jax_utils.data_parallel_train(
          module=self.value_function,
          optimizer=self.value_optimizer,
          loss_fn=self._value_loss_fn,
          mesh=mesh,
          explicit_pmean=config.explicit_pmean,
          smap_optimizer=config.smap_optimizer,
          pack_data=config.pack_data,
      )

      self.sharded_run_value_function = jax_utils.shard_map_loss_fn(
          module=self.value_function,
          loss_fn=self._value_loss_fn,
          mesh=mesh,
      )

      if awr.enabled:
        train_kwargs = dict(
            mesh=mesh,
            explicit_pmean=config.explicit_pmean,
            smap_optimizer=config.smap_optimizer,
        )
        # The value function also outputs the advantages, split by batch.
        advantage_specs = (jax_utils.data_spec(0),)

        self.sharded_train_awr_value_function = jax_utils.data_parallel_train(
            module=self.value_function,
            optimizer=self.value_optimizer,
            loss_fn=self._awr_value_loss_fn,
            extra_out_specs=advantage_specs,
            **train_kwargs,
        )

        self.sharded_run_awr_value_function = jax_utils.shard_map_loss_fn(
            module=self.value_function,
            loss_fn=self._awr_value_loss_fn,
            mesh=mesh,
            extra_out_specs=advantage_specs,
        )

        self.sharded_train_awr_policy = jax_utils.data_parallel_train(
            module=self.policy,
            optimizer=self.policy_optimizer,
            loss_fn=self._awr_policy_loss_fn,
            **train_kwargs,
        )

        self.sharded_run_awr_policy = jax_utils.shard_map_loss_fn(
            module=self.policy,
            loss_fn=self._awr_policy_loss_fn,
            mesh=mesh,
        )

        # The weights are normalized over the whole batch, not per device.
        self.jit_awr_weights = jax.jit(
            lambda advantages, active: awr_weights(
                advantages, awr.beta, awr.max_weight, active))

  def initial_state(self, batch_size: int, rngs: nnx.Rngs) -> RecurrentState:
    state = (
        self.policy.initial_state(batch_size, rngs),
        self.value_function.initial_state(batch_size, rngs),
    )
    if self.config.bf16:
      state = jax_utils.cast_floats_to_dtype(state, jnp.bfloat16)
    return state

  def _step_policy(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for policy only."""
    # Switch axes to time-major
    tm_frames: Frames = jax.tree.map(swap_axes, bm_frames)

    # Define loss function that takes policy as argument for gradient computation
    def loss_fn(policy: Policy):
      if self.config.bf16:
        policy = jax_utils.cast_params_to_dtype(policy, jnp.bfloat16)
      loss, metrics, final_states = policy.imitation_loss(
          tm_frames, initial_states)
      loss = jnp.mean(loss)  # Mean over time and batch
      return loss, (metrics, final_states)

    if train:
      # Compute gradients for policy using value_and_grad to also get loss
      (loss, (tm_metrics, final_states)), grads = nnx.value_and_grad(
          loss_fn, has_aux=True)(self.policy)

      # jax.debug.inspect_array_sharding(final_states, callback=_sharding_callback)
      # jax.debug.inspect_array_sharding(grads, callback=_sharding_callback)

      # Apply gradients
      self.policy_optimizer.update(self.policy, grads)
    else:
      # Just compute forward pass without gradients
      loss, (tm_metrics, final_states) = loss_fn(self.policy)

    bm_metrics = jax.tree.map(swap_axes, tm_metrics)

    return loss, bm_metrics, final_states

  def _step_value_function(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[Array, Metrics, RecurrentState]:
    """Single training/eval step for value function only."""

    # Define loss function for value function
    def value_loss_fn(value_function: vf_lib.ValueFunction):
      loss, metrics, final_states = self._value_loss_fn(
          value_function, bm_frames, initial_states)
      return jnp.mean(loss), (metrics, final_states)

    if train:
      # Compute gradients for value function
      (loss, (bm_metrics, final_states)), value_grads = nnx.value_and_grad(
          value_loss_fn, has_aux=True)(self.value_function)

      # Apply gradients
      self.value_optimizer.update(self.value_function, value_grads)
    else:
      # Just compute forward pass without gradients
      loss, (bm_metrics, final_states) = value_loss_fn(self.value_function)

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
    """Single AWR training/eval step, without shard_map.

    The value function goes first: its advantages, taken before its update,
    give the weights for the policy's imitation loss.
    """
    policy_initial_states, value_initial_states = initial_states

    def value_loss_fn(value_function: vf_lib.ValueFunction):
      loss, *aux = self._awr_value_loss_fn(
          value_function, bm_frames, value_initial_states)
      return jnp.mean(loss), aux

    if train:
      (_, value_aux), value_grads = nnx.value_and_grad(
          value_loss_fn, has_aux=True)(self.value_function)
      self.value_optimizer.update(self.value_function, value_grads)
    else:
      _, value_aux = value_loss_fn(self.value_function)

    value_metrics, value_final_states, advantages = value_aux

    awr = self.config.awr
    weights, awr_metrics = awr_weights(
        advantages, awr.beta, awr.max_weight, self._awr_is_active())

    def policy_loss_fn(policy: Policy):
      loss, *aux = self._awr_policy_loss_fn(
          policy, (bm_frames, weights), policy_initial_states)
      return jnp.mean(loss), aux

    if train:
      (_, policy_aux), policy_grads = nnx.value_and_grad(
          policy_loss_fn, has_aux=True)(self.policy)
      self.policy_optimizer.update(self.policy, policy_grads)
    else:
      _, policy_aux = policy_loss_fn(self.policy)

    policy_metrics, policy_final_states = policy_aux

    metrics = dict(
        policy=policy_metrics,
        value=value_metrics,
        awr=awr_metrics,
    )
    return metrics, (policy_final_states, value_final_states)

  def _sharded_awr_step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
  ) -> tuple[dict, RecurrentState]:
    """Like _awr_step, but with the networks run under shard_map."""
    policy_initial_states, value_initial_states = initial_states

    if train:
      step_value_fn = self.sharded_train_awr_value_function
      step_policy_fn = self.sharded_train_awr_policy
    else:
      step_value_fn = self.sharded_run_awr_value_function
      step_policy_fn = self.sharded_run_awr_policy

    with jax.profiler.TraceAnnotation("sharded_awr_value_function"):
      value_metrics, value_final_states, advantages = step_value_fn(
          bm_frames, value_initial_states)

    # Read the step count before the policy update below increments it.
    weights, awr_metrics = self.jit_awr_weights(
        advantages, self._awr_is_active())

    with jax.profiler.TraceAnnotation("sharded_awr_policy"):
      policy_metrics, policy_final_states = step_policy_fn(
          (bm_frames, weights), policy_initial_states)

    metrics = dict(
        policy=policy_metrics,
        value=value_metrics,
        awr=awr_metrics,
    )
    return metrics, (policy_final_states, value_final_states)

  def _step(
      self,
      bm_frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    """Single training/eval step."""
    compile = self.compile if compile is None else compile

    if self.config.awr.enabled:
      if compile and self.config.use_shard_map:
        return self._sharded_awr_step(bm_frames, initial_states, train=train)
      step_fn = self.jit_awr_step if compile else self._awr_step
      return step_fn(bm_frames, initial_states, train=train)

    policy_initial_states, value_initial_states = initial_states

    if compile and self.config.use_shard_map:
      if train:
        with jax.profiler.TraceAnnotation("sharded_train_policy"):
          policy_metrics, policy_final_states = self.sharded_train_policy(
              bm_frames, policy_initial_states)
        with jax.profiler.TraceAnnotation("sharded_train_value_function"):
          value_metrics, value_final_states = self.sharded_train_value_function(
              bm_frames, value_initial_states)
      else:
        with jax.profiler.TraceAnnotation("sharded_run_policy"):
          policy_metrics, policy_final_states = self.sharded_run_policy(
              bm_frames, policy_initial_states)
        with jax.profiler.TraceAnnotation("sharded_run_value_function"):
          value_metrics, value_final_states = self.sharded_run_value_function(
              bm_frames, value_initial_states)
    else:
      if compile:
        step_policy_fn = self.jit_step_policy
        step_value_fn = self.jit_step_value_function
      else:
        step_policy_fn = self._step_policy
        step_value_fn = self._step_value_function

      _, policy_metrics, policy_final_states = step_policy_fn(
          bm_frames, policy_initial_states, train=train)
      _, value_metrics, value_final_states = step_value_fn(
          bm_frames, value_initial_states, train=train)

    metrics = dict(
        policy=policy_metrics,
        value=value_metrics,
    )

    final_states = (policy_final_states, value_final_states)
    return metrics, final_states

  def step(
      self,
      frames: Frames,
      initial_states: RecurrentState,
      train: bool = True,
      compile: Optional[bool] = None,
      combined: Optional[bool] = None,
  ) -> tuple[dict, RecurrentState]:
    """Training/eval step.

    Args:
      frames: Batch of frames to train on.
      initial_states: Initial recurrent states.
      train: Whether to compute gradients and update parameters.
      compile: Whether to use JIT compilation.

    Returns:
      Tuple of (metrics dict, final recurrent states).
    """
    compile = self.compile if compile is None else compile
    combined = self.config.combined if combined is None else combined

    if combined:
      if not compile:
        logging.warning('Learner.combine only matters when compiling.')

      step_fn = self.jit_step if compile else self._step
      # If using jit_step, we don't need to compile the inner
      # step_{policy,value_function}
      return step_fn(frames, initial_states, train=train, compile=False)

    return self._step(
        frames,
        initial_states,
        train=train,
        compile=compile,
    )
