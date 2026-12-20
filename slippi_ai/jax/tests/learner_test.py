"""Tests for the policy learner and the combined policy/value learner."""

import dataclasses
import math
import typing as tp
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from slippi_ai import data as data_lib
from slippi_ai import paths, reward as reward_lib, utils
from slippi_ai.types import Frames, StateAction
from slippi_ai.jax import (
    jax_utils, networks, saving, train_lib,
    learner as learner_lib,
    policy_learner as policy_learner_lib,
)
from slippi_ai.jax.jax_utils import swap_axes

BATCH_SIZE = 2
UNROLL_LENGTH = 6  # in frames

# (delay, frame_skip), both in frames.
DELAYS_AND_FRAME_SKIPS = [(0, 1), (2, 1), (4, 2)]


class AWRWeightsTest(unittest.TestCase):

  def test_weights(self):
    beta = 2.0
    advantages = np.array([[0.5, -1.0, 2.0], [0.0, -3.0, 1.5]], np.float32)
    weights, metrics = learner_lib.awr_weights(
        advantages, beta=beta, max_weight=100)

    np.testing.assert_allclose(np.mean(weights), 1, rtol=1e-6)
    expected = np.exp(advantages / beta)
    np.testing.assert_allclose(weights, expected / expected.mean(), rtol=1e-5)

    for metric in metrics.values():
      self.assertEqual(metric.shape, advantages.shape)
    np.testing.assert_array_equal(metrics['advantage'], advantages)
    np.testing.assert_array_equal(metrics['capped'], 0)
    np.testing.assert_array_equal(metrics['active'], 1)
    np.testing.assert_allclose(metrics['max_weight'], np.max(weights))
    np.testing.assert_allclose(
        metrics['ess'], np.sum(weights) ** 2 / (6 * np.sum(weights ** 2)),
        rtol=1e-5)

  def test_weights_are_capped_before_normalizing(self):
    max_weight = 10.0
    advantages = np.array([0, 0, 0, 1000], np.float32)
    weights, metrics = learner_lib.awr_weights(
        advantages, beta=1.0, max_weight=max_weight)

    np.testing.assert_allclose(np.mean(weights), 1, rtol=1e-6)
    np.testing.assert_allclose(weights[3] / weights[0], max_weight, rtol=1e-5)
    np.testing.assert_array_equal(metrics['capped'], [0, 0, 0, 1])

  def test_inactive(self):
    advantages = np.array([0.5, -1.0, 2.0], np.float32)
    weights, metrics = learner_lib.awr_weights(
        advantages, beta=1.0, max_weight=10, active=False)

    np.testing.assert_array_equal(weights, 1)
    np.testing.assert_array_equal(metrics['active'], 0)
    # The metrics describe the weights that would have been used.
    self.assertGreater(metrics['max_weight'][0], 1)

  def test_huge_advantages_stay_finite(self):
    advantages = np.array([-1e6, -2e6, -1e6], np.float32)
    weights, _ = learner_lib.awr_weights(advantages, beta=1.0, max_weight=10)
    np.testing.assert_allclose(weights, [1.5, 0, 1.5])


class ValueHeadTest(unittest.TestCase):

  def test_fits_returns(self):
    rng = np.random.default_rng(0)
    outputs = rng.normal(size=(5, 3, 8)).astype(np.float32)
    returns = (outputs @ rng.normal(size=8) + 1).astype(np.float32)

    value_head = policy_learner_lib.ValueHead(8, 16, nnx.Rngs(0))
    optimizer = nnx.Optimizer(value_head, optax.adam(1e-2), wrt=nnx.Param)
    loss = lambda: np.mean(np.square(returns - value_head(outputs)))
    self.assertEqual(value_head(outputs).shape, returns.shape)

    train = nnx.jit(policy_learner_lib._train_value_head)
    initial_loss = loss()
    for _ in range(300):
      train(value_head, optimizer, outputs, returns)
    self.assertLess(loss(), 0.05 * initial_loss)

  def test_apply_matches_module(self):
    value_head = policy_learner_lib.ValueHead(8, 16, nnx.Rngs(0))
    outputs = np.random.default_rng(0).normal(size=(5, 3, 8))
    # Half precision outputs, as with bf16 compute, are widened.
    outputs = jnp.asarray(outputs, jnp.bfloat16)
    values = policy_learner_lib.value_head_apply(value_head.params(), outputs)
    self.assertEqual(values.dtype, jnp.float32)
    np.testing.assert_array_equal(values, value_head(outputs))


class _FakeValueFunction:
  """Predicts the state, and counts the steps it has been unrolled over."""

  def unroll(self, state_action, is_resetting, initial_state):
    values = state_action.state.astype(jnp.float32)
    return values, initial_state + values.shape[0]


class _FakePolicy:
  """Has the reward as its imitation loss."""

  def imitation_loss(self, frames, initial_state):
    return frames.reward, dict(loss=frames.reward), initial_state


def _fake_frames(num_states: int) -> Frames:
  """Batch-major frames whose states are their time indices."""
  time = np.arange(num_states, dtype=np.float32)
  time = np.broadcast_to(time, (BATCH_SIZE, num_states))
  offset = np.arange(BATCH_SIZE, dtype=np.float32)[:, np.newaxis]
  return Frames(
      state_action=StateAction(state=time, action=[time], name=time),
      is_resetting=np.zeros((BATCH_SIZE, num_states), dtype=bool),
      reward=time[:, :-1] + offset,
      returns=100 + 3 * time[:, :-1] + 10 * offset,
  )


class AWRLossTest(unittest.TestCase):

  def test_value_loss_alignment(self):
    for skip_delay in [0, 1, 3]:
      num_steps = UNROLL_LENGTH + skip_delay
      frames = _fake_frames(num_steps + 1)
      loss, metrics, final_state, advantages = learner_lib._awr_value_loss_fn(
          _FakeValueFunction(), frames, 0, skip_delay)

      # The value at each step is its time index.
      errors = frames.returns - np.arange(num_steps)

      # Trained on the unroll, without the overlap.
      self.assertEqual(final_state, UNROLL_LENGTH)
      self.assertEqual(metrics['loss'].shape, (BATCH_SIZE, UNROLL_LENGTH))
      np.testing.assert_allclose(
          metrics['loss'], np.square(errors[:, :UNROLL_LENGTH]))
      np.testing.assert_allclose(loss, np.mean(metrics['loss'], axis=1))

      # The policy's steps are credited with advantages skip_delay later.
      self.assertEqual(advantages.shape, (BATCH_SIZE, UNROLL_LENGTH))
      np.testing.assert_allclose(advantages, errors[:, skip_delay:])

  def test_value_loss_needs_returns(self):
    frames = _fake_frames(UNROLL_LENGTH + 1)._replace(returns=())
    with self.assertRaises(ValueError):
      learner_lib._awr_value_loss_fn(_FakeValueFunction(), frames, 0, 0)

  def test_policy_loss_is_weighted(self):
    frames = _fake_frames(UNROLL_LENGTH + 1)
    rng = np.random.default_rng(0)
    weights = rng.uniform(size=(BATCH_SIZE, UNROLL_LENGTH)).astype(np.float32)

    loss, metrics, _ = learner_lib._awr_policy_loss_fn(
        _FakePolicy(), (frames, weights), ())

    np.testing.assert_allclose(metrics['loss'], frames.reward)
    np.testing.assert_allclose(
        metrics['weighted_loss'], frames.reward * weights, rtol=1e-6)
    np.testing.assert_allclose(
        loss, np.mean(frames.reward * weights, axis=1), rtol=1e-6)


def _config(
    awr: learner_lib.AWRConfig,
    delay: int,
    frame_skip: int = 1,
    **learner_kwargs,
) -> train_lib.Config:
  network_config = networks.default_config()
  network_config['name'] = 'tx_like'
  network_config['tx_like'].update(
      hidden_size=8,
      num_layers=1,
      ffw_multiplier=2,
      recurrent_layer='lstm',
      activation='gelu',
  )

  config = train_lib.Config(
      dataset=data_lib.DatasetConfig(
          data_dir=str(paths.TOY_DATA_DIR),
          meta_path=str(paths.TOY_META_PATH),
          test_ratio=0.5,
      ),
      data=data_lib.DataConfig(
          batch_size=BATCH_SIZE,
          unroll_length=UNROLL_LENGTH,
          shared_memory=False,
      ),
      reward=reward_lib.RewardConfig.hal(),
      learner=learner_lib.LearnerConfig(awr=awr, **learner_kwargs),
      network=network_config,
      value_function=train_lib.ValueFunctionConfig(
          separate_network_config=False,
      ),
  )
  config.policy.delay = delay
  config.policy.frame_skip = frame_skip
  config.controller_head['name'] = 'autoregressive'
  component = config.controller_head['autoregressive']['component']
  component['lstm']['hidden_size'] = 4
  return config


def _to_numpy(struct):
  return jax.tree.map(lambda x: np.asarray(x, np.float32), struct)


class _LearnerTestCase(unittest.TestCase):
  """Runs the learner on toy data."""

  def _policy(self, config: train_lib.Config, rngs: nnx.Rngs):
    return saving.policy_from_configs(
        network_config=config.network,
        controller_head_config=config.controller_head,
        embed_config=config.embed,
        policy_config=config.policy,
        max_name=config.max_names,
        rngs=rngs,
    )

  def _learner(self, config: train_lib.Config) -> learner_lib.Learner:
    """Builds a combined policy/value learner.

    Equal configs give equal initial parameters, as they do for the policy
    learner; the two also start from the same policy.
    """
    rngs = nnx.Rngs(0)
    policy = self._policy(config, rngs)
    value_function = train_lib.value_function_from_config(config, rngs)
    mesh = jax_utils.get_mesh() if config.learner.use_shard_map else None
    return learner_lib.Learner(
        policy=policy,
        value_function=value_function,
        config=config.learner,
        mesh=mesh,
    )

  def _policy_learner(
      self, config: train_lib.Config,
  ) -> policy_learner_lib.PolicyLearner:
    """Builds a policy-only learner."""
    rngs = nnx.Rngs(0)
    policy = self._policy(config, rngs)
    mesh = jax_utils.get_mesh() if config.learner.use_shard_map else None
    return policy_learner_lib.PolicyLearner(
        policy=policy,
        config=config.learner,
        mesh=mesh,
        rngs=rngs,
    )

  def _frames(
      self,
      config: train_lib.Config,
      learner: learner_lib.Learner | policy_learner_lib.PolicyLearner,
      num_batches: int,
      with_returns: bool = True,
  ) -> list[Frames]:
    """Consecutive batches of encoded frames."""
    discount = dataclasses.replace(
        config.learner, awr=learner_lib.AWRConfig(enabled=True),
    ).return_discount()
    assert discount is not None

    source = data_lib.build_sources(
        dataset_config=config.dataset,
        train_data_config=config.data,
        max_names=config.max_names,
        extra_frames=config.policy.delay + config.policy.frame_skip,
        observation_config=config.observation,
        reward_kwargs=dataclasses.asdict(config.reward),
        return_discount=discount,
    ).train

    frames = []
    for _ in range(num_batches):
      batch = next(source)[0].batch
      batch_frames = batch.to_frames(
          config.policy.frame_skip, with_returns=with_returns)
      frames.append(batch_frames._replace(
          state_action=learner.policy.network.encode(
              batch_frames.state_action)))
    return frames

  def _run(
      self,
      learner: learner_lib.Learner | policy_learner_lib.PolicyLearner,
      frames: list[Frames],
      train: bool,
      compile: bool = True,
  ) -> list[dict]:
    """Steps the learner over the frames, returning each step's metrics."""
    state = learner.initial_state(BATCH_SIZE, nnx.Rngs(0))
    metrics = []
    for batch_frames in frames:
      step_metrics, state = learner.step(
          batch_frames, state, train=train, compile=compile)
      metrics.append(_to_numpy(step_metrics))
    return metrics

  def _assert_same(self, xs, ys, **kwargs):
    errors = utils.check_same_structure(xs, ys)
    self.assertFalse(errors)
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, **kwargs), xs, ys)

  def _unroll_value_function(
      self,
      learner: learner_lib.Learner,
      frames: Frames,
      num_steps: int,
  ):
    """Values [T, B] and final state for the first steps of some frames."""
    tm_frames: Frames = jax.tree.map(swap_axes, frames)
    return learner.value_function.unroll(
        utils.map_nt(lambda t: t[:num_steps], tm_frames.state_action),
        tm_frames.is_resetting[:num_steps],
        learner.initial_state(BATCH_SIZE, nnx.Rngs(0))[1])

  def _check_step_implementations_agree(
      self,
      awr: learner_lib.AWRConfig,
      delay: int,
      frame_skip: int,
      policy_only: bool = False,
  ) -> list[dict]:
    """Checks that the sharded, jitted, combined and uncompiled steps agree.

    Returns the metrics from training over three batches.
    """
    configs = dict(
        sharded=_config(awr, delay, frame_skip, use_shard_map=True),
        jitted=_config(awr, delay, frame_skip, use_shard_map=False),
    )
    if policy_only:
      make_learner = self._policy_learner
    else:
      make_learner = self._learner
      configs['combined'] = _config(
          awr, delay, frame_skip, use_shard_map=False, combined=True)

    learners = {k: make_learner(c) for k, c in configs.items()}
    others = [name for name in learners if name != 'jitted']
    frames = self._frames(
        configs['jitted'], learners['jitted'], 3, with_returns=awr.enabled)

    train_metrics = self._run(learners['jitted'], frames, train=True)
    for name in others:
      with self.subTest(learner=name, train=True):
        self._assert_same(
            self._run(learners[name], frames, train=True), train_metrics,
            rtol=1e-4, atol=1e-5)

    # The trained learners should also evaluate the same.
    eval_metrics = self._run(learners['jitted'], frames, train=False)
    for name in others:
      with self.subTest(learner=name, train=False):
        self._assert_same(
            self._run(learners[name], frames, train=False), eval_metrics,
            rtol=1e-4, atol=1e-5)

    with self.subTest(learner='uncompiled'):
      self._assert_same(
          self._run(learners['jitted'], frames[:1], train=False,
                    compile=False),
          eval_metrics[:1], rtol=1e-4, atol=1e-5)

    return train_metrics


class ImitationLearnerTest(_LearnerTestCase):
  """The learner without AWR: imitation alongside a value function."""

  AWR = learner_lib.AWRConfig(enabled=False)

  def test_step_implementations_agree(self):
    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      with self.subTest(delay=delay, frame_skip=frame_skip):
        metrics = self._check_step_implementations_agree(
            self.AWR, delay, frame_skip)
        self.assertEqual(set(metrics[0]), {'policy', 'value'})

  def test_value_function_unroll(self):
    """The value function is unrolled up to where the next unroll starts.

    With delay the data source overlaps consecutive unrolls, and the value
    function, which isn't delayed, must not run over the overlap.
    """
    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      for use_shard_map in [False, True]:
        with self.subTest(
            delay=delay, frame_skip=frame_skip, use_shard_map=use_shard_map):
          config = _config(
              self.AWR, delay, frame_skip, use_shard_map=use_shard_map)
          learner = self._learner(config)
          frames, = self._frames(config, learner, 1, with_returns=False)
          num_steps = UNROLL_LENGTH // frame_skip

          metrics, (_, value_state) = learner.step(
              frames, learner.initial_state(BATCH_SIZE, nnx.Rngs(0)),
              train=False)
          self.assertEqual(
              metrics['value']['loss'].shape, (BATCH_SIZE, num_steps))

          _, expected_state = self._unroll_value_function(
              learner, frames, num_steps)
          self._assert_same(
              _to_numpy(value_state), _to_numpy(expected_state),
              rtol=1e-4, atol=1e-5)

  def test_discount_is_per_step(self):
    halflife = 2  # seconds
    for frame_skip in [1, 2]:
      with self.subTest(frame_skip=frame_skip):
        learner = self._learner(_config(
            self.AWR, delay=0, frame_skip=frame_skip, use_shard_map=False,
            reward_halflife=halflife))
        steps_per_halflife = halflife * 60 / frame_skip
        np.testing.assert_allclose(
            learner.discount ** steps_per_halflife, 0.5, rtol=1e-6)


class AWRLearnerTest(_LearnerTestCase):

  def test_step_implementations_agree(self):
    awr = learner_lib.AWRConfig(enabled=True, start_step=1)

    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      with self.subTest(delay=delay, frame_skip=frame_skip):
        metrics = self._check_step_implementations_agree(
            awr, delay, frame_skip)

        # Training takes AWR from inactive to active after the first step.
        self.assertEqual(
            [m['awr']['active'].mean() for m in metrics], [0, 1, 1])
        self.assertEqual(set(metrics[0]), {'policy', 'value', 'awr'})

        shape = (BATCH_SIZE, UNROLL_LENGTH // frame_skip)
        self.assertEqual(metrics[0]['policy']['loss'].shape, shape)
        self.assertEqual(metrics[0]['awr']['advantage'].shape, shape)

  def test_weights_are_applied(self):
    awr = learner_lib.AWRConfig(enabled=True, start_step=0)
    config = _config(awr, delay=2, use_shard_map=False)
    learner = self._learner(config)
    frames = self._frames(config, learner, 2)

    for metrics in self._run(learner, frames, train=True):
      advantages = metrics['awr']['advantage']
      self.assertGreater(np.abs(advantages).max(), 0)
      weights, _ = learner_lib.awr_weights(
          advantages, awr.beta, awr.max_weight)
      self.assertGreater(np.max(weights) - np.min(weights), 1e-3)
      np.testing.assert_allclose(
          metrics['policy']['weighted_loss'],
          metrics['policy']['loss'] * weights, rtol=1e-5)

  def test_inactive_is_plain_imitation(self):
    """Before start_step the policy is trained exactly as without AWR."""
    delay = 2
    inactive = learner_lib.AWRConfig(enabled=True, start_step=10 ** 6)
    disabled = learner_lib.AWRConfig(enabled=False)

    awr_config = _config(inactive, delay, use_shard_map=False)
    awr_learner = self._learner(awr_config)
    plain_learner = self._learner(_config(disabled, delay, use_shard_map=False))
    frames = self._frames(awr_config, awr_learner, 2)

    awr_metrics = self._run(awr_learner, frames, train=True)
    plain_metrics = self._run(plain_learner, frames, train=True)

    for awr_step, plain_step in zip(awr_metrics, plain_metrics):
      np.testing.assert_array_equal(awr_step['awr']['active'], 0)
      np.testing.assert_allclose(
          awr_step['policy']['loss'], plain_step['policy']['loss'], rtol=1e-5)
      np.testing.assert_allclose(
          awr_step['policy']['weighted_loss'], awr_step['policy']['loss'])

    self._assert_same(
        _to_numpy(nnx.to_pure_dict(nnx.state(awr_learner.policy, nnx.Param))),
        _to_numpy(nnx.to_pure_dict(nnx.state(plain_learner.policy, nnx.Param))),
        rtol=1e-5, atol=1e-7)

  def test_advantages(self):
    """Advantages are the returns minus a continuous unroll's values."""
    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      with self.subTest(delay=delay, frame_skip=frame_skip):
        awr = learner_lib.AWRConfig(enabled=True, start_step=0)
        config = _config(awr, delay, frame_skip, use_shard_map=False)
        learner = self._learner(config)
        frames, = self._frames(config, learner, 1)

        initial_state = learner.initial_state(BATCH_SIZE, nnx.Rngs(0))
        metrics, (_, value_state) = learner.step(
            frames, initial_state, train=False)
        metrics = _to_numpy(metrics)

        # Unroll the value function over the unroll and the overlap at once.
        unroll_length = UNROLL_LENGTH // frame_skip  # U
        skip_delay = delay // frame_skip  # Ds
        values, _ = self._unroll_value_function(
            learner, frames, unroll_length + skip_delay)
        errors = np.asarray(frames.returns - swap_axes(values))  # [B, U + Ds]

        np.testing.assert_allclose(
            metrics['awr']['advantage'], errors[:, skip_delay:],
            rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            metrics['value']['loss'], np.square(errors[:, :unroll_length]),
            rtol=1e-4, atol=1e-6)

        # The final state is the one that the next unroll starts from.
        _, expected_state = self._unroll_value_function(
            learner, frames, unroll_length)
        self._assert_same(
            _to_numpy(value_state), _to_numpy(expected_state),
            rtol=1e-4, atol=1e-5)

  def test_validates_config(self):
    for awr in [
        learner_lib.AWRConfig(enabled=True, beta=0),
        learner_lib.AWRConfig(enabled=True, max_weight=1),
    ]:
      with self.assertRaises(ValueError):
        self._learner(_config(awr, delay=0, use_shard_map=False))

  def test_return_discount(self):
    config = learner_lib.LearnerConfig(reward_halflife=2)
    self.assertIsNone(config.return_discount())

    config.awr.enabled = True
    discount = config.return_discount()
    assert discount is not None
    np.testing.assert_allclose(discount ** (2 * 60), 0.5, rtol=1e-6)


class PolicyLearnerAWRTest(_LearnerTestCase):
  """AWR in the policy-only learner, relative to a value head."""

  def test_step_implementations_agree(self):
    awr = learner_lib.AWRConfig(enabled=True, start_step=1)

    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      with self.subTest(delay=delay, frame_skip=frame_skip):
        metrics = self._check_step_implementations_agree(
            awr, delay, frame_skip, policy_only=True)

        # Training takes AWR from inactive to active after the first step.
        self.assertEqual(
            [m['awr']['active'].mean() for m in metrics], [0, 1, 1])
        self.assertEqual(set(metrics[0]), {'policy', 'value', 'awr'})

        shape = (BATCH_SIZE, UNROLL_LENGTH // frame_skip)
        self.assertEqual(metrics[0]['policy']['loss'].shape, shape)
        self.assertEqual(metrics[0]['value']['loss'].shape, shape)
        self.assertEqual(metrics[0]['awr']['advantage'].shape, shape)

  def test_advantages(self):
    """Advantages are delayed returns minus the value head's predictions."""
    for delay, frame_skip in DELAYS_AND_FRAME_SKIPS:
      with self.subTest(delay=delay, frame_skip=frame_skip):
        awr = learner_lib.AWRConfig(enabled=True, start_step=0)
        config = _config(awr, delay, frame_skip, use_shard_map=False)
        learner = self._policy_learner(config)
        frames, = self._frames(config, learner, 1)

        metrics, _ = learner.step(
            frames, learner.initial_state(BATCH_SIZE, nnx.Rngs(0)),
            train=False)
        metrics = _to_numpy(metrics)

        # The policy at state t is credited with the return skip_delay later.
        unroll_length = UNROLL_LENGTH // frame_skip
        skip_delay = delay // frame_skip
        returns = frames.returns[:, skip_delay:]
        self.assertEqual(returns.shape, (BATCH_SIZE, unroll_length))
        self.assertGreater(np.abs(returns).max(), 0)

        # The value head sees the network outputs for states [0, U).
        tm_frames = data_lib.delayed_frames(
            jax.tree.map(swap_axes, frames), skip_delay)
        unroll = learner.policy.unroll_with_outputs(
            tm_frames, learner.initial_state(BATCH_SIZE, nnx.Rngs(0)))
        values = np.asarray(swap_axes(learner.value_head(unroll.outputs)))
        self.assertEqual(values.shape, (BATCH_SIZE, unroll_length))

        np.testing.assert_allclose(
            metrics['awr']['advantage'], returns - values,
            rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            metrics['value']['loss'], np.square(returns - values),
            rtol=1e-4, atol=1e-6)

        weights, _ = learner_lib.awr_weights(
            metrics['awr']['advantage'], awr.beta, awr.max_weight)
        self.assertGreater(np.max(weights) - np.min(weights), 1e-3)
        np.testing.assert_allclose(
            metrics['policy']['weighted_loss'],
            metrics['policy']['loss'] * weights, rtol=1e-5)

  def test_inactive_is_plain_imitation(self):
    """Before start_step the policy is trained exactly as without AWR.

    The value head is being trained on the policy network's outputs all the
    while, so this also checks that it passes no gradients to the policy.
    """
    delay = 2
    inactive = learner_lib.AWRConfig(enabled=True, start_step=10 ** 6)
    disabled = learner_lib.AWRConfig(enabled=False)

    for use_shard_map in [False, True]:
      with self.subTest(use_shard_map=use_shard_map):
        awr_config = _config(inactive, delay, use_shard_map=use_shard_map)
        awr_learner = self._policy_learner(awr_config)
        plain_learner = self._policy_learner(
            _config(disabled, delay, use_shard_map=use_shard_map))
        frames = self._frames(awr_config, awr_learner, 2)

        awr_metrics = self._run(awr_learner, frames, train=True)
        plain_metrics = self._run(plain_learner, frames, train=True)

        for awr_step, plain_step in zip(awr_metrics, plain_metrics):
          np.testing.assert_array_equal(awr_step['awr']['active'], 0)
          np.testing.assert_allclose(
              awr_step['policy']['loss'], plain_step['policy']['loss'],
              rtol=1e-5)

        self._assert_same(
            _to_numpy(nnx.to_pure_dict(
                nnx.state(awr_learner.policy, nnx.Param))),
            _to_numpy(nnx.to_pure_dict(
                nnx.state(plain_learner.policy, nnx.Param))),
            rtol=1e-5, atol=1e-7)

  def test_value_head_is_trained(self):
    """Training steps update the value head; evaluation steps don't."""
    awr = learner_lib.AWRConfig(enabled=True)

    for use_shard_map in [False, True]:
      with self.subTest(use_shard_map=use_shard_map):
        config = _config(awr, delay=2, use_shard_map=use_shard_map)
        learner = self._policy_learner(config)
        frames = self._frames(config, learner, 1)
        params = lambda: _to_numpy(learner.value_head.params())

        initial = params()
        self._run(learner, frames, train=False)
        self._assert_same(params(), initial)

        self._run(learner, frames, train=True)
        for new, old in zip(params(), initial):
          self.assertGreater(np.abs(new - old).max(), 0)

  def test_state(self):
    """The value head is saved alongside the policy, not inside it."""
    awr = learner_lib.AWRConfig(enabled=True)
    disabled = learner_lib.AWRConfig(enabled=False)

    awr_learner = self._policy_learner(
        _config(awr, delay=0, use_shard_map=False))
    plain_learner = self._policy_learner(
        _config(disabled, delay=0, use_shard_map=False))

    awr_state = jax_utils.get_module_state(awr_learner)
    plain_state = jax_utils.get_module_state(plain_learner)
    self.assertEqual(
        set(awr_state) - set(plain_state),
        {'value_head', 'value_head_optimizer'})
    self._assert_same(awr_state['policy'], plain_state['policy'])

    # A policy trained without AWR can be carried on with it.
    jax_utils.set_module_state(awr_learner, plain_state)


class AWRDefaultsTest(unittest.TestCase):

  def test_defaults_are_hal(self):
    """The defaults are HAL's, with beta on the scale of the HAL reward."""
    awr = learner_lib.AWRConfig()
    self.assertFalse(awr.enabled)
    np.testing.assert_allclose(awr.beta * reward_lib.HAL_REWARD_SCALE, 150)
    self.assertEqual(awr.max_weight, 10)
    self.assertEqual(awr.start_step, 4096)

    # HAL's discount of 0.99855 per frame is a half-life of about 8 seconds.
    discount = learner_lib.LearnerConfig(awr=awr).reward_halflife
    np.testing.assert_allclose(
        math.log(0.5) / math.log(0.99855) / 60, discount, rtol=0.01)


if __name__ == '__main__':
  unittest.main()
