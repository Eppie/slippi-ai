"""Compact PPO diagnostics must preserve the actual optimizer update."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from slippi_ai.jax.rl import learner as rl


class ToyPolicy(nnx.Module):
  def __init__(self):
    self.weight = nnx.Param(jnp.asarray([0.25, -0.5], dtype=jnp.float32))


class ToyLearner(rl.Learner):
  def __init__(self, full_metrics):
    self._config = rl.LearnerConfig(full_metrics=full_metrics, microbatch_size=2)
    self.policy = ToyPolicy()
    self.policy_optimizer = nnx.Optimizer(self.policy, optax.adam(0.01), wrt=nnx.Param)

  def ppo_loss(self, policy, advantages, teacher_logits, trajectory):
    del teacher_logits
    prediction = jnp.sum(trajectory.states * policy.weight[...], axis=-1)
    loss = jnp.square(prediction - advantages)
    return loss, dict(total_loss=loss, actor_kl=loss * 0.01, teacher_kl=loss * 0.02)


def inputs():
  T, B = 3, 4
  trajectory = rl.FrameSkipTrajectory(
      states=jnp.arange(T * B * 2, dtype=jnp.float32).reshape(T, B, 2) / 10,
      name=jnp.zeros((T, B), jnp.int32), rating=jnp.zeros((T, B)), actions=[],
      rewards=jnp.zeros((T, B)), is_resetting=jnp.zeros((T, B), jnp.bool_),
      initial_state=jnp.zeros((B, 1)))
  return ([jnp.ones((T, B))], [jnp.zeros((T, 1, B, 1))], [trajectory])


def test_compact_and_full_ppo_make_identical_updates():
  full, compact = ToyLearner(True), ToyLearner(False)
  step = nnx.jit(rl.Learner.ppo_epoch, static_argnames='train')
  for _ in range(3):
    full_metrics = step(full, *inputs(), train=True)
    compact_metrics = step(compact, *inputs(), train=True)
    assert 'grads' in full_metrics
    assert compact_metrics == {}
    for expected, actual in zip(jax.tree.leaves(nnx.state(full.policy_optimizer)),
                                jax.tree.leaves(nnx.state(compact.policy_optimizer))):
      np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    np.testing.assert_array_equal(compact.policy.weight[...], full.policy.weight[...])

  full_eval = step(full, *inputs(), train=False)
  compact_eval = step(compact, *inputs(), train=False)
  assert set(compact_eval) == {'actor_kl', 'teacher_kl'}
  np.testing.assert_allclose(compact_eval['actor_kl']['mean'], full_eval['actor_kl']['mean'])
  np.testing.assert_allclose(compact_eval['actor_kl']['max'], full_eval['actor_kl']['max'])
  np.testing.assert_allclose(compact_eval['teacher_kl'], jnp.mean(full_eval['teacher_kl']),
                             rtol=1e-6, atol=1e-8)


def test_diagnostic_subset_strides_consistently_across_all_batch_axes():
  advantages, teacher_logits, trajectories = inputs()
  selected = rl._slice_trajectories(0, 2, advantages, teacher_logits, trajectories, stride=2)
  np.testing.assert_array_equal(selected[0][0], advantages[0][:, ::2])
  np.testing.assert_array_equal(selected[1][0], teacher_logits[0][:, :, ::2])
  np.testing.assert_array_equal(selected[2][0].states, trajectories[0].states[:, ::2])
  np.testing.assert_array_equal(selected[2][0].initial_state, trajectories[0].initial_state[::2])


def test_gradient_limit_bounds_accumulated_adam_moments():
  clipped, control = ToyLearner(False), ToyLearner(False)
  clipped._config.max_grad_norm = .1
  step = nnx.jit(rl.Learner.ppo_epoch, static_argnames='train')
  step(clipped, *inputs(), train=True)
  step(control, *inputs(), train=True)
  # Adam stores mu = (1 - beta1) * gradient on its first update. Inspect it
  # rather than parameter deltas, since Adam's first delta is scale invariant.
  clipped_mu = clipped.policy_optimizer.opt_state[0].mu
  control_mu = control.policy_optimizer.opt_state[0].mu
  assert float(optax.global_norm(clipped_mu)) <= .010001
  assert float(optax.global_norm(control_mu)) > .01
def test_delayed_credit_stays_in_the_game_that_generated_the_decision():
  # Two lanes reset on different states. The last reward before a reset can
  # still be assigned to an earlier action from the same game.
  advantages = jnp.array([[1, -1], [2, -2], [9, -3], [100, -4], [101, -19], [102, -200]])
  resets = jnp.zeros((7, 2), dtype=bool).at[0].set(True).at[3, 0].set(True).at[5, 1].set(True)
  aligned = rl._align_policy_advantages(advantages, resets, 2, True)
  np.testing.assert_array_equal(aligned, [[9, -3], [0, -4], [0, -19], [102, 0]])
  np.testing.assert_array_equal(rl._align_policy_advantages(advantages, resets, 0, True), advantages)
  np.testing.assert_array_equal(rl._align_policy_advantages(advantages, resets, 2, False), advantages[2:])
