"""KL rejection must restore the model, Adam moments and optimizer counters."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from slippi_ai.jax import jax_utils
from slippi_ai.jax.rl import learner as rl


class Policy(nnx.Module):
  def __init__(self):
    self.weight = nnx.Param(jnp.zeros((1,)))


class Learner(rl.Learner):
  def __init__(self, rate):
    self._config = rl.LearnerConfig(full_metrics=False, microbatch_size=2)
    self._config.ppo.rollback_on_kl = True
    self._config.ppo.max_mean_actor_kl = .001
    self.policy = Policy()
    self.policy_optimizer = nnx.Optimizer(self.policy, optax.adam(rate), wrt=nnx.Param)

  def ppo_loss(self, policy, advantages, teacher_logits, trajectory):
    del teacher_logits
    logits = trajectory.states[..., 0] * policy.weight[0]
    loss = jnp.square(logits - advantages)
    # KL(Bernoulli(0.5) || Bernoulli(sigmoid(logits))).
    kl = jax.nn.softplus(logits) - .5 * logits - jnp.log(2.)
    return loss, dict(actor_kl=kl, teacher_kl=jnp.zeros_like(kl))


def inputs(mask=(1, 1, 1, 1), target=1.):
  t, b = 3, len(mask)
  trajectory = rl.FrameSkipTrajectory(
      states=jnp.broadcast_to(jnp.array(mask)[None, :, None], (t, b, 1)),
      name=jnp.zeros((t, b), jnp.int32), rating=jnp.zeros((t, b)),
      actions=[], rewards=jnp.zeros((t, b)), is_resetting=jnp.zeros((t, b), bool),
      initial_state=jnp.zeros((b, 1)))
  return ([jnp.full((t, b), target)], [jnp.zeros((t, 1, b, 1))], [trajectory])


epoch = nnx.jit(rl.Learner.ppo_epoch, static_argnames='train', donate_argnums=0)


def runner(learner):
  return lambda *args, **kwargs: epoch(learner, *args, **kwargs)


def assert_same(a, b):
  for left, right in zip(jax.tree.leaves(nnx.state(a)), jax.tree.leaves(nnx.state(b))):
    np.testing.assert_array_equal(left, right)


def test_accepted_update_is_identical_to_unprotected_adam():
  guarded, control = Learner(.01), Learner(.01)
  data = inputs()
  for _ in range(3):
    saved = guarded._checkpoint_policy_update()
    run = runner(guarded)
    run(*data, train=True)
    final, guard = guarded._guard_policy_update(run, data, data, run(*data, train=False), saved)
    assert not guard['reverted']
    guarded.check_actor_kl({'post_update': final})
    runner(control)(*data, train=True)
    assert_same(guarded, control)


def test_rejection_restores_policy_and_every_adam_state_then_next_update_matches():
  guarded, fresh = Learner(1.), Learner(1.)
  data = inputs()
  saved = guarded._checkpoint_policy_update()
  run = runner(guarded)
  run(*data, train=True)
  final, guard = guarded._guard_policy_update(run, data, data, run(*data, train=False), saved)
  assert guard['reverted']
  assert float(guard['attempted_actor_kl']) > .001
  guarded.check_actor_kl({'post_update': final})
  assert_same(guarded, fresh)
  # A different next gradient exposes stale moments/counters if only weights
  # were restored. Both policies must behave as if the rejected step never ran.
  next_data = inputs(target=-3.)
  run(*next_data, train=True)
  runner(fresh)(*next_data, train=True)
  assert_same(guarded, fresh)


def test_false_positive_subset_is_confirmed_on_full_batch_before_rollback():
  learner = Learner(.1)
  full = inputs(mask=(1, 0, 0, 0))
  subset = rl._slice_trajectories(0, 1, *full)
  saved = learner._checkpoint_policy_update()
  run = runner(learner)
  run(*full, train=True)
  measured = run(*subset, train=False)
  assert float(measured['actor_kl']['mean']) > .001
  final, guard = learner._guard_policy_update(run, full, subset, measured, saved)
  assert guard['kl_full_batch_check'] and not guard['reverted']
  assert float(learner.policy.weight[0]) > 0
  learner.check_actor_kl({'post_update': final})


def test_nonfinite_candidate_is_reverted_and_nonfinite_unprotected_state_fails():
  learner, fresh = Learner(.1), Learner(.1)
  data = inputs()
  saved = learner._checkpoint_policy_update()
  learner.policy.weight[...] = jnp.full((1,), jnp.nan)
  run = runner(learner)
  final, guard = learner._guard_policy_update(run, data, data, run(*data, train=False), saved)
  assert guard['reverted']
  assert_same(learner, fresh)
  learner.check_actor_kl({'post_update': final})
  for bad in (jnp.nan, jnp.inf):
    with pytest.raises(ValueError):
      learner.check_actor_kl({'post_update': {'actor_kl': {'mean': bad}}})


def test_existing_actor_mismatch_is_not_hidden_by_rollback():
  learner = Learner(.1)
  learner.policy.weight[...] = jnp.ones((1,))
  data = inputs()
  saved = learner._checkpoint_policy_update()
  run = runner(learner)
  final, guard = learner._guard_policy_update(run, data, data, run(*data, train=False), saved)
  assert guard['reverted']
  with pytest.raises(ValueError):
    learner.check_actor_kl({'post_update': final})
