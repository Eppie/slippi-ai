import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import controller_heads, embed


def test_relative_odds_change_only_between_alternatives():
  categorical = embed.OneHotEmbedding('control', 5)
  def component(calibrate):
    return controller_heads.ResidualAutoRegressiveComponent(
        nnx.Rngs(6), categorical, residual_size=4, calibrate_changes=calibrate)

  old, new = component(False), component(True)
  residual = jnp.reshape(jnp.arange(24, dtype=jnp.float32) / 3, (6, 4))
  previous = jnp.array([0, 1, 2, 3, 4, 1])
  key = jax.random.key(9)
  _, base = old.sample(key, residual, previous)
  _, unchanged = new.sample(key, residual, previous)
  np.testing.assert_array_equal(unchanged.logits, base.logits)
  np.testing.assert_array_equal(unchanged.controller_state, base.controller_state)

  new.change_log_scale[...] = jnp.log(.7)
  _, sampled = new.sample(key, residual, previous)
  _, forced = new.distance(residual, previous, sampled.controller_state)
  np.testing.assert_array_equal(forced.logits, sampled.logits)
  base_probs, new_probs = (np.asarray(jax.nn.softmax(z, axis=-1))
                           for z in (base.logits, sampled.logits))
  for i, index in enumerate(previous):
    others = np.arange(5) != index
    np.testing.assert_allclose(new_probs[i, index], base_probs[i, index], rtol=1e-5)
    conditional = base_probs[i, others] ** .7
    np.testing.assert_allclose(new_probs[i, others] / new_probs[i, others].sum(),
                               conditional / conditional.sum(), rtol=1e-5)
  target = jnp.asarray((previous + 1) % 5)
  grad = nnx.grad(lambda model: model.distance(residual, previous, target)[1].distance.mean())(new)
  assert np.isfinite(grad.change_log_scale[...]) and abs(float(grad.change_log_scale[...])) > 0
