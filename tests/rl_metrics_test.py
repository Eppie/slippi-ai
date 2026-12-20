"""Device logging reductions preserve metric values without bulk transfers."""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax.rl import metrics


def test_mixed_metrics_match_host_reduction():
  tree = dict(loss=jnp.arange(120, dtype=jnp.float32).reshape(12, 10) / 7,
              half=jnp.asarray([1, 2, 3], dtype=jnp.float16),
              nested=[dict(scalar=jnp.asarray(4.25),
                           count=jnp.asarray([16777217, 16777219], dtype=jnp.int32))],
              resetting=jnp.asarray([True, False, True]),
              host=np.asarray([2., 4., 9.]), enabled=True, name='test', missing=None)
  expected = jax.tree.map(
      lambda x: x.mean().item() if isinstance(x, np.ndarray) else x,
      jax.device_get(tree))
  result = metrics.to_host_means(tree)
  assert jax.tree.structure(result) == jax.tree.structure(expected)
  for actual, want in zip(jax.tree.leaves(result), jax.tree.leaves(expected)):
    if isinstance(want, (float, int)):
      np.testing.assert_allclose(actual, want, rtol=1e-6, atol=1e-6)
    else:
      assert actual == want
  assert result['nested'][0]['count'] == 16777218.0


def test_float_metrics_transfer_only_one_mean_per_leaf():
  tree = dict(a=jnp.ones((128, 256)), b=jnp.zeros((64, 128)), c=jnp.asarray(3.))
  metrics.to_host_means(tree)  # Compile outside the transfer inspection.
  original = jax.device_get
  copied = []

  def inspect(value):
    copied.extend(x for x in jax.tree.leaves(value) if isinstance(x, jax.Array))
    return original(value)

  with mock.patch.object(metrics.jax, 'device_get', side_effect=inspect):
    result = metrics.to_host_means(tree)
  assert result == dict(a=1., b=0., c=3.)
  assert sum(x.size for x in copied) == 3


def test_host_only_metrics_and_nonfinite_values():
  assert metrics.to_host_means(dict(x=np.asarray([2., 4.]), flag=False)) == dict(x=3., flag=False)
  result = metrics.to_host_means(dict(nan=jnp.asarray([1., jnp.nan]), inf=jnp.asarray(jnp.inf)))
  assert np.isnan(result['nan'])
  assert np.isinf(result['inf'])
