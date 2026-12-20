"""Reduce device-side logging arrays before copying their means to the host."""

import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def _pack_means(arrays):
  # Packing also avoids a separate device-to-host copy for each scalar metric.
  return jnp.stack([jnp.mean(array) for array in arrays])


def to_host_means(tree):
  leaves, structure = jax.tree.flatten(tree)
  positions = [i for i, value in enumerate(leaves)
               if isinstance(value, jax.Array)
               and jnp.issubdtype(value.dtype, jnp.floating)]
  if positions:
    means = np.asarray(jax.device_get(
        _pack_means(tuple(leaves[i] for i in positions))))
    for i, value in zip(positions, means):
      leaves[i] = value.item()

  # Keep host arrays on the host. Integer and boolean metrics retain NumPy's
  # reduction semantics, including float64 means of large integer values.
  tree = jax.device_get(jax.tree.unflatten(structure, leaves))
  return jax.tree.map(
      lambda value: value.mean().item() if isinstance(value, np.ndarray) else value,
      tree)
