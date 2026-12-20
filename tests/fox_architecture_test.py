import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from melee import Stage

from slippi_ai.jax import networks


def test_matchup_adapter_is_identity_outside_the_selected_characters():
  adapter = networks.MatchupAdapter(8, 4, (1, 2), nnx.Rngs(9))
  x = jax.random.normal(jax.random.key(3), (3, 8))
  character = jnp.array([1, 2, 3])
  np.testing.assert_array_equal(adapter(x, character), x)
  adapter.up.kernel[...] = jnp.ones((8, 8))
  y = adapter(x, character)
  assert np.any(np.asarray(y[:2]) != np.asarray(x[:2]))
  np.testing.assert_array_equal(y[2], x[2])


def test_swiglu_block_uses_both_projections():
  block = networks.ResBlock(nnx.Rngs(3), 8, 12, swiglu=True)
  x = jax.random.normal(jax.random.key(1), (4, 8))
  block.linear2.kernel[...] = jax.random.normal(jax.random.key(2), (12, 8))
  gate, value = jnp.split(block.linear1(block.layernorm(x)), 2, -1)
  np.testing.assert_allclose(block(x), x + block.linear2(jax.nn.silu(gate) * value), atol=1e-6)


def test_motion_uses_past_delayed_frame_and_masks_resets_and_teleports():
  positions = jnp.array([[63., 4., 74., 8., 1.]] * 3)
  previous = jnp.array([[61., 5., 75., 8., 1.],
                        [61., 5., 75., 8., 1.],
                        [-80., 50., 75., 8., 1.]])
  features = networks.MotionEmbedNetwork._features(
      positions, previous, jnp.full(3, Stage.BATTLEFIELD.value), jnp.array([False, True, False]))
  np.testing.assert_allclose(features[0], [.55, .2, 1., -.5, -1.5, .5, .27, -.28], atol=1e-5)
  np.testing.assert_allclose(features[1, 2:6], 0.)
  np.testing.assert_allclose(features[2, 2:6], [0., 0., -.5, 0.])


def test_motion_context_survives_unroll_boundaries_and_resets():
  from slippi_ai.jax import embed

  config = networks.default_config()
  config.update(name='tx_like', motion_features=True, matchup_adapter_rank=4,
                matchup_adapter_characters=(1, 2))
  config['tx_like'].update(hidden_size=16, ffw_width=24, activation='swiglu')
  net = networks.build_embed_network(
      nnx.Rngs(0), embed.EmbedConfig(), num_names=2, network_config=config, frame_skip=1)
  inputs = net.dummy((9, 2))
  g = inputs.state
  x = jnp.arange(18, dtype=jnp.float32).reshape((9, 2))
  g = g._replace(p0=g.p0._replace(x=x), p1=g.p1._replace(x=30 - x),
                 stage=jnp.full_like(g.stage, Stage.BATTLEFIELD.value))
  inputs = inputs._replace(state=g)
  resets = jnp.zeros((9, 2), dtype=bool).at[4, 1].set(True)
  initial = net.initial_state(2, nnx.Rngs(0))
  whole, final = net.unroll(inputs, resets, initial)
  left, carry = net.unroll(jax.tree.map(lambda v: v[:4], inputs), resets[:4], initial)
  empty, unchanged = net.unroll(jax.tree.map(lambda v: v[:0], inputs), resets[:0], carry)
  assert empty.shape == (0, 2, net.output_size)
  jax.tree.map(np.testing.assert_array_equal, carry, unchanged)
  right, last = net.unroll(jax.tree.map(lambda v: v[4:], inputs), resets[4:], carry)
  np.testing.assert_allclose(whole, jnp.concatenate((left, right)), atol=1e-5)
  outputs, history = net.scan(inputs, resets, initial)
  np.testing.assert_allclose(whole, outputs, atol=1e-5)
  for a, b, h in zip(jax.tree.leaves(final), jax.tree.leaves(last), jax.tree.leaves(history)):
    np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_allclose(a, h[-1], atol=1e-5)
