from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from slippi_ai import eval_lib, observations
from slippi_ai.jax import agents, controller_heads, embed, networks, policies, saving


@pytest.mark.parametrize('frame_skip', [1, 2])
def test_frozen_agent_keeps_sampled_controls_and_recurrent_state(frame_skip):
  network = networks.default_config()
  network.update(name='tx_like')
  network['tx_like'].update(hidden_size=16, ffw_width=24)

  def agent(return_logits):
    policy = saving.policy_from_configs(
        network, controller_heads.default_config(), embed.EmbedConfig(),
        policies.PolicyConfig(frame_skip=frame_skip), 2, nnx.Rngs(1))
    return agents.BasicAgent(policy, batch_size=2, name_code=0, seed=71,
                             pack_args=True, return_logits=return_logits)

  baseline, frozen = agent(True), agent(False)
  game = baseline._policy.network.dummy((2,)).state
  frames = [(game, np.array([i == 1, i == 3])) for i in range(5)]

  def get_outputs(worker):
    return [worker.dummy_sample_outputs((2,)), worker.step(*frames[0]),
            *worker.multi_step(frames[1:4]), worker.step(*frames[4])]

  for expected, actual in zip(get_outputs(baseline), get_outputs(frozen), strict=True):
    assert jax.tree.leaves(expected.logits)
    assert actual.logits == ()
    jax.tree.map(np.testing.assert_array_equal, expected.controller_state, actual.controller_state)
  jax.tree.map(np.testing.assert_array_equal, baseline.hidden_state(), frozen.hidden_state())


def test_functional_agent_shares_rng_and_updated_weights_across_batch_sizes():
  config = networks.default_config()
  config.update(name='tx_like')
  config['tx_like'].update(hidden_size=16, ffw_width=24)

  def policy(seed):
    return saving.policy_from_configs(config, controller_heads.default_config(),
        embed.EmbedConfig(), policies.PolicyConfig(), 2, nnx.Rngs(seed))

  reference = agents.BasicAgent(policy(1), batch_size=1, name_code=0, seed=71)
  functional = agents.BasicAgent(policy(1), batch_size=1, name_code=0, seed=71, functionalize=True)
  game = reference._policy.network.dummy((1,)).state
  reset = np.array([False])
  reference.warmup()
  functional.warmup()
  weights = jax.tree.map(jnp.zeros_like, reference._policy.get_state())
  for update in (False, True):
    if update:
      for agent in (reference, functional):
        agent.set_policy_state(weights)
    # Dolphin can switch from single-frame warmup to batched play and back.
    def sample(agent):
      return [*agent.multi_step([(game, reset)] * 3), agent.step(game, reset)]
    expected, actual = sample(reference), sample(functional)
    for target, result in zip(expected, actual, strict=True):
      jax.tree.map(np.testing.assert_array_equal, target.controller_state, result.controller_state)
      for a, b in zip(jax.tree.leaves(target.logits), jax.tree.leaves(result.logits), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    logits = jax.tree.leaves(actual[0].logits)
    if update:
      for tensor in logits:
        np.testing.assert_array_equal(tensor, np.zeros_like(tensor))
      # The state can be shared with a trainer that still owns its buffers.
      for tensor in jax.tree.leaves(weights):
        assert not tensor.is_deleted()
    else:
      assert any(np.any(tensor) for tensor in logits)


@pytest.mark.parametrize('functionalize', [False, True])
def test_time_major_delayed_agent_preserves_actions_resets_and_rng(functionalize):
  network = networks.default_config()
  network['name'] = 'tx_like'
  network['tx_like'].update(hidden_size=16, ffw_width=24)

  def delayed(time_major):
    policy = saving.policy_from_configs(
        network, controller_heads.default_config(), embed.EmbedConfig(),
        policies.PolicyConfig(delay=4), 2, nnx.Rngs(1))
    return eval_lib.DelayedAgent(
        policy, observations.ObservationConfig(), batch_size=2, batch_steps=3,
        name_code=0, jax=dict(pack_args=True, time_major_inputs=time_major,
                              functionalize=time_major and functionalize, seed=71))

  reference, candidate = delayed(False), delayed(True)
  for i in range(15):
    if i == 6:
      weights = jax.tree.map(jnp.zeros_like, reference.policy.get_state())
      for agent in (reference, candidate):
        agent.set_policy_state(weights)
    game = jax.tree.map(np.zeros_like, candidate._input_buffers[0][0])
    game.p0.percent[:] = (i, i * 2)
    reset = np.array([i in (1, 6), i == 4])
    a, b = [agent.step(game, reset) for agent in (reference, candidate)]
    jax.tree.map(np.testing.assert_array_equal, a.controller_state, b.controller_state)
    jax.tree.map(np.testing.assert_allclose, a.logits, b.logits)
  jax.tree.map(np.testing.assert_allclose, reference.hidden_state, candidate.hidden_state)


@pytest.mark.parametrize('batch_steps', [0, 2])
def test_async_agent_delivers_inference_failure_to_game_loop(monkeypatch, batch_steps):
  from slippi_ai import eval_lib
  worker = mock.Mock()
  error = ValueError('invalid observation')
  worker.step.side_effect = worker.multi_step.side_effect = error
  monkeypatch.setattr(eval_lib, 'build_basic_agent', lambda **kw: worker)
  monkeypatch.setattr(eval_lib.observations, 'build_observation_filter', lambda *a, **kw: mock.Mock())
  agent = eval_lib.AsyncDelayedAgent(mock.Mock(delay=batch_steps), None, 1, batch_steps=batch_steps)
  with agent.run():
    for _ in range(batch_steps):
      agent.step(None, np.array([False]))
    with pytest.raises(RuntimeError, match='inference failed') as caught:
      agent.step(None, np.array([False]))
    assert caught.value.__cause__ is error
    with pytest.raises(RuntimeError, match='inference failed'):
      agent.pop()
