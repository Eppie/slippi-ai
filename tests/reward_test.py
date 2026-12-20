"""Tests for rewards and the returns computed from them."""

import dataclasses
import unittest

import numpy as np

from slippi_ai import data, paths, reward
from slippi_ai.types import Frames, StateAction

STANDING = 14
DEAD_DOWN = 0


def _toy_replays() -> list[data.ReplayInfo]:
  """The toy game from each player's perspective; p0 loses the first one."""
  config = data.DatasetConfig(
      data_dir=str(paths.TOY_DATA_DIR),
      meta_path=str(paths.TOY_META_PATH),
  )
  return data.replays_from_meta(config)


def _naive_returns(rewards: np.ndarray, discount: float) -> np.ndarray:
  returns = np.zeros(len(rewards), np.float64)
  next_return = 0.0
  for t in reversed(range(len(rewards))):
    next_return = rewards[t] + discount * next_return
    returns[t] = next_return
  return returns


class LastStockTest(unittest.TestCase):

  def test_game_ending_death_is_last_stock(self):
    actions = np.array(
        [STANDING, DEAD_DOWN, DEAD_DOWN, STANDING, STANDING, DEAD_DOWN],
        dtype=np.uint16)
    np.testing.assert_array_equal(
        reward.process_deaths(actions), [True, False, False, False, True])
    np.testing.assert_array_equal(
        reward.process_last_stock(actions), [False, False, False, False, True])

  def test_no_last_stock_when_alive_at_end(self):
    actions = np.array(
        [STANDING, DEAD_DOWN, DEAD_DOWN, STANDING, STANDING],
        dtype=np.uint16)
    self.assertFalse(reward.process_last_stock(actions).any())

  def test_needs_whole_game(self):
    actions = np.full([5, 2], STANDING, dtype=np.uint16)
    with self.assertRaises(ValueError):
      reward.process_last_stock(actions)


class WinBonusTest(unittest.TestCase):

  def test_win_bonus_on_deciding_stock(self):
    config = dataclasses.asdict(reward.RewardConfig.hal())
    win_bonus = config['win_bonus']
    self.assertGreater(win_bonus, 0)
    without_bonus = dict(config, win_bonus=0)

    # The two replays are the same game seen by the loser and by the winner.
    for replay, sign in zip(_toy_replays(), [-1, 1]):
      game = replay.read_game()
      bonus = (
          reward.compute_rewards(game, **config)
          - reward.compute_rewards(game, **without_bonus))

      loser = game.p0 if sign < 0 else game.p1
      last_death = np.flatnonzero(reward.process_deaths(loser.action))[-1]

      expected = np.zeros_like(bonus)
      expected[last_death] = sign * win_bonus
      np.testing.assert_allclose(bonus, expected, atol=1e-6)

  def test_stock_value(self):
    game = _toy_replays()[0].read_game()
    one = reward.compute_rewards(game, damage_ratio=0, nana_ratio=0)
    np.testing.assert_array_equal(np.unique(one), [-1, 0, 1])
    np.testing.assert_array_equal(one, reward.ko_diff(game))

    three = reward.compute_rewards(
        game, damage_ratio=0, nana_ratio=0, stock_value=3)
    np.testing.assert_array_equal(three, 3 * one)

  def test_hal_reward(self):
    """RewardConfig.hal is HAL's reward divided by 100."""
    hal = reward.RewardConfig.hal()
    # Damage counts the same as in the default reward.
    self.assertEqual(hal.damage_ratio, reward.RewardConfig.default().damage_ratio)
    self.assertEqual(hal.stock_value, 1.2)
    self.assertEqual(hal.win_bonus, 0.5)
    config = dataclasses.asdict(hal)

    def damage_taken(player):
      percent = player.percent.astype(np.float32)
      return np.maximum(percent[1:] - percent[:-1], 0)

    def stocks_lost(player):
      dying = player.action <= 0xA
      return (~dying[:-1] & dying[1:]).astype(np.float32)

    def last_stock_lost(player):
      lost = np.zeros(len(player.action) - 1, np.float32)
      lost[np.flatnonzero(stocks_lost(player))[-1]] = player.action[-1] <= 0xA
      return lost

    for replay in _toy_replays():
      game = replay.read_game()
      ego, opp = game.p0, game.p1
      hal_reward = (
          (damage_taken(opp) - damage_taken(ego))
          + 120 * (stocks_lost(opp) - stocks_lost(ego))
          + 50 * (last_stock_lost(opp) - last_stock_lost(ego)))
      self.assertEqual(np.abs(hal_reward).max(), 170)

      np.testing.assert_allclose(
          100 * reward.compute_rewards(game, **config), hal_reward, atol=1e-3)


class DiscountedReturnsTest(unittest.TestCase):

  def test_matches_naive(self):
    rng = np.random.default_rng(0)
    # Lengths around multiples of the block size.
    for length in [1, 7, 128, 129, 1000]:
      for discount in [1.0, 0.99855, 0.9, 0.5]:
        rewards = rng.normal(size=length).astype(np.float32)
        returns = reward.discounted_returns(rewards, discount)
        self.assertEqual(returns.dtype, np.float32)
        np.testing.assert_allclose(
            returns, _naive_returns(rewards, discount), rtol=1e-5, atol=1e-5)

  def test_empty(self):
    returns = reward.discounted_returns(np.zeros([0], np.float32), 0.99)
    self.assertEqual(returns.shape, (0,))

  def test_invalid_discount(self):
    rewards = np.zeros([4], np.float32)
    for discount in [0, -0.5, 1.5, 1e-9]:
      with self.assertRaises(ValueError):
        reward.discounted_returns(rewards, discount)

  def test_needs_one_game(self):
    with self.assertRaises(ValueError):
      reward.discounted_returns(np.zeros([4, 2], np.float32), 0.99)


class BatchReturnsTest(unittest.TestCase):
  """Returns from the data sources are those of the whole game."""

  DISCOUNT = 0.99
  UNROLL_LENGTH = 16

  def _source(self, cls=data.DataSource, **kwargs) -> data.AbstractDataSource:
    source = cls(
        replays=_toy_replays(),
        batch_size=2,
        unroll_length=self.UNROLL_LENGTH,
        extra_frames=2,
        seed=0,
        reward_kwargs=dataclasses.asdict(reward.RewardConfig.hal()),
        **kwargs,
    )
    self.addCleanup(source.shutdown)
    return source

  def test_returns_follow_rewards(self):
    source = self._source(return_discount=self.DISCOUNT)
    batch = next(source)[0].batch
    self.assertEqual(batch.returns.shape, batch.reward.shape)
    self.assertEqual(batch.returns.dtype, np.float32)
    self.assertTrue(batch.returns.any())

    # Within a chunk.
    np.testing.assert_allclose(
        batch.returns[:, :-1],
        batch.reward[:, :-1] + self.DISCOUNT * batch.returns[:, 1:],
        atol=1e-5)

    # Across chunks, which overlap by two frames, i.e. by one reward.
    returns = batch.returns.copy()  # the source reuses its buffers
    next_batch = next(source)[0].batch
    self.assertFalse(next_batch.is_resetting.any())
    np.testing.assert_allclose(returns[:, -1], next_batch.returns[:, 0])

  def test_returns_span_the_whole_game(self):
    """The returns of a chunk depend on rewards long after it."""
    game = _toy_replays()[0].read_game()
    rewards = reward.compute_rewards(
        game, **dataclasses.asdict(reward.RewardConfig.hal()))
    expected = _naive_returns(rewards, self.DISCOUNT)

    manager = data.TrajectoryManager(
        iter(_toy_replays()[:1]),
        unroll_length=self.UNROLL_LENGTH,
        encode_name=lambda name: 0,
        reward_kwargs=dataclasses.asdict(reward.RewardConfig.hal()),
        return_discount=self.DISCOUNT,
    )
    flat_chunk, meta = manager.grab_chunk()
    returns = flat_chunk[-1]
    self.assertEqual(returns.shape, (self.UNROLL_LENGTH - 1,))
    np.testing.assert_allclose(
        returns, expected[meta.start:meta.end - 1], atol=1e-5)

  def test_no_returns_without_discount(self):
    batch = next(self._source())[0].batch
    self.assertEqual(batch.returns.shape, batch.reward.shape)
    self.assertFalse(batch.returns.any())

  def test_shared_memory_source(self):
    expected = next(self._source(return_discount=self.DISCOUNT))[0].batch
    self.assertTrue(expected.returns.any())
    source = self._source(
        cls=data.SharedMemoryDataSource, return_discount=self.DISCOUNT)
    batch = next(source)[0].batch
    np.testing.assert_array_equal(batch.reward, expected.reward)
    np.testing.assert_array_equal(batch.returns, expected.returns)

  def test_to_frames(self):
    source = self._source(return_discount=self.DISCOUNT)
    batch = next(source)[0].batch

    self.assertEqual(batch.to_frames(frame_skip=1).returns, ())

    frames = batch.to_frames(frame_skip=1, with_returns=True)
    np.testing.assert_array_equal(frames.reward, batch.reward)
    np.testing.assert_array_equal(frames.returns, batch.returns)

    # With frame skip the return of a step is that of its first frame, so it
    # is the step's (discounted) reward plus the next step's return.
    frame_skip = 2
    frames = batch.to_frames(
        frame_skip, discount=self.DISCOUNT, with_returns=True)
    self.assertEqual(frames.returns.shape, frames.reward.shape)
    np.testing.assert_allclose(
        frames.returns[:, :-1],
        frames.reward[:, :-1]
        + self.DISCOUNT ** frame_skip * frames.returns[:, 1:],
        atol=1e-5)

  def test_delayed_frames(self):
    num_states, batch_size, skip_delay = 8, 2, 3
    time = np.arange(num_states, dtype=np.float32)
    time = np.broadcast_to(time[:, np.newaxis], (num_states, batch_size))
    frames = Frames(
        state_action=StateAction(state=time, action=[time], name=time),
        is_resetting=np.zeros((num_states, batch_size), dtype=bool),
        reward=time[:-1],
        returns=10 * time[:-1],
    )

    delayed = data.delayed_frames(frames, skip_delay)
    np.testing.assert_array_equal(delayed.returns, 10 * delayed.reward)

    delayed = data.delayed_frames(frames, skip_delay, keep_prefix_rewards=True)
    np.testing.assert_array_equal(delayed.returns, 10 * delayed.reward)

    # Missing returns stay missing.
    delayed = data.delayed_frames(frames._replace(returns=()), skip_delay)
    self.assertEqual(delayed.returns, ())


if __name__ == '__main__':
  unittest.main()
