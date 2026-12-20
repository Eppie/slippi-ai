"""Calculate rewards."""

import dataclasses

import numpy as np

import melee
from slippi_ai.types import Game, Player, S, UInt16Array, BoolArray

def is_dying(player_action: UInt16Array[S]) -> BoolArray[S]:
  # See https://docs.google.com/spreadsheets/d/1JX2w-r2fuvWuNgGb6D3Cs4wHQKLFegZe2jhbBuIhCG8/edit#gid=13
  return player_action <= 0xA

def process_deaths(player_action: UInt16Array[S]) -> BoolArray[S]:
  deaths = is_dying(player_action)
  # Players are in a dead action-state for many consecutive frames.
  # Prune all but the first frame of death
  return np.logical_and(np.logical_not(deaths[:-1]), deaths[1:])

def process_last_stock(player_action: UInt16Array[S]) -> BoolArray[S]:
  """Marks the death on which a player loses their last stock.

  The game ends when a player loses their last stock, so that player is still
  in a dying action state on the final frame, and the death that put them
  there is the last one. This is inferred from the end of the game, so it needs
  the whole game rather than a chunk of it. A player who quits while dying
  counts as having lost their last stock.
  """
  if player_action.ndim != 1:
    raise ValueError(
        'Finding the last stock needs a whole unbatched game, got actions of '
        f'shape {player_action.shape}.')

  deaths = process_deaths(player_action)
  last_stock = np.zeros_like(deaths)
  if is_dying(player_action[-1]) and deaths.any():
    last_stock[np.flatnonzero(deaths)[-1]] = True
  return last_stock

def process_damages(damages: np.ndarray) -> np.ndarray:
  damages = damages.astype(np.float32)
  return np.maximum(damages[1:] - damages[:-1], 0)

def grabbed_ledge(player_action: np.ndarray) -> np.ndarray:
  is_ledge_grab = player_action == melee.Action.EDGE_CATCHING.value
  return np.logical_and(np.logical_not(is_ledge_grab[:-1]), is_ledge_grab[1:])

def get_bad_ledge_grabs(player: Player, opponent: Player) -> np.ndarray:
  ledge_grabs = grabbed_ledge(player.action)

  # Don't penalize if opponent is offstage
  opponent_direction = player.x < opponent.x  # True if opponent is right
  center_direction = player.x < 0  # True if center is right
  opponent_towards_center = opponent_direction == center_direction
  bad_ledge_grabs = np.logical_and(ledge_grabs, opponent_towards_center[:-1])

  # Also ok if opponent is invincible (like after respawn)
  bad_ledge_grabs = np.logical_and(
      bad_ledge_grabs, np.logical_not(opponent.invulnerable[:-1]))

  return bad_ledge_grabs

def normalize(xys, epsilon=1e-6):
  r = np.sqrt(np.sum(np.square(xys), axis=-1, keepdims=True))
  return xys / (r + epsilon)

def compute_approaching_factor(
    player: Player, opponent: Player) -> np.ndarray:
  """Measures how much we are approaching the opponent on each frame."""
  xy = np.stack([player.x, player.y], axis=-1)
  v = xy[1:] - xy[:-1]

  opp_xy = np.stack([opponent.x, opponent.y], axis=-1)
  dxy = normalize(opp_xy - xy)

  approach_factor = np.sum(v * dxy[:-1], axis=-1)

  # Player teleports when respawning.
  dying = is_dying(player.action)
  respawning = np.logical_and(dying[:-1], np.logical_not(dying[1:]))

  # Don't approach an already dead opponent; incentivizes wasting jumps.
  opponent_dying = is_dying(opponent.action)

  mask = np.logical_or(respawning, opponent_dying[:-1])

  approach_factor = np.where(mask, 0, approach_factor)

  return approach_factor

stage_to_edge_x = {
    stage.value: x for stage, x in melee.stages.EDGE_POSITION.items()
}
get_edge_x = np.vectorize(lambda x: stage_to_edge_x.get(x, 100))

# Above this height is considered offstage for the purposes of stalling.
# The highest top platform is at 54.4 on Battlefield.
MAX_STALLING_Y = 60

def amount_offstage(player: Player, stage: np.ndarray) -> np.ndarray:
  stage_xs = get_edge_x(stage[0])
  dx = np.maximum(np.abs(player.x) - stage_xs, 0)

  below = -np.minimum(player.y, 0)
  above = np.maximum(player.y - MAX_STALLING_Y, 0)
  dy = np.maximum(below, above)

  return np.sqrt(np.square(dx) + np.square(dy))


DEFAULT_STALLING_THRESHOLD = 30

def is_stalling_offstage(
    player: Player,
    opponent: Player,
    stage: np.ndarray,
    threshold: float = DEFAULT_STALLING_THRESHOLD,
) -> np.ndarray:
  opponent_offstage = amount_offstage(opponent, stage) > 0
  is_stalling = amount_offstage(player, stage) > threshold
  return np.logical_and(~opponent_offstage, is_stalling)

def is_aerial_shine(player: Player):
  is_fox = player.character == melee.Character.FOX.value
  is_falco = player.character == melee.Character.FALCO.value
  is_spacie = np.logical_or(is_fox, is_falco)

  # We only care about aerial shines.
  is_shine = player.action == melee.Action.DOWN_B_AIR

  return np.logical_and(is_spacie, is_shine)

# HAL (https://ericyuegu.com/hillclimbing-melee) scores a percent of damage as
# 1, a stock as 120 and the stock that decides the game as a further 50. Its
# rewards are divided by 100 here, which puts damage on the same scale as in
# the default reward.
HAL_REWARD_SCALE = 100
HAL_STOCK_VALUE = 120
HAL_WIN_REWARD = 50

@dataclasses.dataclass
class RewardConfig:
  damage_ratio: float = 0.01
  ledge_grab_penalty: float = 0
  approaching_factor: float = 0
  stalling_penalty: float = 0  # per second
  stalling_threshold: float = DEFAULT_STALLING_THRESHOLD
  nana_ratio: float = 0.5
  # Reward for taking a stock.
  stock_value: float = 1
  # Extra reward for taking the opponent's last stock. Only available when
  # rewards are computed from whole games (see compute_rewards).
  win_bonus: float = 0

  @classmethod
  def default(cls):
    return cls(
        damage_ratio=0.01,
        ledge_grab_penalty=0.02,
        approaching_factor=1e-3,
        stalling_penalty=0.2,
        stalling_threshold=DEFAULT_STALLING_THRESHOLD,
        nana_ratio=0.5,
    )

  @classmethod
  def hal(cls):
    """HAL's reward, divided by HAL_REWARD_SCALE.

    Anything measured against the reward, such as the AWR temperature, is
    rescaled the same way.
    """
    return cls(
        damage_ratio=1 / HAL_REWARD_SCALE,
        ledge_grab_penalty=0,
        approaching_factor=0,
        stalling_penalty=0,
        nana_ratio=0,
        stock_value=HAL_STOCK_VALUE / HAL_REWARD_SCALE,
        win_bonus=HAL_WIN_REWARD / HAL_REWARD_SCALE,
    )

def ko_diff(game: Game[S]) -> np.ndarray[S, np.dtype[np.int32]]:
  """Compute the KO difference (p0 KOs - p1 KOs) per frame."""
  p0_deaths = process_deaths(game.p0.action).astype(np.int32)
  p1_deaths = process_deaths(game.p1.action).astype(np.int32)

  return p1_deaths - p0_deaths

def compute_rewards(
    game: Game,
    damage_ratio: float = 0.01,
    ledge_grab_penalty: float = 0,
    approaching_factor: float = 0,
    stalling_penalty: float = 0,  # per second
    stalling_threshold: float = DEFAULT_STALLING_THRESHOLD,
    nana_ratio: float = 0.5,
    stock_value: float = 1,
    win_bonus: float = 0,
) -> np.ndarray:
  '''
    Args:
      game: nest of np.arrays of length T, from make_dataset.py
      damage_ratio: Reward for each percent of damage dealt
      stock_value: Reward for taking a stock
      win_bonus: Extra reward for taking the opponent's last stock. Requires
        game to be a whole unbatched game; see process_last_stock.
    Returns:
      A length (T-1) np.array of rewards
  '''

  def compute_base_reward(player: Player) -> np.ndarray:
    deaths = stock_value * process_deaths(player.action).astype(np.float32)
    damages = damage_ratio * process_damages(player.percent)
    return - (deaths + damages)

  def player_reward(player: Player, opponent: Player):
    reward = compute_base_reward(player)

    if win_bonus != 0:
      last_stock = process_last_stock(player.action).astype(np.float32)
      reward -= win_bonus * last_stock

    if nana_ratio != 0 and player.nana != ():
      nana_reward = nana_ratio * compute_base_reward(player.nana)
      nana_reward = np.where(player.nana.exists[1:], nana_reward, 0)
      reward += nana_reward

    bad_ledge_grabs = get_bad_ledge_grabs(player, opponent).astype(np.float32)
    reward -= ledge_grab_penalty * bad_ledge_grabs

    stalling = is_stalling_offstage(player, opponent, game.stage, stalling_threshold)[1:]
    reward -= (stalling_penalty / 60) * stalling.astype(np.float32)

    reward += approaching_factor * compute_approaching_factor(player, opponent)

    return reward

  # Zero-sum rewards ensure there can be no collusion.
  rewards = player_reward(game.p0, game.p1) - player_reward(game.p1, game.p0)

  # sanity checks
  max_reward = 1 + abs(stock_value) + abs(win_bonus)
  assert np.all(rewards > -max_reward)
  assert np.all(rewards < max_reward)
  assert rewards.dtype == np.float32

  return rewards

def discounted_returns(
    rewards: np.ndarray,
    discount: float,
    block_size: int = 128,
) -> np.ndarray:
  """Discounted sum of the rewards from each frame to the end of the game.

  returns[t] = sum_k discount^k * rewards[t + k]

  Args:
    rewards: Length T array of per-frame rewards for one whole game.
    discount: Per-frame discount factor.
    block_size: Number of frames to compute at once.
  Returns:
    A length T float32 array of returns.
  """
  if rewards.ndim != 1:
    raise ValueError(f'Expected one game of rewards, got shape {rewards.shape}.')

  # Within a block the returns are suffix sums of the rewards discounted to the
  # start of the block, which are then discounted back to their own frames.
  # Short blocks keep the powers of the discount from underflowing.
  powers = discount ** np.arange(block_size + 1, dtype=np.float64)
  if not (0 < discount <= 1 and powers[-1] > 0):
    raise ValueError(f'Unsupported discount {discount}.')

  rewards = rewards.astype(np.float64)
  returns = np.empty_like(rewards)
  next_return = 0.0  # the return following the block

  for end in range(len(rewards), 0, -block_size):
    start = max(end - block_size, 0)
    n = end - start
    suffix_sums = np.cumsum((rewards[start:end] * powers[:n])[::-1])[::-1]
    returns[start:end] = suffix_sums / powers[:n] + next_return * powers[n:0:-1]
    next_return = returns[start]

  return returns.astype(np.float32)

def player_stats(
    player: Player,
    opponent: Player,
    stage: np.ndarray,
    stalling_threshold: float = DEFAULT_STALLING_THRESHOLD,
) -> dict:
  FPM = 60 * 60

  stats = dict(
      deaths=process_deaths(player.action).mean() * FPM,
      damages=process_damages(player.percent).mean() * FPM,
      ledge_grabs=get_bad_ledge_grabs(player, opponent).mean() * FPM,
      approaching_factor=compute_approaching_factor(player, opponent).mean(),
      stalling=is_stalling_offstage(player, opponent, stage, stalling_threshold).mean(),
  )

  if player.nana != ():
    nana_deaths = process_deaths(player.nana.action).astype(np.float32)
    nana_deaths = np.where(player.nana.exists[1:], nana_deaths, 0)

    nana_damages = process_damages(player.nana.percent).astype(np.float32)
    nana_damages = np.where(player.nana.exists[1:], nana_damages, 0)

    stats.update(
        nana_deaths=nana_deaths.mean() * FPM,
        nana_damages=nana_damages.mean() * FPM,
    )

  return stats

def player_stats_from_game(game: Game, swap: bool = False, **kwargs) -> dict:
  p0, p1 = (game.p1, game.p0) if swap else (game.p0, game.p1)
  return player_stats(p0, p1, game.stage, **kwargs)

# TODO: test that the two ways of getting reward yield the same results
def get_reward(
    prev_state: melee.GameState,
    next_state: melee.GameState,
    own_port: int,
    opponent_port: int,
    damage_ratio: float = 0.01,
) -> float:
  """Reward implemented directly on gamestates."""

  def player_reward(port: int):
    players = [prev_state.players[port], next_state.players[port]]
    actions = np.array([p.action for p in players])
    deaths = process_deaths(actions).astype(np.float32).item()

    percents = np.array([p.percent for p in players])
    damage = damage_ratio * process_damages(percents).item()
    return - (deaths + damage)

  return player_reward(own_port) - player_reward(opponent_port)
