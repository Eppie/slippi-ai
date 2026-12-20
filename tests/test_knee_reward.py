import numpy as np
import pytest

from slippi_ai.sim_env import knee_reward as knee


@pytest.mark.parametrize('physical_port', [1, 2])
def test_knee_requires_own_direct_finishing_hit(physical_port):
  # Lanes: two forward-air hitboxes, back air, opponent's hit, non-body hit,
  # recovered victim, overwritten by jab, later throw, reset.
  n = 9
  fields = [(k, 'i4') for k in ('source_player', 'char_id', 'action_id', 'percent',
                                 'stocks', 'present', 'hitlag', 'hitstun')]
  frame = np.zeros(n, [('slots', fields, (2,))])
  falcon, opp = frame['slots'][:, 0], frame['slots'][:, 1]
  falcon['source_player'], opp['source_player'] = physical_port - 1, 2 - physical_port
  falcon['char_id'], opp['char_id'] = 2, 1
  frame['slots']['stocks'], frame['slots']['present'] = 4, 1
  hits = np.zeros((n, 4), [(k, 'i4') for k in ('kind', 'action', 'hitbox', 'source')])
  hit = hits[:, 2 - physical_port]
  tracker = knee.KneeTracker(frame, hits, 1, True)
  reset = np.zeros(n, bool)
  hit['kind'], hit['source'], hit['action'] = 1, physical_port - 1, 66
  hit['hitbox'][1], hit['action'][2] = 2, 67
  hit['source'][3], hit['kind'][4] = 2 - physical_port, 2
  opp['action_id'] = 88
  tracker.advance(frame, reset)
  assert not knee.rewards(tracker.events, 1).any()

  hit['kind'] = 0
  opp['action_id'][5] = 14
  hit['kind'][6], hit['action'][6] = 1, 44
  opp['action_id'][7] = 241
  reset[8] = True
  tracker.advance(frame, reset)

  reset[:] = False
  hit['kind'] = 0
  opp['action_id'], opp['stocks'] = 1, 3
  opp['percent'][7] += 4
  falcon['stocks'][0] -= 1
  tracker.advance(frame, reset)
  np.testing.assert_equal(knee.rewards(tracker.events, 1.), [1,1,0,0,0,0,0,0,0])
  assert tracker.events[0] & knee.OWN_LOSS
  # A win, including a win with four knees, carries no extra reward.
  tracker.events[:] = 0
  tracker.target_kos[0] = 4
  game = dict(winner_port=physical_port, stockout=True)
  tracker.finish(0, game, physical_port)
  assert tracker.events[0] & knee.FOUR_TARGET_WIN and game['knee_kos'] == 4
  assert not knee.rewards(tracker.events, 1.).any()


def test_native_falcon_forward_air_stock():
  import melee_sim as sim

  # Two otherwise identical games. Only the first Falcon presses C-stick
  # forward in the air. Play on past the KO so a respawn cannot duplicate it.
  config = sim.MatchConfig(stage=sim.Stage.FINAL_DESTINATION, seed=123, damage_ratio=2.,
      players=(sim.PlayerConfig(sim.Character.FALCON),
               sim.PlayerConfig(sim.Character.FOX, start_percent=100)))
  with sim.EnvBatch(batch_size=2, length=8) as env:
    env.configure_matches([config, config])
    env.reset_all()
    tracker = knee.KneeTracker(env.current_frame, env.record_damage_hits(), 1, False)
    score = np.zeros(2)
    for t in range(410):
      if env.t == env.length:
        env.reset_cursor()
      players = env.controller_action_view[env.t]['players']
      players['main_stick_x'][:, 0] = 1. if 130 <= t < 164 else .5
      players['buttons']['X'][:, 0] = (t == 225)
      players['c_stick_x'][:, 0] = [1. if t == 232 else .5, .5]
      reset, _ = env.step_and_reset()
      tracker.advance(env.current_frame, reset)
      score += knee.rewards(tracker.events, 1.)
    np.testing.assert_equal(score, [1., 0.])
    np.testing.assert_equal(env.current_frame['slots']['stocks'][:, 1], [3, 4])
