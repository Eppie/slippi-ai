import numpy as np
import pytest

from slippi_ai.sim_env import tipper_reward as tip


@pytest.mark.parametrize('physical_port', [1, 2])
def test_smash_finish_attribution(physical_port):
  # Columns exercise the three tippers, a sourspot, an aerial tipper,
  # a recovered victim, an overwritten hit, a throw and a fresh episode.
  n = 9
  fields = [(k, 'i4') for k in ('source_player', 'char_id', 'action_id', 'percent',
                                 'stocks', 'present', 'hitlag', 'hitstun')]
  frame = np.zeros(n, [('slots', fields, (2,))])
  m, f = frame['slots'][:, 0], frame['slots'][:, 1]
  m['source_player'], f['source_player'] = physical_port-1, 2-physical_port
  m['char_id'], f['char_id'] = 18, 1
  frame['slots']['stocks'], frame['slots']['present'] = 4, 1
  hits = np.zeros((n, 4), [(k, 'i4') for k in ('kind', 'action', 'hitbox', 'source')])
  hit = hits[:, 2-physical_port]
  tracker = tip.TipperTracker(frame, hits, 1, True)
  reset = np.zeros(n, bool)
  hit['kind'], hit['source'], hit['hitbox'] = 1, physical_port-1, 3
  hit['action'] = [60, 63, 64, 60, 66, 60, 63, 64, 64]
  hit['hitbox'][3] = 0
  f['action_id'] = 88
  tracker.advance(frame, reset)
  np.testing.assert_equal(tracker.events[:5], np.array([1, 2, 4, 0, 0]) << 8)

  hit['kind'] = 0
  f['action_id'][5] = 14
  hit['kind'][6], hit['hitbox'][6] = 1, 2
  f['action_id'][7] = 241
  reset[8] = True
  tracker.advance(frame, reset)
  reset[:] = False
  hit['kind'] = 0
  f['action_id'], f['stocks'] = 1, 3
  f['percent'][7] += 4
  m['stocks'][0] -= 1
  tracker.advance(frame, reset)
  np.testing.assert_equal(tracker.events, [tip.FORWARD | tip.OWN_LOSS, tip.UP, tip.DOWN,
      tip.OTHER, tip.OTHER, tip.UNATTRIBUTED, tip.OTHER, tip.OTHER, tip.UNATTRIBUTED])
  np.testing.assert_allclose(tip.rewards(tracker.events, 1.2, 2.4), [0,1.2,1.2,-1.2,-1.2,0,-1.2,-1.2,0])
  tracker.tipper_kos[:2] = [4, 3]
  for lane in range(2):
    tracker.finish(lane, dict(winner_port=physical_port, stockout=True), physical_port)
  assert tracker.events[0] & tip.FOUR_TIPPER_WIN
  assert not tracker.events[1] & tip.FOUR_TIPPER_WIN


def test_six_native_smash_stock_losses():
  """Connect both a tipper and a sourspot of each smash on an actual Fox."""
  import melee_sim as sim

  # Different approach distances expose different sword hitboxes. Fox jumps
  # on the up-smash lanes so the blade can reach him above the ground scoops.
  approach_frames = np.array([34, 42, 49, 49, 36, 43])
  jump_start = np.array([-100, -100, 228, 246, -100, -100])
  config = sim.MatchConfig(stage=sim.Stage.FINAL_DESTINATION, seed=123, damage_ratio=2.,
      players=(sim.PlayerConfig(sim.Character.MARTH),
               sim.PlayerConfig(sim.Character.FOX, start_percent=100)))
  with sim.EnvBatch(batch_size=6, length=8) as env:
    env.configure_matches([config] * 6)
    env.reset_all()
    tracker = tip.TipperTracker(env.current_frame, env.record_damage_hits(), 1, False)
    results = np.zeros(6, np.uint32)
    for t in range(650):
      if env.t == env.length:
        env.reset_cursor()
      players = env.controller_action_view[env.t]['players']
      players['main_stick_x'][:, 0] = np.where((t >= 130) & (t < 130 + approach_frames), 1., .5)
      players['buttons']['X'][:, 1] = (t >= jump_start) & (t < jump_start + 6)
      players['c_stick_x'][:, 0] = .5
      players['c_stick_y'][:, 0] = .5
      if t == 242:
        players['c_stick_x'][:2, 0] = 1.
        players['c_stick_y'][2:4, 0] = 1.
        players['c_stick_y'][4:, 0] = 0.
      reset, _ = env.step_and_reset()
      tracker.advance(env.current_frame, reset)
      results |= tracker.events & (tip.TIPPER | tip.OTHER | tip.UNATTRIBUTED)
      if results.all():
        break
    np.testing.assert_equal(results, [tip.FORWARD, tip.OTHER, tip.UP, tip.OTHER, tip.DOWN, tip.OTHER])
