import numpy as np
import pytest

from slippi_ai.sim_env.rest_reward import (
    ATTEMPT, HIT, OTHER_KO, OWN_LOSS, REST_KO, UNATTRIBUTED, RestTracker, stock_rewards,
    CLEAN_FINISH, MATCH_LOSS, LEDGE_REGRAB, ACTIONABLE, INACTIVE, MOVE_COUNTING, MOVE_CONNECTED,
    InactivityClock, ThrowDefense, fox_stock_rewards, MATCH_WIN, MATCH_DRAW,
    next_rest_weight, percent_shaping, FOUR_REST_WIN)


@pytest.mark.parametrize('terminal', [MATCH_WIN, MATCH_LOSS, MATCH_DRAW])
def test_percent_potential_rewards_damage_and_telescopes_through_terminal(terminal):
  puff = np.array([0, 0, 40, 40, 80, 0], dtype=np.uint16)
  fox = np.array([0, 150, 150, 0, 0, 0], dtype=np.uint16)
  events = np.array([0, 0, REST_KO, terminal, 0], dtype=np.uint16)
  resets = np.array([True, False, False, False, False, True])
  discount = .99
  shaped = percent_shaping(puff, fox, events, resets, .005, discount)
  np.testing.assert_allclose(shaped, [.594, -.204, -.598, .2, 0.], atol=1e-6)
  assert abs(sum(shaped * discount**np.arange(5))) < 1e-6


@pytest.mark.parametrize('port', (1, 2))
def test_rest_inactivity_only_charges_after_150_actionable_frames(port):
  fields = [(name, 'i4') for name in ('source_player', 'char_id', 'stocks', 'percent', 'present',
                                        'action_id', 'action_frame', 'hitstun', 'hitlag')]
  frame = np.zeros(7, [('frame_id', 'i4'), ('slots', fields, (2,))])
  slots = frame['slots']
  slots['source_player'][:] = (0, 1)
  slots['stocks'], slots['present'], slots['action_id'] = 4, 1, 14
  p, f = slots[:, port-1], slots[:, 2-port]
  p['char_id'], f['char_id'] = 15, 1
  credit = np.zeros((len(frame), 2), [(k, 'i4') for k in ('instance','attack_instance','source','landed')])
  reset = np.zeros(len(frame), bool)
  tracker = RestTracker(frame, credit, port, inactivity_grace=150)
  frame['frame_id'] = -1
  tracker.advance(frame, credit, reset)
  assert not tracker.events.any()
  frame['frame_id'] = 0
  for _ in range(150):
    tracker.advance(frame, credit, reset)
    assert (tracker.events == ACTIONABLE).all()
  total = np.zeros(len(frame))
  for _ in range(60):
    tracker.advance(frame, credit, reset)
    assert (tracker.events == (ACTIONABLE | INACTIVE)).all()
    total += stock_rewards(tracker.events, 1.2, 2.4, .06, .05)
  np.testing.assert_allclose(total, -.05)

  # Puff hits Fox, eats a no-hitlag laser, lands a grab, or hits shield.
  f['percent'][0] = p['percent'][1] = 4
  credit[0, 2-port]['source'], credit[0, 2-port]['instance'] = port-1, 3
  credit[1, port-1]['source'], credit[1, port-1]['instance'] = 2-port, 7
  f['action_id'][2:4] = [223, 181]
  # A missed Rest and holding shield both count. Hitstun suspends the timer.
  p['action_id'][4], p['hitstun'][5], p['action_id'][6] = 369, 10, 179
  tracker.advance(frame, credit, reset)
  np.testing.assert_equal((tracker.events & INACTIVE) != 0, [0,0,0,0,1,0,1])
  p['action_id'][4], p['hitstun'][5] = 14, 0
  f['stocks'][6] -= 1
  tracker.advance(frame, credit, reset)
  np.testing.assert_equal((tracker.events & INACTIVE) != 0, [0,0,0,0,1,1,0])
  reset[:] = True
  tracker.advance(frame, credit, reset)
  assert not tracker.events.any()
  assert not tracker.inactivity.elapsed.any()


@pytest.mark.parametrize('startup,recovery', [
    (66, 71), (67, 42), (212, 212), (214, 214), (346, 348),
    (364, 363), (366, 365), (370, 369), (56, 56), (187, 187), (256, 256)])
def test_inactivity_move_contact_and_whiff(startup, recovery):
  fields = [(name, 'i4') for name in ('action_id', 'action_frame', 'present', 'hitlag', 'hitstun')]
  puff, fox = np.zeros((2, 5), fields)
  for player in (puff, fox):
    player['present'], player['action_id'] = 1, 14
  clock = InactivityClock(puff, fox, 150)
  clock.elapsed[:] = 150
  empty = np.zeros(5, bool)
  def tick(outgoing=empty, incoming=empty, lost=empty, reset=empty):
    return clock.advance(10, puff, fox, outgoing, incoming, lost, reset)
  count = ACTIONABLE | MOVE_COUNTING
  puff['action_id'] = startup
  np.testing.assert_equal(tick(), [count | INACTIVE] * 5)
  puff['action_frame'] = 2
  # No contact, body hit, shield hit, incoming hit only, body hit then episode reset.
  fox['action_id'][2] = 181
  np.testing.assert_equal(tick(outgoing=np.array([0,1,0,0,1],bool),
                               incoming=np.array([0,0,0,1,0],bool)),
                          [count | INACTIVE, MOVE_CONNECTED, MOVE_CONNECTED, 0, MOVE_CONNECTED])
  fox['action_id'] = 14
  puff['action_id'], puff['action_frame'] = recovery, 3
  np.testing.assert_equal(tick(reset=np.array([0,0,0,0,1],bool)),
                          [count | INACTIVE, MOVE_CONNECTED, MOVE_CONNECTED, count, 0])
  np.testing.assert_equal(clock.elapsed, [153,0,0,1,0])
  # A stock boundary resets elapsed. A landed Rest can still be in recovery
  # when Fox respawns, while a missed Rest keeps counting after the boundary.
  np.testing.assert_equal(tick(lost=np.ones(5,bool)), [0] * 5)
  np.testing.assert_equal(tick(), [count, MOVE_CONNECTED, MOVE_CONNECTED, count, count])
  puff['action_id'] = 14
  np.testing.assert_equal(tick(), [ACTIONABLE] * 5)


def test_new_aerial_grab_and_sing_contact():
  fields = [(name, 'i4') for name in ('action_id', 'action_frame', 'present', 'hitlag', 'hitstun')]
  puff, fox = np.zeros((2, 4), fields)
  for player in (puff, fox):
    player['present'], player['action_id'] = 1, 14
  clock = InactivityClock(puff, fox, 0)
  empty = np.zeros(4, bool)
  def tick(outgoing=empty):
    return clock.advance(10, puff, fox, outgoing, empty, empty, empty)
  puff['action_id'], puff['action_frame'] = [66, 67, 212, 365], 5
  fox['action_id'] = [14, 14, 223, 297]
  np.testing.assert_equal(tick(np.array([1,1,0,0],bool)), [MOVE_CONNECTED] * 4)
  # A repeated fair is a fresh attack. Bair enters landing lag. Grab becomes
  # a throw. Sing changes between the air and ground variants.
  puff['action_id'], puff['action_frame'] = [66,72,221,366], 1
  count = ACTIONABLE | INACTIVE | MOVE_COUNTING
  np.testing.assert_equal(tick(), [count, MOVE_CONNECTED, MOVE_CONNECTED, MOVE_CONNECTED])
  puff['action_id'] = [66,67,212,14]
  np.testing.assert_equal(tick(), [count, count, count, ACTIONABLE | INACTIVE])


@pytest.mark.parametrize('puff_port', (1, 2))
@pytest.mark.parametrize('opponent', [1, 22, 18, 2])  # Fox, Falco, Marth, Captain Falcon
def test_rest_credit_follows_contact_and_expires_on_recovery(puff_port, opponent):
  player = [(k, 'i4') for k in ('source_player', 'char_id', 'stocks', 'percent', 'present',
                                'action_id', 'hitstun', 'hitlag', 'on_ground','pos_x','pos_y','invulnerable')]
  frame = np.zeros(4, [('slots', player, (2,))])
  slots = frame['slots']
  slots['source_player'][:] = (0, 1)
  slots['stocks'][:] = 4
  slots['present'][:] = 1
  slots['action_id'][:] = 14
  p, f = slots[:, puff_port-1], slots[:, 2-puff_port]
  p['char_id'], f['char_id'] = 15, opponent
  credit = np.zeros((4, 2), [(k, 'i4') for k in ('instance','attack_instance','source','landed')])
  attacker, victim = credit[:, puff_port-1], credit[:, 2-puff_port]
  reset = np.zeros(4, dtype=bool)
  f['percent'][0] = 12
  tr = RestTracker(frame, credit, puff_port, stage_edges=np.full(4,70.))
  p['action_id'][:] = 369
  attacker['attack_instance'][:] = 7
  attacker['landed'][:] = 21
  victim['instance'][:3] = 7
  victim['source'][:] = puff_port-1
  f['percent'][:3] = 28
  f['action_id'][:3] = 88
  f['hitstun'][:3] = 17
  tr.advance(frame, credit, reset)
  np.testing.assert_equal(tr.events, [ATTEMPT|HIT,ATTEMPT|HIT,ATTEMPT|HIT,ATTEMPT])
  # Offscreen percent can rise while the previous Rest is still recorded.
  f['percent'][0] += 1
  tr.advance(frame, credit, reset)
  assert not tr.events.any()
  # Lane 1 recovers. Lane 2 takes a subsequent aerial hit. Lane 3 simply falls.
  f['action_id'][1], f['hitstun'][1] = 14, 0
  p['action_id'][2], attacker['landed'][2] = 66, 14
  f['percent'][2], victim['instance'][2], attacker['attack_instance'][2] = 40, 8, 8
  tr.advance(frame, credit, reset)
  f['percent'][1] += 1
  tr.advance(frame, credit, reset)
  assert not tr.events.any()
  f['action_id'][:] = 1
  f['hitstun'][:] = 0
  f['stocks'][:] = 3
  p['stocks'][2] = 3
  tr.advance(frame, credit, reset)
  np.testing.assert_equal(tr.events, [REST_KO,UNATTRIBUTED,OTHER_KO|OWN_LOSS,UNATTRIBUTED])
  np.testing.assert_allclose(stock_rewards(tr.events,1.2),[1.2,0,-2.4,0])
  np.testing.assert_allclose(fox_stock_rewards(tr.events,1.2),[-1.2,-1.2,0,-1.2])
  assert tr.deaths == [[(REST_KO, 29.)], [(UNATTRIBUTED, 29.)],
                       [(OTHER_KO, 40.)], [(UNATTRIBUTED, 0.)]]
  # Terminal diagnostics handed to a queue must survive a lane reset.
  assert tr.rest_ko_pre_hit == [[12.], [], [], []]
  finished_pre_hit = tr.rest_ko_pre_hit[0]
  finished_deaths = tr.deaths[0]
  np.testing.assert_equal(tr.fouled,[False,False,True,False])
  tr.finish(0,puff_port)
  tr.finish(1,puff_port)  # Winning solely on an unattributed fall earns no match bonus.
  tr.finish(2,puff_port)  # Fouled win.
  tr.finish(3,3-puff_port)
  np.testing.assert_equal((tr.events & MATCH_WIN) != 0, [True,True,True,False])
  assert tr.events[0] & CLEAN_FINISH and tr.events[3] & MATCH_LOSS
  np.testing.assert_allclose(stock_rewards(tr.events,1.2,2.4,.06),[3.6,0,-2.4,-2.4])
  tr.advance(frame, credit, reset)
  assert not tr.events.any()
  reset[:] = True
  tr.advance(frame, credit, reset)
  assert not tr.events.any() and not tr.fouled.any() and not tr.rest_kos.any()
  assert finished_deaths == [(REST_KO, 29.)] and not any(tr.deaths)
  assert finished_pre_hit == [12.] and not any(tr.rest_ko_pre_hit)

  reset[:] = False
  f['action_id'][:] = 14
  p['action_id'][:] = 252
  tr.advance(frame,credit,reset)
  assert not tr.events.any()  # First recovery.
  p['action_id'][:] = [29,14,29,29]
  p['on_ground'][1] = 1
  tr.advance(frame,credit,reset)
  f['pos_x'][2] = 100
  f['invulnerable'][3] = 1
  p['action_id'][:] = 252
  tr.advance(frame,credit,reset)
  np.testing.assert_equal(tr.events,[LEDGE_REGRAB,0,0,0])
  np.testing.assert_allclose(stock_rewards(tr.events,1.2,2.4,.06),[-.06,0,0,0])
  assert not fox_stock_rewards(tr.events,1.2).any()


def test_throw_defense_overrides_one_poll_with_varied_inputs():
  from slippi_ai.sim_env.env import neutral_controllers
  n = 64
  p = np.zeros(n, [('action_id','i4'),('action_frame','i4'),('hitlag','i4')])
  f = p.copy()
  controller = neutral_controllers(n)
  defense = ThrowDefense(range(n))
  p['action_id'], f['action_id'] = 221, 241
  for frame in [1,2,4,5,5,6,8]:
    p['action_frame'] = frame
    sent = defense.sent.copy()
    result = defense.apply(controller,p,f)
    if frame==5 and not sent.any():
      x,y = result.main_stick
      radius = np.hypot(2*x-1,2*y-1)
      assert np.all((radius>=.35)&(radius<=1.)) and np.unique(x).size>32
      assert x.min()<.3 and x.max()>.7 and result.c_stick is controller.c_stick
    else:
      assert result is controller


def test_minimum_throw_di_on_controller_grid():
  from slippi_ai.sim_env.env import neutral_controllers
  n=512
  puff=np.zeros(n,[('action_id','i4'),('action_frame','i4'),('hitlag','i4')])
  fox=puff.copy()
  puff['action_id'],puff['action_frame'],fox['action_id']=221,5,241
  controller=neutral_controllers(n)
  defense=ThrowDefense(range(n),min_degrees=10)
  out=defense.apply(controller,puff,fox)
  x,y=[np.rint((a-.5)*160).astype(int) for a in out.main_stick]
  assert np.all(18*(x/80)**2>=10) and np.all(x*x+y*y<=80**2)
  assert x.min()==-80 and x.max()==80 and np.min(abs(x))==60
  assert len(set(zip(x,y)))>100 and np.any(y>0) and np.any(y<0)
  assert defense.apply(controller,puff,fox) is controller


@pytest.mark.parametrize('puff_role', [1, 2])
def test_mixed_physical_ports_attribute_throw_di_rest_and_game_to_puff(puff_role):
  fields = [(k,'i4') for k in ('source_player','char_id','stocks','percent','present','action_id','hitstun','hitlag')]
  frame = np.zeros(2,[('slots',fields,(2,))])
  puff, fox = frame['slots'][:,puff_role-1], frame['slots'][:,2-puff_role]
  lanes = np.arange(2)
  puff['source_player'], fox['source_player'] = lanes, 1-lanes
  puff['char_id'], fox['char_id'] = 15, 1
  puff['action_id'], fox['action_id'] = 221, 241
  frame['slots']['stocks'], frame['slots']['present'] = 4, 1
  credit = np.zeros((2,4),[(k,'i4') for k in ('source','instance','attack_instance','landed')])
  di = np.zeros((2,4),[(k,'f4') for k in ('valid','stick_x','stick_y','before_x','before_y','after_x','after_y')])
  di[lanes,1-lanes] = [(1,-1,0,0,1,-.3,1),(1,1,0,0,1,.3,1)]
  tracker = RestTracker(frame,credit,puff_role,di,role_ordered=True)
  reset = np.zeros(2,bool)
  fox['percent'], fox['action_id'] = 11, 88
  tracker.advance(frame,credit,reset)
  assert [lane[0][0] for lane in tracker.throws] == [-1.,1.]
  puff['action_id'] = 369
  fox['percent'], fox['hitstun'] = 40, 15
  credit['instance'][lanes,1-lanes], credit['source'][lanes,1-lanes] = 9, lanes
  credit['attack_instance'][lanes,lanes], credit['landed'][lanes,lanes] = 9, 21
  tracker.advance(frame,credit,reset)
  np.testing.assert_equal(tracker.events,[ATTEMPT|HIT]*2)
  assert all(lane[0][3] for lane in tracker.throws)
  fox['action_id'], fox['stocks'] = 1, 3
  tracker.advance(frame,credit,reset)
  np.testing.assert_equal(tracker.events,[REST_KO]*2)
  tracker.finish(0,1)
  tracker.finish(1,1)
  np.testing.assert_equal(tracker.events,[REST_KO|MATCH_WIN|CLEAN_FINISH,REST_KO|MATCH_LOSS])

def test_all_wins_and_rest_stock_share():
  fox_events = np.array([OWN_LOSS | MATCH_LOSS, REST_KO | MATCH_WIN,
                         OTHER_KO | MATCH_DRAW, UNATTRIBUTED], np.uint16)
  np.testing.assert_allclose(fox_stock_rewards(fox_events, 1.2, 4.8), [6., -6., -1.2, -1.2])
  events = np.array([REST_KO|CLEAN_FINISH|MATCH_WIN, OTHER_KO|MATCH_WIN,
                     UNATTRIBUTED, OWN_LOSS|MATCH_LOSS, REST_KO|OWN_LOSS, 0], np.uint16)
  rewards = stock_rewards(events, 1.2, 4.8, rest_target=.75, rest_weight=2.)
  np.testing.assert_allclose(rewards, [6.5,4.5,-.3,-6.,.5,0.], atol=1e-6)
  counts = dict(rest_kos=3, other_kos=0, unattributed=1)
  assert next_rest_weight(1., .75, counts, 3600) == 1.
  counts['unattributed'] += 1
  assert next_rest_weight(1., .75, counts, 3600) > 1.
  assert next_rest_weight(1., .75, counts, 3600, cap=1.) == 1.
  assert .5 < next_rest_weight(.5, .75, counts, 3600, cap=1.) < 1.
  counts['rest_kos'] = 8
  assert next_rest_weight(1., .75, counts, 3600) < 1.


def test_four_rest_bonus_withholds_credit_for_other_finishes():
  events = np.array([MATCH_WIN | CLEAN_FINISH, MATCH_WIN | CLEAN_FINISH | FOUR_REST_WIN,
                     MATCH_WIN, MATCH_LOSS], dtype=np.uint16)
  np.testing.assert_allclose(stock_rewards(events, 1.2, 2.4, require_four_rest=True),
                             [0, 2.4, 0, -2.4])


@pytest.mark.parametrize('port', [1, 2])
def test_rest_diagnostics_separate_hit_and_whiff_punishes(port):
  fields = ['source_player', 'char_id', 'stocks', 'percent', 'present', 'action_id', 'hitstun', 'hitlag']
  frame = np.zeros(2, [('slots', [(key, 'i4') for key in fields], (2,))])
  slots = frame['slots']
  slots['source_player'] = [0, 1]
  slots['stocks'], slots['action_id'], slots['present'] = 4, 14, 1
  p, f = slots[:,port-1], slots[:,2-port]
  p['char_id'] = 15
  credit = np.zeros((2, 2), [(key, 'i4') for key in ('source','instance','attack_instance','landed')])
  pc, fc = credit[:,port-1], credit[:,2-port]
  reset = np.zeros(2, bool)
  tracker = RestTracker(frame, credit, port, diagnostics=True)
  p['action_id'] = 369
  f['percent'][0], f['hitstun'][0] = 28, 10
  pc['attack_instance'][0], pc['landed'][0] = 7, 21
  fc['source'][0], fc['instance'][0] = port-1, 7
  tracker.advance(frame, credit, reset)
  # Only the first Rest connected. Both opponents hit Puff during wake-up.
  pc['source'], pc['instance'] = 2-port, 8
  fc['attack_instance'], fc['landed'] = 8, 11
  p['action_id'], p['percent'], p['hitstun'] = 88, 20, 9
  tracker.advance(frame, credit, reset)
  p['action_id'][1], p['hitstun'][1] = 14, 0   # Puff regains control in lane 1.
  tracker.advance(frame, credit, reset)
  p['action_id'], p['stocks'] = 1, 3
  tracker.advance(frame, credit, reset)
  diag = tracker.diagnostics
  assert diag.result(0) == dict(attempts=1, hits=1, punished_hits=1, punished_whiffs=0, puff_deaths=[(11,True)])
  assert diag.result(1) == dict(attempts=1, hits=0, punished_hits=0, punished_whiffs=1, puff_deaths=[(0,False)])
  finished = diag.result(0)
  tracker.advance(frame, credit, ~reset)
  assert diag.result(0)['attempts'] == 0 and diag.result(0)['puff_deaths'] == []
  assert finished['puff_deaths'] == [(11,True)]


def test_safe_rest_bonus_requires_the_same_rest_to_ko_and_recover_safely():
  from slippi_ai.sim_env.rest_reward import SAFE_REST_KO, SafeRestFinish
  # KO first, wake first, interrupted by damage, grabbed at exit, trade, no KO,
  # game ends during Rest, episode reset before wake, repeated wake notification.
  n = 8
  tracker = SafeRestFinish(n)
  events = np.zeros(n, np.uint32)
  off, on = np.zeros(n, bool), np.ones(n, bool)
  idle = np.full(n, 14)
  assert not tracker.advance(on, events, off, on, off, idle, off).any()
  events[[0, 2, 3, 4, 6, 7]] = REST_KO
  events[4] |= OWN_LOSS
  resting = on.copy()
  resting[1] = False
  assert not tracker.advance(off, events, on, resting, off, idle, off).any()
  events[:] = 0
  events[1] = REST_KO
  incoming = off.copy()
  incoming[2] = True
  action = idle.copy()
  action[3] = 223
  reset = off.copy()
  reset[7] = True
  still_resting = off.copy()
  still_resting[6] = True
  complete = tracker.advance(off, events, resting, still_resting, incoming, action, reset)
  np.testing.assert_equal(complete, [1,1,0,0,0,0,0,0])
  assert tracker.finish(6) and not tracker.finish(6)
  assert not tracker.advance(off, events, on, off, off, idle, off).any()
  # The direct Rest reward and the later safe-wake bonus each pay exactly once.
  recorded = np.array([REST_KO, SAFE_REST_KO, REST_KO | SAFE_REST_KO,
                       OTHER_KO, REST_KO | OWN_LOSS], np.uint32)
  np.testing.assert_allclose(stock_rewards(recorded, 1.2, safe_ko_bonus=.18),
                             [1.2, .18, 1.38, -1.2, 0.])
