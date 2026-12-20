"""Direct Rest finish attribution for singles, kept outside the policy inputs."""
import math
import numpy as np


ATTEMPT, HIT, REST_KO, OTHER_KO, UNATTRIBUTED, OWN_LOSS = (1, 2, 4, 8, 16, 32)
CLEAN_FINISH, MATCH_LOSS, LEDGE_REGRAB = 64, 128, 256
ACTIONABLE, INACTIVE = 512, 1024
MOVE_COUNTING, MOVE_CONNECTED = 2048, 4096
MATCH_WIN = 8192
MATCH_DRAW = 16384
FOUR_REST_WIN = 32768
SAFE_REST_KO = 65536
EVENTS = {'attempts': ATTEMPT, 'hits': HIT, 'rest_kos': REST_KO, 'other_kos': OTHER_KO,
          'unattributed': UNATTRIBUTED, 'own_losses': OWN_LOSS, 'clean_finishes': CLEAN_FINISH,
          'match_wins': MATCH_WIN, 'four_rest_wins': FOUR_REST_WIN, 'match_losses': MATCH_LOSS, 'regrabs': LEDGE_REGRAB,
          'actionable_frames': ACTIONABLE, 'inactive_frames': INACTIVE,
          'move_counting_frames': MOVE_COUNTING, 'move_connected_frames': MOVE_CONNECTED}


def stock_rewards(events, stock_value, match_value=0., regrab_cost=0., inactivity_cost_per_second=0.,
                  *, rest_target=0., rest_weight=0., require_four_rest=False, safe_ko_bonus=0.):
  rest = ((events & REST_KO) != 0).astype(np.float32)
  if rest_target:
    fox_losses = ((events & (REST_KO | OTHER_KO | UNATTRIBUTED)) != 0).astype(np.float32)
    stocks = fox_losses - ((events & OWN_LOSS) != 0)
    incentive = np.float32(rest_weight) * (rest - np.float32(rest_target) * fox_losses)
    win_bit = MATCH_WIN
  else:
    stocks = rest - ((events & OTHER_KO) != 0) - ((events & OWN_LOSS) != 0)
    incentive = 0.
    win_bit = FOUR_REST_WIN if require_four_rest else CLEAN_FINISH
  matches = ((events & win_bit) != 0).astype(np.float32) - ((events & MATCH_LOSS) != 0)
  rewards = stock_value * stocks + match_value * matches + incentive - np.float32(regrab_cost) * ((events & LEDGE_REGRAB) != 0)
  if safe_ko_bonus:
    rewards += np.float32(safe_ko_bonus) * ((events & SAFE_REST_KO) != 0)
  if inactivity_cost_per_second:
    rewards -= np.float32(inactivity_cost_per_second / 60) * ((events & INACTIVE) != 0)
  return rewards


def percent_shaping(puff_percent, fox_percent, events, resets, scale, discount):
  """Discounted change in capped damage advantage, from the learner's perspective."""
  def capped(percent):
    return np.minimum(percent, 120).astype(np.float32)

  potential = np.float32(scale) * (capped(fox_percent) - capped(puff_percent))
  terminal = (events & (MATCH_WIN | MATCH_LOSS | MATCH_DRAW)) != 0
  after = np.where(terminal, 0., potential[1:])
  return np.where(resets[1:], 0., np.float32(discount) * after - potential[:-1])


def next_rest_weight(weight, target, counts, frames, *, cap=5.):
  # Integrate the stock deficit per simulated minute. Counting every stock
  # gives short, high-KO games their proper weight in the population ratio.
  rest = counts['rest_kos']
  all_losses = rest + counts['other_kos'] + counts['unattributed']
  deficit = target * all_losses - rest
  return float(np.clip(weight + .04 * deficit * 3600 / frames, 0., cap))


# Native motion states for Puff/Fox singles. Distinct moves have distinct
# identities, including repeated uses of the same aerial. Ground/air special
# variants and aerial landing lag belong to the move that produced them.
_PUFF_MOVE = np.zeros(65536, np.uint16)
_PUFF_MOVE[44:70] = np.arange(44, 70)       # jabs, tilts, smashes, aerials
_PUFF_MOVE[70:75] = np.arange(65, 70)       # LandingAirN/F/B/Hi/Lw
_PUFF_MOVE[[187, 195, 256, 257]] = [187, 195, 256, 257]  # get-up / ledge attacks
_PUFF_MOVE[212:223] = 212                  # grab, hold, pummel, release, throw
_PUFF_MOVE[346:363] = 346                  # Rollout
_PUFF_MOVE[363:365] = 363                  # Pound
_PUFF_MOVE[365:369] = 365                  # Sing
_PUFF_MOVE[369:373] = 369                  # Rest

_FORCED_PUFF_STATE = np.zeros(65536, bool)
_FORCED_PUFF_STATE[75:92] = True            # damage reactions
_FORCED_PUFF_STATE[[181, 183, 185, 191, 193, 252]] = True  # shieldstun, knockdown impacts, cliff catch
_FORCED_PUFF_STATE[199:212] = True           # tech and shield-break recovery
_FORCED_PUFF_STATE[223:233] = True           # held by the opponent
_FORCED_PUFF_STATE[237:244] = True           # rebound and thrown
_FORCED_PUFF_STATE[247:251] = True           # wall/ceiling collision


class InactivityClock:
  def __init__(self, puff, fox, grace):
    if grace < 0:
      raise ValueError('Inactivity grace must be nonnegative')
    self.grace = grace
    self.elapsed = np.zeros(len(puff), np.int32)
    self.move = _PUFF_MOVE[puff['action_id']]
    self.connected = np.zeros(len(puff), bool)
    self.previous = [self._sample(player) for player in (puff, fox)]

  @staticmethod
  def _sample(player):
    return player[['action_id', 'action_frame', 'hitlag']].copy()

  @staticmethod
  def _blocked_or_grabbed(player, previous):
    action, was = player['action_id'], previous['action_id']
    fresh_hitlag = player['hitlag'] > previous['hitlag']
    shield = (action == 181) & ((was != 181) | fresh_hitlag |
                                 (player['action_frame'] < previous['action_frame']))
    powershield = (action == 182) & fresh_hitlag
    grab = (action >= 223) & (action <= 228) & ((was < 223) | (was > 228))
    return shield | powershield | grab

  def advance(self, frame_id, puff, fox, outgoing, incoming, stock_lost, reset):
    prev_p, prev_f = self.previous
    outgoing = outgoing | self._blocked_or_grabbed(fox, prev_f)
    incoming = incoming | self._blocked_or_grabbed(puff, prev_p)
    action = puff['action_id']
    move = _PUFF_MOVE[action]
    # Sing can put Fox to sleep without producing a damage credit.
    sleeping = (fox['action_id'] >= 297) & (fox['action_id'] <= 299)
    was_sleeping = (prev_f['action_id'] >= 297) & (prev_f['action_id'] <= 299)
    outgoing |= (move == 365) & sleeping & ~was_sleeping
    # An autocancel can use the common Landing state. Carry a connected move
    # through that landing, but a new attack always starts with a fresh latch.
    landing = (action == 42) | (action == 43)
    move = np.where(landing, self.move, move)
    same_action = action == prev_p['action_id']
    repeated = same_action & (puff['action_frame'] < prev_p['action_frame'])
    # CatchWait and Rollout have looping phases within one move.
    repeated &= (action != 216) & (move != 346)
    new_grab = ((action == 212) | (action == 214)) & ~same_action
    was_landing = ((prev_p['action_id'] == 42) | (prev_p['action_id'] == 43) |
                   ((prev_p['action_id'] >= 70) & (prev_p['action_id'] <= 74)))
    attacking_after_landing = was_landing & ~landing & ((action < 70) | (action > 74))
    self.connected &= (move == self.move) & ~repeated & ~new_grab & ~attacking_after_landing
    self.connected |= (move != 0) & outgoing
    self.connected[reset] = False
    self.move = move
    live = (frame_id >= 0) & (puff['present'] != 0) & (fox['present'] != 0)
    for player_action in (action, fox['action_id']):
      live &= (player_action > 13) & ((player_action < 322) | (player_action > 324))
    restart = stock_lost | reset
    running = (live & ~restart & ~outgoing & ~incoming & ~self.connected & ~_FORCED_PUFF_STATE[action] &
               (puff['hitstun'] == 0) & (puff['hitlag'] == 0))
    self.elapsed += running
    self.elapsed[outgoing | incoming | restart] = 0
    charged = running & (self.elapsed > self.grace)
    for previous, player in zip(self.previous, (puff, fox)):
      for name in previous.dtype.names:
        previous[name] = player[name]
    return (running.astype(np.uint16) * ACTIONABLE | charged.astype(np.uint16) * INACTIVE |
            (running & (move != 0)).astype(np.uint16) * MOVE_COUNTING |
            (live & ~restart & self.connected).astype(np.uint16) * MOVE_CONNECTED)


def fox_stock_rewards(events, stock_value, match_value=0.):
  stock_diff = (((events & OWN_LOSS) != 0).astype(np.float32)
                - ((events & (REST_KO | OTHER_KO | UNATTRIBUTED)) != 0))
  match_diff = ((events & MATCH_LOSS) != 0).astype(np.float32) - ((events & MATCH_WIN) != 0)
  return stock_value * stock_diff + match_value * match_diff


class ThrowDefense:
  """Set one physical input for Puff's up-throw of Fox; leave every other frame alone."""
  def __init__(self, seeds, *, hard_horizontal=False, min_degrees=0.):
    if not 0 <= min_degrees <= 18:
      raise ValueError('Throw DI must lie between 0 and 18 degrees')
    self.rngs = [np.random.default_rng([int(seed), 419197]) for seed in seeds]
    self.sent = np.zeros(len(seeds), bool)
    self.hard_horizontal = hard_horizontal
    self.min_degrees = min_degrees

  def apply(self, controller, puff, fox):
    thrown = (puff['action_id'] == 221) & (fox['action_id'] == 241)
    self.sent[~thrown] = False
    # For either port the release crosses animation frame 7 and uses the
    # preceding pad poll. Published frame 5 precedes that single pad write.
    fire = thrown & ~self.sent & (puff['action_frame'] == 5) & (puff['hitlag'] == 0)
    if not np.any(fire):
      return controller
    x = np.array(controller.main_stick.x, copy=True)
    y = np.array(controller.main_stick.y, copy=True)
    for lane in np.flatnonzero(fire):
      rng = self.rngs[lane]
      side = 1 if rng.integers(2) else -1
      if self.hard_horizontal:
        x[lane], y[lane] = (1. if side == 1 else 0.), .5
        continue
      if self.min_degrees:
        # Puff throws vertically. Melee rotates launch by 18 * (raw_x/80)^2
        # degrees. Round the lower bound up on the actual controller grid.
        floor = math.ceil(80 * math.sqrt(self.min_degrees / 18))
        angle = rng.uniform(self.min_degrees, 18.)
        raw_x = max(floor, round(80 * math.sqrt(angle / 18)))
        # Preserve varied tilts within the old 25-degree cone and pad radius.
        limit_y = min(int(raw_x * math.tan(math.radians(25))), math.isqrt(80**2 - raw_x**2))
        raw_y = rng.integers(-limit_y, limit_y+1)
        x[lane], y[lane] = .5 + side*raw_x/160, .5 + raw_y/160
        continue
      radius = rng.uniform(.35, 1.)
      tilt = math.radians(rng.uniform(-25., 25.))
      x[lane] = .5 + .5 * side * radius * math.cos(tilt)
      y[lane] = .5 + .5 * radius * math.sin(tilt)
    self.sent[fire] = True
    stick = controller.main_stick._replace(x=x, y=y)
    return controller._replace(main_stick=stick)


class SafeRestFinish:
  """Credit a direct Rest KO once both the KO and an uninterrupted wake-up occur."""
  def __init__(self, lanes):
    self.pending = np.zeros(lanes, bool)
    self.woke = np.zeros(lanes, bool)
    self.ko = np.zeros(lanes, bool)
    self.count = np.zeros(lanes, np.int32)

  def advance(self, hit, events, was_resting, resting, incoming, action, reset):
    self.pending |= hit
    self.woke[hit] = False
    self.ko[hit] = False
    # A grab, damage reaction or stock loss can interrupt Rest on its exit frame.
    interrupted = was_resting & (incoming | _FORCED_PUFF_STATE[action])
    self.pending &= ~(reset | interrupted | ((events & OWN_LOSS) != 0))
    self.woke |= was_resting & ~resting
    self.ko |= (events & REST_KO) != 0
    complete = self.pending & self.woke & self.ko
    self.pending[complete] = False
    self.count[reset] = 0
    self.count += complete
    return complete

  def finish(self, lane):
    # A game-ending KO can end the match before Puff has to wake up.
    complete = self.pending[lane] and self.ko[lane]
    self.pending[lane] = False
    self.count[lane] += int(complete)
    return complete


class RestDiagnostics:
  """Per-game attack and punish observations, enabled for diagnostic panels."""
  def __init__(self, puff):
    n = len(puff)
    self.attempts = np.zeros(n, np.int32)
    self.hits = np.zeros(n, np.int32)
    self.punished_whiffs = np.zeros(n, np.int32)
    self.punished_hits = np.zeros(n, np.int32)
    self.already_punished = np.zeros(n, bool)
    self.previous_hitlag = puff['hitlag'].copy()
    self.previous_instance = np.zeros(n, np.uint16)
    self.move = np.zeros(n, np.int16)
    self.punish = np.zeros(n, bool)
    self.deaths = [[] for _ in range(n)]

  def advance(self, tracker, puff, opponent, puff_credit, opponent_credit,
              attempted, hit, lost, reset):
    action = puff['action_id']
    death = (action <= 10) | (puff['present'] == 0)
    knockback = ((puff['hitstun'] > 0) | (puff['hitlag'] > 0) |
                 ((action >= 75) & (action <= 91)) | (action == 38))
    fresh = ((puff_credit['instance'] != self.previous_instance) |
             (puff['hitlag'] > self.previous_hitlag))
    incoming = ((puff_credit['source'] == tracker.fox_source) & fresh &
                (puff_credit['instance'] != 0) & (puff['percent'] > tracker.puff_percent))
    self.already_punished[attempted] = False
    punish = incoming & tracker.resting & ~self.already_punished
    self.already_punished |= punish
    self.attempts += attempted
    self.hits += hit
    self.punished_whiffs += punish & ~tracker.rest_connected
    self.punished_hits += punish & tracker.rest_connected
    self.move[~(knockback | death) | incoming] = 0
    self.punish[~(knockback | death) | incoming] = False
    # Melee's landed move is reliable here only for a matching attack instance.
    matched = incoming & (puff_credit['instance'] == opponent_credit['attack_instance'])
    self.move[matched] = opponent_credit['landed'][matched]
    self.punish[incoming] = punish[incoming]
    for i in np.flatnonzero(lost & ~reset):
      self.deaths[i].append((int(self.move[i]), bool(self.punish[i])))
    self.move[reset | lost] = 0
    self.punish[reset | lost] = False
    for arr in (self.attempts, self.hits, self.punished_whiffs, self.punished_hits, self.already_punished):
      arr[reset] = 0
    for i in np.flatnonzero(reset):
      self.deaths[i] = []
    self.previous_hitlag[:] = puff['hitlag']
    self.previous_instance[:] = puff_credit['instance']

  def result(self, i):
    return dict(attempts=int(self.attempts[i]), hits=int(self.hits[i]),
                punished_whiffs=int(self.punished_whiffs[i]), punished_hits=int(self.punished_hits[i]),
                puff_deaths=self.deaths[i])


class RestTracker:
  def __init__(self, frame, credit, port, throw_di=None, stage_edges=None, inactivity_grace=None,
               role_ordered=False, diagnostics=False, safe_ko=False):
    # With random ports, viewpoint follows role 1, so observations are in
    # stable role order. Native hit credit and DI are always physical.
    self.role_ordered = role_ordered
    self._lanes = np.arange(len(frame)) if role_ordered else slice(None)
    order = [0, 1] if role_ordered else frame['slots']['source_player'][0].tolist()
    self.puff = order.index(port-1)
    self.fox = order.index(2-port)
    self.port = port-1
    p, f = self.players(frame)
    if not np.all(p['char_id'] == 15):
      raise ValueError('Rest scoring requires a Jigglypuff learner')
    self.cause = np.zeros(len(frame), np.uint8)
    self.events = np.zeros(len(frame), np.uint32)
    self.safe_finish = SafeRestFinish(len(frame)) if safe_ko else None
    self.stage_edges = stage_edges
    self.ledge_chain = np.zeros(len(frame), bool)
    self.fouled = np.zeros(len(frame), bool)
    self.rest_connected = np.zeros(len(frame), bool)
    self.rest_kos = np.zeros(len(frame), np.int16)
    self.throw_di = throw_di
    self.follow_frames = np.zeros(len(frame), np.int16)
    self.throws = [[] for _ in frame]
    self.deaths = [[] for _ in frame]
    self.rest_hit_percent = np.zeros(len(frame), np.float32)
    self.rest_ko_pre_hit = [[] for _ in frame]
    self.live_percent = f['percent'].copy()
    self.inactivity = None if inactivity_grace is None else InactivityClock(p, f, inactivity_grace)
    attacker, victim = self._credits(p, credit)
    self.puff_victim_instance = attacker['instance'].copy()
    self.diagnostics = RestDiagnostics(p) if diagnostics else None
    self.remember(p, f, attacker, victim)

  def players(self, frame):
    return frame['slots'][:, self.puff], frame['slots'][:, self.fox]

  def _credits(self, puff, credit):
    self.puff_source = puff['source_player'] if self.role_ordered else self.port
    self.fox_source = 1 - self.puff_source
    return credit[self._lanes, self.puff_source], credit[self._lanes, self.fox_source]

  def physical_port(self, lane):
    return 1 + (int(self.puff_source[lane]) if self.role_ordered else self.port)

  def remember(self, p, f, attacker, victim):
    self.prev_p = p['stocks'].copy()
    self.prev_f = f['stocks'].copy()
    self.percent = f['percent'].copy()
    self.hitlag = f['hitlag'].copy()
    self.instance = victim['instance'].copy()
    self.attacker_instance = attacker['attack_instance'].copy()
    self.resting = (p['action_id'] >= 369) & (p['action_id'] <= 372)
    self.being_thrown_up = (p['action_id'] == 221) & (f['action_id'] == 241)
    self.puff_action = p['action_id'].copy()
    self.puff_percent = p['percent'].copy()
    if self.safe_finish is not None:
      self.puff_hitlag = p['hitlag'].copy()

  def finish(self, lane, winner):
    port = self.physical_port(lane)
    if winner == port:
      self.events[lane] |= MATCH_WIN
      if self.safe_finish is not None and self.safe_finish.finish(lane):
        self.events[lane] |= SAFE_REST_KO
      if self.rest_kos[lane] == 4 and not self.fouled[lane]:
        self.events[lane] |= FOUR_REST_WIN
      if self.rest_kos[lane] and not self.fouled[lane]:
        self.events[lane] |= CLEAN_FINISH
    elif winner == 3-port:
      self.events[lane] |= MATCH_LOSS
    else:
      self.events[lane] |= MATCH_DRAW

  def advance(self, frame, credit, reset):
    p, f = self.players(frame)
    attacker, victim = self._credits(p, credit)
    resting = (p['action_id'] >= 369) & (p['action_id'] <= 372)
    entered_rest = resting & ~self.resting
    self.rest_connected[entered_rest | reset] = False
    action = f['action_id']
    death = (action <= 10) | (f['present'] == 0)
    knockback = (f['hitstun'] > 0) | (f['hitlag'] > 0) | ((action >= 75) & (action <= 91)) | (action == 38)
    new_instance = (victim['instance'] != self.instance) & (victim['instance'] != 0)
    damage = f['percent'] > self.percent
    # A victim can take offscreen percent while the previous move is still
    # recorded. A distinct move instance or fresh hitlag identifies a hit.
    contact = ((new_instance & (damage | knockback | death)) |
               (damage & (f['hitlag'] > self.hitlag)))
    from_puff = contact & (victim['source'] == self.puff_source)
    # Move 21 is down-special. Confirm a fresh hit on Fox, its source, and
    # Puff's landed move. Never award a KO merely for pressing down-B.
    instance_matches = ((victim['instance'] == attacker['attack_instance']) |
                        (victim['instance'] == self.attacker_instance))
    rest_move = instance_matches & (attacker['landed'] == 21) & (resting | self.resting)
    # Rest has a single hit. Ignore later notifications for that same contact.
    contact &= ~(rest_move & (~new_instance | self.rest_connected) & from_puff)
    from_puff &= contact
    rest = from_puff & rest_move & new_instance
    self.rest_connected |= rest
    self.cause[~(knockback | death) | contact] = 0
    self.cause[from_puff] = OTHER_KO
    self.cause[rest] = REST_KO
    self.rest_hit_percent[rest] = self.percent[rest]
    lost = f['stocks'] < self.prev_f
    puff_lost = p['stocks'] < self.prev_p
    self.events[:] = entered_rest.astype(np.uint8) * ATTEMPT
    self.events |= rest.astype(np.uint8) * HIT
    self.events |= np.where(lost, np.where(self.cause, self.cause, UNATTRIBUTED), 0).astype(np.uint8)
    self.events |= puff_lost.astype(np.uint8) * OWN_LOSS
    if self.diagnostics is not None:
      self.diagnostics.advance(self, p, f, attacker, victim, entered_rest, rest, puff_lost, reset)
    if self.inactivity is not None or self.safe_finish is not None:
      # A credited incoming hit, including Fox's zero-hitlag laser. Ignore
      # offscreen percent ticks carrying an old source and instance.
      prev_lag = self.puff_hitlag if self.safe_finish is not None else self.inactivity.previous[0]['hitlag']
      incoming = ((attacker['source'] == self.fox_source) & (attacker['instance'] != 0) &
                  ((attacker['instance'] != self.puff_victim_instance) |
                   (p['hitlag'] > prev_lag)) &
                  ((p['percent'] > self.puff_percent) | (p['hitstun'] > 0) | (p['hitlag'] > 0)))
      self.puff_victim_instance[:] = attacker['instance']
      if self.safe_finish is not None:
        safe = self.safe_finish.advance(rest, self.events, self.resting, resting, incoming, p['action_id'], reset)
        self.events[safe] |= SAFE_REST_KO
    if self.inactivity is not None:
      self.events |= self.inactivity.advance(frame['frame_id'], p, f, from_puff, incoming,
                                             lost | puff_lost, reset)
    if self.stage_edges is not None:
      action_p = p['action_id']
      grounded = (p['on_ground'] != 0) & (np.abs(p['pos_x']) <= self.stage_edges)
      self.ledge_chain[(grounded & ((action_p < 252) | (action_p > 263))) |
                       (p['percent'] > self.puff_percent) | lost | puff_lost | reset] = False
      caught = (action_p == 252) & (self.puff_action != 252)
      fox_onstage = ((np.abs(f['pos_x']) <= self.stage_edges) &
                     ((f['pos_y'] >= 0) | (f['on_ground'] != 0)))
      regrab = caught & self.ledge_chain & fox_onstage & (f['invulnerable'] == 0) & ~death
      self.events |= regrab.astype(np.uint16) * LEDGE_REGRAB
      self.ledge_chain[caught & ~reset] = True
    self.events[reset] = 0
    # Sample percent before death/respawn clears it; include damage applied on
    # the same frame as a blast-zone crossing.
    self.live_percent = np.where(death, np.maximum(self.live_percent, f['percent']), f['percent'])
    for i in np.flatnonzero(lost & ~reset):
      if self.events[i] & REST_KO:
        self.rest_ko_pre_hit[i].append(float(self.rest_hit_percent[i]))
      self.deaths[i].append((int(self.events[i] & (REST_KO|OTHER_KO|UNATTRIBUTED)),
                             float(self.live_percent[i])))

    # Count releases (ThrowHi/ThrownHi), then check whether the next hit on
    # Fox is Rest within 60 frames. An intervening hit, stock, or grab ends it.
    for i in np.flatnonzero(rest & (self.follow_frames > 0) & ~reset):
      self.throws[i][-1][3] = True
    np.maximum(self.follow_frames - 1, 0, out=self.follow_frames)
    self.follow_frames[contact | lost | puff_lost | reset | ((action >= 223) & (action <= 232))] = 0
    released = self.being_thrown_up & (action != 241) & (p['action_id'] == 221) & damage & ~reset
    for i in np.flatnonzero(released):
      sample = [None, None, None, False]
      if self.throw_di is not None:
        record = self.throw_di[i, 2-self.physical_port(i)]
        if record['valid']:
          x, y, ax, ay, bx, by = (float(record[k]) for k in
              ('stick_x','stick_y','before_x','before_y','after_x','after_y'))
          if (ax or ay) and (bx or by):
            sample[:3] = [x, y, math.degrees(math.atan2(ax*by-ay*bx, ax*bx+ay*by))]
      self.throws[i].append(sample)
      self.follow_frames[i] = 60
    for i in np.flatnonzero(reset):
      self.throws[i] = []
      self.deaths[i] = []
      self.rest_ko_pre_hit[i] = []
    self.live_percent[reset] = f['percent'][reset]
    self.cause[lost | reset] = 0
    self.fouled[reset] = False
    self.rest_kos[reset] = 0
    self.fouled |= (self.events & OTHER_KO) != 0
    self.rest_kos += (self.events & REST_KO) != 0
    self.remember(p, f, attacker, victim)
