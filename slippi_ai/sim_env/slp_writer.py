"""Write Slippi (.slp) replays from melee-sim-light frames.

Pre-frame events use the native fighter recording hook. Post-frame and stage
events use the simulator's observations after the same frame. The writer uses
the event layout and payload sizes of Slippi Dolphin 3.18.0.
"""

import datetime
import os
import struct
import typing as tp

import numpy as np

SLIPPI_VERSION = (3, 18, 0)

# Event command bytes.
MESSAGE_SPLITTER = 0x10
EVENT_PAYLOADS = 0x35
GAME_START = 0x36
PRE_FRAME = 0x37
POST_FRAME = 0x38
GAME_END = 0x39
FRAME_START = 0x3A
ITEM_UPDATE = 0x3B
FRAME_BOOKEND = 0x3C
GECKO_LIST = 0x3D
FOD_PLATFORMS = 0x3F
WHISPY_INFO = 0x40
STADIUM_INFO = 0x41
DREAM_LAND_STAGE_ID = 28
FOD_STAGE_ID = 2  # Slippi's external stage ID.
STADIUM_STAGE_ID = 3
FINAL_DESTINATION_STAGE_ID = 32

# The standard Slippi 3.18 list contains a branch past the Stadium controller
# at 801D4578, in addition to the normal terrain preloader. Omit only that
# specific Gecko block, preserving UCF, the preloader and all other codes.
_FREEZE_STADIUM = bytes.fromhex(
    'c21d457800000003ffe008903d80801d618c4fd87d8903a64e8004204bb72b30')

# The gecko code list recorded by Slippi netplay (3.18) on a real game. Slippi
# playback applies the codes listed in the replay; a replay without this event
# gets Dolphin's built-in *legacy* code list, which has an older UCF and
# changes dash-back-out-of-crouch and shield-drop behaviour. melee-sim-light
# models the current Slippi set, so the replay must carry it.
SPLITTER_DATA_SIZE = 512

# Payload sizes (excluding the command byte) as written by Slippi 3.18.0.
PAYLOAD_SIZES = {
    MESSAGE_SPLITTER: SPLITTER_DATA_SIZE + 4,
    GAME_START: 760,
    PRE_FRAME: 66,
    POST_FRAME: 84,
    GAME_END: 6,
    FRAME_START: 12,
    ITEM_UPDATE: 44,
    FRAME_BOOKEND: 8,
    FOD_PLATFORMS: 9,
}

# Slippi external (CSS) character ids, keyed by libmelee/internal id.
INTERNAL_TO_EXTERNAL_CHARACTER = {
    0: 8,    # Mario
    1: 2,    # Fox
    2: 0,    # Captain Falcon
    3: 1,    # Donkey Kong
    4: 4,    # Kirby
    5: 5,    # Bowser
    6: 6,    # Link
    7: 19,   # Sheik
    8: 11,   # Ness
    9: 12,   # Peach
    10: 14,  # Popo (Ice Climbers)
    11: 14,  # Nana
    12: 13,  # Pikachu
    13: 16,  # Samus
    14: 17,  # Yoshi
    15: 15,  # Jigglypuff
    16: 10,  # Mewtwo
    17: 7,   # Luigi
    18: 9,   # Marth
    19: 18,  # Zelda
    20: 21,  # Young Link
    21: 22,  # Dr. Mario
    22: 20,  # Falco
    23: 24,  # Pichu
    24: 3,   # Mr. Game & Watch
    25: 25,  # Ganondorf
    26: 23,  # Roy
}

# Game End methods.
END_TIME = 1
END_GAME = 2
END_RESOLVED = 3
END_NO_CONTEST = 7

# A Game Start block recorded by Slippi Dolphin 3.18.0 for a 4-stock, 8-minute
# VS-mode singles game with UCF, with every per-player identity field (names,
# connect codes, Slippi UIDs, match id) zeroed. We patch stage, characters,
# costumes, spawn points, names, and the random seed into it.
_GAME_START_TEMPLATE = bytes.fromhex('36031200003201864cc3000000000100ffff6e0020000001e0000000000000000000000000ffffffffffffffff000000003f8000003f8000003f80000000000000000000000000000000000000000000000000000000000000000000000000000000000000130004000000000009007800c000040100000000000000003f8000003f8000003f800000160004010001000009017800c000040100000000000000003f8000003f8000003f8000001503040000ff000009007800c000040100000000000000003f8000003f8000003f8000001503040000ff000009007800c000040100000000000000003f8000003f8000003f8000002103040000ff0000090078004000040000000000000000003f8000003f8000003f8000002103040000ff0000090078004000040000000000000000003f8000003f8000003f800000000000000000000100000001000000010000000100000001000000010000000100000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000020200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000')

_PLAYER_BLOCK = 0x65     # 0x5 (game info block) + 0x60
_PLAYER_STRIDE = 0x24
_RANDOM_SEED = 0x13D
_DISPLAY_NAMES = 0x1A5
_DISPLAY_NAME_LEN = 0x1F
_GAME_TIMER = 0x15


class PlayerSpec(tp.NamedTuple):
  internal_character: int
  costume: int = 0
  display_name: str = ''
  stocks: int = 4


def _ubj_str(s: str) -> bytes:
  data = s.encode('utf-8')
  if len(data) < 256:
    return b'SU' + bytes([len(data)]) + data
  return b'Sl' + struct.pack('>i', len(data)) + data


def _ubj_key(k: str) -> bytes:
  data = k.encode('utf-8')
  return b'U' + bytes([len(data)]) + data


def _ubj_value(v) -> bytes:
  if isinstance(v, bool):
    return b'T' if v else b'F'
  if isinstance(v, int):
    return b'l' + struct.pack('>i', v)
  if isinstance(v, str):
    return _ubj_str(v)
  if isinstance(v, dict):
    return b'{' + b''.join(_ubj_key(k) + _ubj_value(x) for k, x in v.items()) + b'}'
  raise TypeError(f'unsupported metadata value {v!r}')


class SlpWriter:
  """Accumulates Slippi events for one game and serializes the .slp file."""

  def __init__(
      self,
      stage_id: int,
      players: tp.Sequence[PlayerSpec],
      random_seed: int = 0,
      start_time: tp.Optional[datetime.datetime] = None,
      played_on: str = 'melee-sim-light',
      gecko_list: tp.Optional[bytes] = None,
      stadium_transformations: bool = False,
      teams: tp.Optional[tp.Sequence[int]] = None,
      friendly_fire: bool = False,
      timer_enabled: bool = True,
  ):
    if not 2 <= len(players) <= 4:
      raise ValueError('A replay needs two to four players.')
    if teams is not None:
      if len(teams) != len(players) or any(t not in (0, 1, 2) for t in teams):
        raise ValueError('Supply a team ID (0, 1 or 2) for every player.')
    elif friendly_fire:
      raise ValueError('Friendly fire requires teams.')
    self._teams = tuple(teams) if teams is not None else None
    self._friendly_fire = friendly_fire
    self._timer_enabled = timer_enabled
    self._players = list(players)
    self._stage_id = int(stage_id)
    if stadium_transformations and self._stage_id != STADIUM_STAGE_ID:
      raise ValueError('Stadium transformations require Pokémon Stadium.')
    self._stadium_transformations = stadium_transformations
    # Recording/Stages/SendStadiumInfo.asm initializes the previous value
    # to normal form. Only changes get an event, including the warning.
    self._stadium_state = (0, 5)
    self._whispy = 0
    self._fod_heights = (28., 20.)  # Initial right and left platform heights.
    self._start_time = start_time or datetime.datetime.now(datetime.timezone.utc)
    self._played_on = played_on
    self._events = bytearray()
    self._last_frame: tp.Optional[int] = None
    self._frame_counts = [0 for _ in players]
    if gecko_list is None:
      path = os.environ.get('SLIPPI_GECKO_LIST')
      if not path:
        raise ValueError('Set SLIPPI_GECKO_LIST to a raw Slippi 3.18 code list or pass gecko_list.')
      with open(path, 'rb') as f:
        gecko_list = f.read()
      if not gecko_list:
        raise ValueError('SLIPPI_GECKO_LIST is empty.')
      if stadium_transformations:
        if gecko_list.count(_FREEZE_STADIUM) != 1:
          raise ValueError('Unexpected Stadium patch in Slippi Gecko list.')
        gecko_list = gecko_list.replace(_FREEZE_STADIUM, b'')
    elif stadium_transformations and _FREEZE_STADIUM in gecko_list:
      raise ValueError('Custom Gecko list freezes Stadium.')
    self._gecko_list = gecko_list
    self._write_game_start(random_seed)
    self._write_gecko_list(gecko_list)

  def _write_gecko_list(self, data: bytes):
    """Emit the gecko list as Message Splitter (0x10) chunks, like Slippi."""
    for start in range(0, len(data), SPLITTER_DATA_SIZE):
      chunk = data[start:start + SPLITTER_DATA_SIZE]
      last = 1 if start + SPLITTER_DATA_SIZE >= len(data) else 0
      self._events += struct.pack('>B', MESSAGE_SPLITTER) + chunk.ljust(SPLITTER_DATA_SIZE, b'\0')
      self._events += struct.pack('>HBB', len(chunk), GECKO_LIST, last)

  def _write_game_start(self, random_seed: int):
    gs = bytearray(_GAME_START_TEMPLATE)
    gs[1:4] = bytes(SLIPPI_VERSION)
    if not self._timer_enabled:
      gs[0x05] &= 0xFC
      struct.pack_into('>I', gs, _GAME_TIMER, 0)
    if self._teams is not None:
      gs[0x0D] = 1
      gs[0x06] = (gs[0x06] & 0xFE) | int(self._friendly_fire)
    if self._stage_id == STADIUM_STAGE_ID:
      gs[0x1A2] = int(not self._stadium_transformations)
    struct.pack_into('>H', gs, 0x13, self._stage_id)
    struct.pack_into('>I', gs, _RANDOM_SEED, int(random_seed) & 0xFFFFFFFF)
    for i, player in enumerate(self._players):
      o = _PLAYER_BLOCK + _PLAYER_STRIDE * i
      gs[o] = INTERNAL_TO_EXTERNAL_CHARACTER[int(player.internal_character)]
      gs[o + 1] = 0  # player type: human
      gs[o + 2] = int(player.stocks)
      gs[o + 3] = int(player.costume)
      gs[o + 5] = i  # spawn point
      gs[o + 9] = i if self._teams is None else self._teams[i]
      if self._teams is not None:
        # NeutralSpawn skips uneven teams. FD's native spawn indices are
        # -60, +60, -20, +20. The sim uses -60, -20, +60, +20 in team order.
        if self._stage_id == FINAL_DESTINATION_STAGE_ID:
          order = sorted(range(len(self._players)), key=self._teams.__getitem__)
          gs[o + 5] = (0, 2, 1, 3)[order.index(i)]
        # Melee distinguishes otherwise identical teammates by shading them.
        gs[o + 7] = sum(self._teams[j] == self._teams[i] and
                        self._players[j].internal_character == player.internal_character
                        for j in range(i))
      name = player.display_name.encode('utf-8')[:_DISPLAY_NAME_LEN - 1]
      no = _DISPLAY_NAMES + _DISPLAY_NAME_LEN * i
      gs[no:no + _DISPLAY_NAME_LEN] = name + b'\0' * (_DISPLAY_NAME_LEN - len(name))
    assert len(gs) == 1 + PAYLOAD_SIZES[GAME_START]
    self._events += gs

  def write_frame(
      self,
      frame: int,
      random_seed: int,
      pre_frame: np.void,
      post_slots: tp.Sequence[np.void],
      followers: tp.Optional[np.ndarray] = None,
      items: tp.Optional[np.ndarray] = None,
      fod_platforms: tp.Optional[np.void] = None,
      stadium: tp.Optional[np.void] = None,
  ):
    """Append one frame.

    Args:
      frame: Slippi frame number (-123 at match start).
      random_seed: RNG seed before this frame was processed.
      pre_frame: native SendGamePreFrame snapshots for this frame.
      post_slots: per-player sim slot rows after this frame.
      followers: post-frame slots for active Ice Climbers followers.
      items: sim item rows for this frame (only rows with exists != 0 are used).
      stadium: live stage observation for a transforming Stadium match.
    """
    for i, post in enumerate(post_slots):
      # The other teammates can still be playing when a fighter's final
      # death animation ends. Slippi omits both events for that port.
      if not pre_frame['leaders'][i]['present'] and (post['present'] or post['stocks']):
        raise ValueError(f'Missing active player pre-frame snapshot at frame {frame}')
    seed = int(random_seed) & 0xFFFFFFFF
    self._events += struct.pack('>BiII', FRAME_START, frame, seed, frame + 123)

    for index in range(len(self._players)):
      for follower, snapshots in enumerate((pre_frame['leaders'], pre_frame['followers'])):
        row = snapshots[index]
        if row['present']:
          self._events += self._pre_frame(frame, index, follower, row)

    if items is not None:
      for item in items:
        if int(item['exists']):
          self._events += self._item_update(frame, item)

    if self._stage_id == FOD_STAGE_ID and fod_platforms is not None:
      heights = (float(fod_platforms['right']), float(fod_platforms['left']))
      for side, (previous, current) in enumerate(zip(self._fod_heights, heights)):
        if previous != current:
          self._events += struct.pack('>BiBf', FOD_PLATFORMS, frame, side, current)
      self._fod_heights = heights

    # The simulator exposes all three stage signals in its stage record.
    if self._stage_id == DREAM_LAND_STAGE_ID and stadium is not None:
      direction = int(stadium['whispy'])
      if direction != self._whispy:
        self._events += struct.pack('>BiB', WHISPY_INFO, frame, direction)
        self._whispy = direction

    if self._stadium_transformations:
      if stadium is None:
        raise ValueError('Missing Stadium observation.')
      state = int(stadium['stadium_phase']), int(stadium['stadium_type'])
      if state != self._stadium_state:
        self._events += struct.pack('>BiHH', STADIUM_INFO, frame, *state)
        self._stadium_state = state

    for i, post in enumerate(post_slots):
      if not pre_frame['leaders'][i]['present']:
        continue
      self._events += self._post_frame(frame, i, post, follower=False)
      if followers is not None and followers[i]['present']:
        self._events += self._post_frame(frame, i, followers[i], follower=True)
      if frame >= 0:
        self._frame_counts[i] += 1

    self._events += struct.pack('>Bii', FRAME_BOOKEND, frame, frame)
    self._last_frame = frame

  @staticmethod
  def _pre_frame(frame, index, follower, row) -> bytes:
    return struct.pack(
        '>BiBBIHffffffffIHffbfbbb',
        PRE_FRAME, frame, index, follower, row['random_seed'], row['action_id'],
        row['pos_x'], row['pos_y'], row['facing'], row['stick_x'], row['stick_y'],
        row['cstick_x'], row['cstick_y'], row['trigger'], row['buttons'],
        row['physical_buttons'], row['physical_l'], row['physical_r'], row['raw_x'],
        row['percent'], row['raw_y'], row['raw_cx'], row['raw_cy'])

  def _post_frame(self, frame, index, slot, follower) -> bytes:
    facing = 1.0 if int(slot['facing']) else -1.0
    hitstun = float(slot['hitstun'])
    airborne = 0 if int(slot['on_ground']) else 1
    flags = bytearray(5)
    if hitstun > 0:
      flags[3] |= 0x02
    ev = struct.pack(
        '>BiBBBHfffffBBBBf5sfBHBBBffffffIHH',
        POST_FRAME, frame, index, follower,
        int(slot['char_id']), int(slot['action_id']),
        float(slot['pos_x']), float(slot['pos_y']), facing,
        float(slot['percent']), float(slot['shield_hp']),
        0, 0, 6, int(slot['stocks']),
        float(slot['action_frame']), bytes(flags), hitstun,
        airborne, 0xFFFF if airborne else 0,
        int(slot['jumps_left']), 0, int(slot['hurtbox_state']),
        float(slot['speed_air_x_self']), float(slot['speed_y_self']),
        float(slot['speed_x_attack']), float(slot['speed_y_attack']),
        float(slot['speed_ground_x_self']), float(slot['hitlag']),
        0xFFFFFFFF, 0, index + 1)
    assert len(ev) == 1 + PAYLOAD_SIZES[POST_FRAME], len(ev)
    return ev

  def _item_update(self, frame, item) -> bytes:
    misc = bytes(int(item[k]) & 0xFF for k in ('misc0', 'misc1', 'misc2', 'misc3'))
    ev = struct.pack(
        '>BiHBfffffHfI4sbH',
        ITEM_UPDATE, frame, int(item['type']), int(item['state']),
        float(item['direction']), float(item['vel_x']), float(item['vel_y']),
        float(item['pos_x']), float(item['pos_y']), int(item['damage']),
        float(item['timer']), int(item['spawn_id']) & 0xFFFFFFFF, misc,
        int(item['owner']), int(item['instance_id']))
    assert len(ev) == 1 + PAYLOAD_SIZES[ITEM_UPDATE], len(ev)
    return ev

  def finish(self, method: int, placements: tp.Sequence[int]) -> bytes:
    """Append Game End and return the complete .slp file contents."""
    placements = list(placements) + [-1] * (4 - len(placements))
    self._events += struct.pack('>BBb4b', GAME_END, method, -1, *placements)

    sizes = dict(PAYLOAD_SIZES)
    if self._stage_id == DREAM_LAND_STAGE_ID:
      sizes[WHISPY_INFO] = 5
    if self._stadium_transformations:
      sizes[STADIUM_INFO] = 8
    sizes[GECKO_LIST] = len(self._gecko_list)
    table = bytearray([EVENT_PAYLOADS, 1 + 3 * len(sizes)])
    for cmd, size in sizes.items():
      table += struct.pack('>BH', cmd, size)
    raw = bytes(table) + bytes(self._events)

    metadata = {
        'startAt': self._start_time.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'lastFrame': self._last_frame if self._last_frame is not None else -123,
        'players': {
            str(i): {
                'names': {'netplay': player.display_name, 'code': ''},
                'characters': {str(int(player.internal_character)): count},
            }
            for i, (player, count) in enumerate(zip(self._players, self._frame_counts))
        },
        'playedOn': self._played_on,
    }
    return (
        b'{' + _ubj_key('raw') + b'[$U#l' + struct.pack('>i', len(raw)) + raw
        + _ubj_key('metadata') + _ubj_value(metadata) + b'}')

  def save(self, path: str, method: int, placements: tp.Sequence[int]):
    with open(path, 'wb') as f:
      f.write(self.finish(method, placements))
