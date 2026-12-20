import time
import unittest
from unittest import mock

import jax
import melee
import numpy as np

from slippi_ai import dolphin
from slippi_ai import sim_env
from slippi_ai.sim_env import multiprocess_env, observations
from slippi_ai.types import Items


class SimEnvTest(unittest.TestCase):

  def test_random_ports_control_physical_fighters_and_redraw_on_reset(self):
    n = 8
    env = sim_env.SimBatchedEnvironment(n, players={1: dolphin.AI(melee.Character.JIGGLYPUFF),
        2: dolphin.AI(melee.Character.FOX)}, seeds=list(range(n)), max_frame_id=1,
        randomize_ports=True, rest_reward_port=1)
    try:
      native = env._env
      lanes = np.arange(n)
      def physical_puff():
        return native.current_frame['slots']['source_player'][:, 0].copy()
      first = physical_puff()
      self.assertEqual(set(first), {0, 1})
      configs = native.match_config_view['players']
      np.testing.assert_equal(configs['character'][lanes,first], 15)
      controllers = {p: sim_env.neutral_controllers(n) for p in (1, 2)}
      controllers[1].main_stick.x[:] = 1.
      controllers[2].buttons.B[:] = True
      for step in range(124):
        pads = native.current_action_frame['players']
        reset = env.advance(controllers)
        self.assertFalse(reset.any())
        np.testing.assert_equal(physical_puff(), first)
        np.testing.assert_equal(pads['main_stick_x'][lanes,first], 1.)
        np.testing.assert_equal(pads['buttons']['B'][lanes,1-first], 1)
      games = env.pop_completed_games()
      self.assertEqual([(g['env_id'],g['puff_port']) for g in games], list(zip(lanes,first+1)))
      self.assertTrue(env.advance(controllers).all())
      following = physical_puff()
      self.assertTrue(np.any(first != following))
      for _ in range(3):
        env.reset([1, 4])
        np.testing.assert_equal(physical_puff()[[0,2,3,5,6,7]], following[[0,2,3,5,6,7]])
        np.testing.assert_equal(env.current_state().gamestates[1].p0.character, 15)
        env.write_current_game(env.game_batch_buffers)
        state = env.game_batch_buffers.game
        np.testing.assert_equal(state.p0.character[:n], 15)
        np.testing.assert_equal(state.p0.character[n:], 1)
        np.testing.assert_equal(state.p0.x[:n], native.current_frame['slots']['pos_x'][:,0])
    finally:
      env.stop()

  def _sim_env(self, *args, **kwargs):
    return sim_env.CompatSimBatchedEnvironment(*args, **kwargs)

  def test_interim_stock_scores_match_independently_terminated_games(self):
    from slippi_ai.jax.rl import evaluation
    cutoffs = (333, 800, 1600)

    def play(frames, interim_frames=()):
      env = sim_env.SimBatchedEnvironment(
          2, players={p: dolphin.AI(melee.Character.FOX) for p in (1, 2)},
          stage=melee.Stage.FINAL_DESTINATION, seeds=[51, 52],
          max_frame_id=frames-123, interim_frames=interim_frames)
      controllers = {p: sim_env.neutral_controllers(2) for p in (1, 2)}
      controllers[2].main_stick.x[0] = 1.  # One Fox walks off. The other lane times out.
      try:
        for _ in range(frames):
          env.advance(controllers)
        return {g['env_id']: g for g in env.pop_completed_games() if g['episode_id'] == 0}
      finally:
        env.stop()

    full = play(2400, cutoffs)
    plain = play(2400)
    self.assertEqual(set(full), {0, 1})
    self.assertLess(full[0]['frames'], max(cutoffs))
    self.assertEqual(full[1]['frames'], 2400)
    for lane, game in full.items():
      self.assertEqual({k:v for k,v in game.items() if k != 'interim_scores'}, plain[lane])
    for cutoff in cutoffs:
      short = play(cutoff)
      for lane, game in full.items():
        for port in (1, 2):
          observed = evaluation.score_at_frames(game, port, 4, [cutoff])[str(cutoff)]
          expected = short[lane]
          for field in ('frames', 'stocks', 'percents', 'winner_port'):
            self.assertEqual(observed[field], expected[field])
          self.assertEqual(observed['nsm'], evaluation.score_game(expected, port)['nsm'])

  def test_native_pre_frames_match_dolphin_during_peach_down_smash(self):
    import os
    import melee_sim
    from slippi_ai.sim_env.slp_writer import SlpWriter

    # Physical inputs start at frame -122. The reference bytes come from
    # Slippi Dolphin 3.5.1 replaying these inputs with resync disabled.
    path = os.environ.get('SLIPPI_PEACH_TECH_FIXTURE')
    if not path:
      self.skipTest('Set SLIPPI_PEACH_TECH_FIXTURE to the local Dolphin comparison fixture')
    with np.load(path) as fixture:
      inputs = fixture['inputs']
      reference = fixture['reference']
    config = melee_sim.MatchConfig(
        stage=melee_sim.Stage.FINAL_DESTINATION, seed=87181106,
        players=tuple(melee_sim.PlayerConfig(character=character.value)
                      for character in (melee.Character.PEACH, melee.Character.FOX)),
        ucf_cardinals_1_0_enabled=False)
    with melee_sim.EnvBatch(1, length=len(inputs) + 1, action_format='raw',
                            record_pre_frames=True) as env:
      env.configure_matches([config])
      env.reset_all()
      for index, controllers in enumerate(inputs):
        frame = index - 122
        env.raw_action_view[index, 0]['players'][:2] = controllers
        env.step()
        if frame >= 727:
          snapshot = env.replay_pre_frames[0]['leaders'][1]
          self.assertTrue(snapshot['present'])
          event = SlpWriter._pre_frame(frame, 1, 0, snapshot)
          # RNG, action state, x/y, facing, and percent at the recording hook.
          self.assertEqual(event[7:25] + event[60:64],
                           reference[frame - 727].tobytes(), f'frame {frame}')
      self.assertEqual(frame, 760)

  def test_replay_writes_fountain_platform_moves_only_on_fountain(self):
    from pathlib import Path
    import tempfile
    import peppi_py
    from scripts.sim_replay import _slot_rows
    from slippi_ai.sim_env import slp_writer
    from slippi_db.parse_peppi import _fod_platform_heights

    heights = [(28., 20.), (29., 20.), (29., 21.), (29., 21.), (30., 22.)]
    env = self._sim_env(1, stage=melee.Stage.FOUNTAIN_OF_DREAMS, record_pre_frames=True)
    try:
      raw = env._env.current_frame
      slots = _slot_rows(raw)
      pre = env._env.replay_pre_frames[0]
      for stage in (slp_writer.FOD_STAGE_ID, 31):  # Battlefield is external stage 31.
        writer = slp_writer.SlpWriter(stage, [slp_writer.PlayerSpec(1)] * 2, gecko_list=bytes(8))
        platforms = raw['stage']['fod_platforms'][0].copy()
        for frame, (right, left) in enumerate(heights, start=-123):
          platforms['right'], platforms['left'] = right, left
          writer.write_frame(frame, 0, pre, slots, fod_platforms=platforms)
        with tempfile.TemporaryDirectory() as directory:
          dest = Path(directory) / 'platforms.slp'
          writer.save(str(dest), 2, [0, 1])
          moves = peppi_py.read_slippi(str(dest)).frames.fod_platforms
        if stage == slp_writer.FOD_STAGE_ID:
          self.assertEqual(moves.platform.flatten().to_pylist(), [0, 1, 0, 1])
          np.testing.assert_array_equal(
              np.stack(_fod_platform_heights(moves, len(heights)), axis=1), heights)
        else:
          self.assertTrue(moves is None or len(moves.platform.flatten()) == 0)
    finally:
      env.stop()

  def test_native_ice_climbers_follower_on_both_ports_and_disappearance(self):
    fox = dolphin.AI(melee.Character.FOX)
    climbers = dolphin.AI(melee.Character.POPO)
    env = self._sim_env(3, players=[{1: fox, 2: climbers}, {1: climbers, 2: fox}, {1: fox, 2: fox}])
    try:
      frame = env._env.current_frame.copy()
      padded = env.game_batch_buffers
      zero = np.zeros(3, dtype=np.bool_)
      controllers = {p: sim_env.neutral_controllers(3) for p in (1, 2)}
      padded.fill(frame, zero, controllers)
      for port in (1, 2):
        game = observations.game_for_port(frame, port, controllers)
        target = slice(3 * (port - 1), 3 * port)
        for name, source in [('p0', port - 1), ('p1', 2 - port)]:
          raw = frame['followers'][:, source]
          nana = getattr(game, name).nana
          expected = [False, True, False] if source == 0 else [True, False, False]
          np.testing.assert_array_equal(nana.exists, expected)
          np.testing.assert_array_equal(nana.character, raw['char_id'])
          np.testing.assert_array_equal(nana.x, raw['pos_x'])
          jax.tree.map(np.testing.assert_array_equal, nana,
                       jax.tree.map(lambda a: a[target], getattr(padded.game, name).nana))
      # Reuse a previously occupied buffer slice. Even stale native fields on
      # an absent follower must be zero in the policy observations.
      sleeping = frame[:1].copy()
      sleeping['followers']['present'] = 0
      padded.fill_slice(sleeping, zero[:1], slice(0, 1))
      for a in padded.game.p1.nana:
        self.assertEqual(a[0], 0)
      for a in padded.game.p0.nana:
        self.assertEqual(a[3], 0)
      self.assertTrue(padded.game.p0.nana.exists[1])
      padded.fill(frame, zero, controllers)
      self.assertTrue(padded.game.p1.nana.exists[0])
    finally:
      env.stop()

  def test_current_state_and_step_match_existing_game_shape(self):
    env = self._sim_env(
        num_envs=3,
        players={
            1: dolphin.AI(melee.Character.FOX),
            2: dolphin.AI(melee.Character.FALCO),
        },
        frame_buffer_length=8,
    )
    try:
      initial = env.current_state()
      self.assertEqual(set(initial.gamestates), {1, 2})
      self.assertEqual(initial.needs_reset.shape, (3,))
      self.assertTrue(np.all(initial.gamestates[1].p1.shield_strength == 60.0))
      self.assertEqual(
          initial.gamestates[1].p0.character.tolist(),
          [
              melee.Character.FOX.value,
              melee.Character.FOX.value,
              melee.Character.FOX.value,
          ],
      )
      self.assertEqual(
          initial.gamestates[1].p1.character.tolist(),
          [
              melee.Character.FALCO.value,
              melee.Character.FALCO.value,
              melee.Character.FALCO.value,
          ],
      )
      self.assertTrue(np.all(initial.gamestates[1].p0.jumps_left == 1))
      self.assertFalse(np.any(initial.gamestates[1].items.item_0.exists))
      self.assertEqual(
          initial.gamestates[2].p0.character.tolist(),
          [
              melee.Character.FALCO.value,
              melee.Character.FALCO.value,
              melee.Character.FALCO.value,
          ],
      )
      self.assertEqual(
          initial.gamestates[2].p1.character.tolist(),
          [
              melee.Character.FOX.value,
              melee.Character.FOX.value,
              melee.Character.FOX.value,
          ],
      )

      controllers = {
          1: sim_env.neutral_controllers(3),
          2: sim_env.neutral_controllers(3),
      }
      output = env.step(controllers)
      self.assertEqual(output.gamestates[1].p0.x.shape, (3,))
      self.assertTrue(np.all(output.gamestates[1].stage == melee.Stage.FINAL_DESTINATION.value))
      self.assertTrue(np.all(output.gamestates[1].p0.controller.main_stick.x == 0.5))
      self.assertTrue(np.all(output.gamestates[2].p0.controller.main_stick.x == 0.5))
      self.assertTrue(np.all(output.gamestates[1].p0.action >= 0))
      self.assertGreaterEqual(env.cursor, 1)
    finally:
      env.stop()

  def test_push_pop_queue_and_partial_reset(self):
    env = self._sim_env(num_envs=2, frame_buffer_length=4)
    try:
      first = env.pop()
      self.assertTrue(np.all(first.needs_reset))

      controllers = {
          1: sim_env.neutral_controllers(2),
          2: sim_env.neutral_controllers(2),
      }
      env.push(controllers)
      stepped = env.pop()
      self.assertFalse(np.any(stepped.needs_reset))

      reset = env.reset([1])
      self.assertFalse(reset.needs_reset[0])
      self.assertTrue(reset.needs_reset[1])
      self.assertEqual(reset.gamestates[1].p0.x.shape, (2,))
    finally:
      env.stop()

  def test_partial_reset_clears_observed_previous_controllers(self):
    env = self._sim_env(num_envs=2, frame_buffer_length=8)
    try:
      controllers = {
          1: sim_env.neutral_controllers(2),
          2: sim_env.neutral_controllers(2),
      }
      controllers[1].main_stick.x[:] = [0.0, 1.0]
      controllers[2].main_stick.x[:] = [0.25, 0.75]
      env.step(controllers)

      env.reset([1])
      state = _game_batch(env, np.array([False, True], dtype=np.bool_))

      self.assertTrue(np.allclose(state.game.p0.controller.main_stick.x, [
          0.0,
          0.5,
          0.25,
          0.5,
      ]))
    finally:
      env.stop()

  def test_stage_assignment_cursor_wrap_and_controller_write(self):
    stages = [
        melee.Stage.FINAL_DESTINATION,
        melee.Stage.BATTLEFIELD,
        melee.Stage.YOSHIS_STORY,
    ]
    env = self._sim_env(num_envs=3, frame_buffer_length=2, stage=stages)
    try:
      current = env.current_state()
      self.assertEqual(current.gamestates[1].stage.tolist(), [stage.value for stage in stages])

      controllers = {
          1: sim_env.neutral_controllers(3),
          2: sim_env.neutral_controllers(3),
      }
      controllers[1].main_stick.x[:] = [0.0, 0.25, 1.0]
      controllers[1].buttons.B[:] = [True, False, True]
      env.step(controllers)
      action = env.buffers.controller_action_view[0]['players'][:, 0]
      self.assertTrue(np.allclose(action['main_stick_x'], [0.0, 0.25, 1.0]))
      self.assertEqual(action['buttons']['B'].tolist(), [1, 0, 1])

      env.step(controllers)
      self.assertEqual(env.cursor, 2)
      env.step(controllers)
      self.assertEqual(env.cursor, 1)
    finally:
      env.stop()

  def test_per_env_character_pool(self):
    env = self._sim_env(
        num_envs=4,
        frame_buffer_length=8,
        character_pool='fox,falco',
    )
    try:
      state = _game_batch(env, np.ones(4, dtype=np.bool_))
      self.assertEqual(
          state.game.p0.character[:4].tolist(),
          [
              melee.Character.FOX.value,
              melee.Character.FOX.value,
              melee.Character.FALCO.value,
              melee.Character.FALCO.value,
          ],
      )
      self.assertEqual(
          state.game.p0.character[4:].tolist(),
          [
              melee.Character.FOX.value,
              melee.Character.FALCO.value,
              melee.Character.FOX.value,
              melee.Character.FALCO.value,
          ],
      )
    finally:
      env.stop()

  def test_per_env_players_set_matchups(self):
    env = self._sim_env(
        num_envs=2,
        frame_buffer_length=8,
        players=[
            {
                1: dolphin.AI(melee.Character.FOX),
                2: dolphin.AI(melee.Character.FALCO),
            },
            {
                1: dolphin.AI(melee.Character.FALCO),
                2: dolphin.AI(melee.Character.FOX),
            },
        ],
    )
    try:
      state = _game_batch(env, np.ones(2, dtype=np.bool_))
      self.assertEqual(state.game.p0.character.tolist(), [
          melee.Character.FOX.value,
          melee.Character.FALCO.value,
          melee.Character.FALCO.value,
          melee.Character.FOX.value,
      ])
    finally:
      env.stop()

  def test_character_pool_assignment_stays_fixed_on_reset(self):
    env = self._sim_env(
        num_envs=1,
        frame_buffer_length=8,
        character_pool='fox,falco',
    )
    try:
      state = _game_batch(env, np.ones(1, dtype=np.bool_))
      self.assertEqual(state.game.p0.character.tolist(), [
          melee.Character.FOX.value,
          melee.Character.FOX.value,
      ])

      state = env.reset([0]).gamestates[1]
      self.assertEqual(state.p0.character.tolist(), [melee.Character.FOX.value])
      self.assertEqual(state.p1.character.tolist(), [melee.Character.FOX.value])

      state = env.reset([0]).gamestates[1]
      self.assertEqual(state.p0.character.tolist(), [melee.Character.FOX.value])
      self.assertEqual(state.p1.character.tolist(), [melee.Character.FOX.value])
    finally:
      env.stop()

  def test_max_frame_terminal_is_reported_separately(self):
    env = self._sim_env(num_envs=2, frame_buffer_length=128, max_frame_id=0)
    try:
      controllers = {
          1: sim_env.neutral_controllers(2),
          2: sim_env.neutral_controllers(2),
      }
      output = None
      for _ in range(123):
        output = env.step(controllers)
      self.assertIsNotNone(output)
      # The terminal frame is published first, without a reset flag, so the
      # game-ending transition stays observable.
      self.assertFalse(np.any(output.needs_reset))
      terminal = env.last_step_info.terminal
      self.assertTrue(np.all(terminal['done'] == 1))
      self.assertTrue(np.all(terminal['max_frame_reached'] == 1))
      self.assertTrue(np.all(terminal['match_ended'] == 0))

      # The deferred reset lands on the next step as the entry frame.
      output = env.step(controllers)
      self.assertTrue(np.all(output.needs_reset))
      self.assertTrue(np.all(env.last_step_info.terminal['done'] == 0))
      self.assertTrue(
          np.all(env.buffers.gamestate_view[env.cursor]['frame_id'] == -123))
    finally:
      env.stop()

  def test_packed_state_and_step(self):
    env = self._sim_env(
        num_envs=2,
        players={
            1: dolphin.AI(melee.Character.FOX),
            2: dolphin.AI(melee.Character.FALCO),
        },
        frame_buffer_length=8,
    )
    try:
      state = _game_batch(env, np.ones(2, dtype=np.bool_))
      self.assertEqual(state.needs_reset.shape, (4,))
      self.assertEqual(state.game.p0.x.shape, (4,))
      self.assertEqual(state.game.p0.character[:2].tolist(), [
          melee.Character.FOX.value,
          melee.Character.FOX.value,
      ])
      self.assertEqual(state.game.p0.character[2:].tolist(), [
          melee.Character.FALCO.value,
          melee.Character.FALCO.value,
      ])
      self.assertEqual(state.game.p1.character[:2].tolist(), [
          melee.Character.FALCO.value,
          melee.Character.FALCO.value,
      ])
      self.assertEqual(state.game.p1.character[2:].tolist(), [
          melee.Character.FOX.value,
          melee.Character.FOX.value,
      ])

      controllers = {
          1: sim_env.neutral_controllers(2),
          2: sim_env.neutral_controllers(2),
      }
      output = env.step(controllers)
      self.assertEqual(output.needs_reset.shape, (2,))
      next_state = _game_batch(env, output.needs_reset)
      self.assertEqual(next_state.game.p0.x.shape, (4,))
    finally:
      env.stop()

  def test_multiprocess_env_matches_single_process_steps(self):
    self._check_multiprocess_steps()

  def test_explicit_seeds_match_across_shards_and_resets(self):
    self._check_multiprocess_steps(seeds=[101, 17, 101, 1048576])

  def test_random_ports_match_across_shards_and_resets(self):
    self._check_multiprocess_steps(seeds=[101, 17, 101, 1048576], randomize_ports=True)

  def _check_multiprocess_steps(self, seeds=None, randomize_ports=False):
    players = [
        {
            1: dolphin.AI(melee.Character.FOX),
            2: dolphin.AI(melee.Character.FALCO),
        },
        {
            1: dolphin.AI(melee.Character.FALCO),
            2: dolphin.AI(melee.Character.FOX),
        },
        {
            1: dolphin.AI(melee.Character.FOX),
            2: dolphin.AI(melee.Character.FOX),
        },
        {
            1: dolphin.AI(melee.Character.FALCO),
            2: dolphin.AI(melee.Character.FALCO),
        },
    ]
    stages = [
        melee.Stage.FINAL_DESTINATION,
        melee.Stage.BATTLEFIELD,
        melee.Stage.YOSHIS_STORY,
        melee.Stage.POKEMON_STADIUM,
    ]
    if seeds is not None:
      # Place a follower on opposite ports in each shared-memory shard.
      players[1][1] = dolphin.AI(melee.Character.POPO)
      players[2][2] = dolphin.AI(melee.Character.POPO)
    # max_frame_id=0 ends every game after 123 steps, so the run covers a
    # synchronized auto-reset. The long horizon also covers stage-item RNG,
    # which only matches across shardings because match seeds are derived from
    # global env indices.
    stocks = [4, 1, 1, 4] if randomize_ports else [4] * 4
    single = sim_env.AsyncSimBatchedEnvironment(
        num_envs=4,
        players=players,
        stage=stages,
        frame_buffer_length=16,
        max_frame_id=0,
        seeds=seeds,
        stocks=stocks,
        randomize_ports=randomize_ports,
    )
    multi = sim_env.MultiprocessSimEnvironment(
        num_envs=4,
        inner_batch_size=2,
        players=players,
        stage=stages,
        max_frame_id=0,
        seeds=seeds,
        stocks=stocks,
        randomize_ports=randomize_ports,
    )
    try:
      # Distinct per-env and per-port inputs so the two backends can't agree
      # by symmetry.
      controllers = {
          1: sim_env.neutral_controllers(4),
          2: sim_env.neutral_controllers(4),
      }
      controllers[1].main_stick.x[:] = [0.5, 0.625, 0.375, 0.5]
      controllers[1].buttons.A[:] = [False, True, False, True]
      controllers[2].main_stick.x[:] = [0.5, 0.375, 0.625, 0.5]
      controllers[2].buttons.A[:] = [True, False, True, False]

      # Compare copies: the popped batches are views into buffers that stop()
      # unlinks, which segfaults pytest's failure reporting.
      snap = lambda batch: jax.tree.map(np.copy, batch)

      initial = snap(multi.pop())
      _assert_game_batch_equal(initial, snap(single.pop()))
      if seeds is not None:
        np.testing.assert_array_equal(initial.game.p0.nana.exists,
                                      [False, True, False, False, False, False, True, False])
      reset_steps = 0
      for _ in range(125):
        single.push(controllers)
        multi.push(controllers)
        single_batch = snap(single.pop())
        _assert_game_batch_equal(snap(multi.pop()), single_batch)
        if np.any(single_batch.needs_reset):
          reset_steps += 1
      self.assertEqual(reset_steps, 1)
      for environment in (single, multi):
        games = sorted(environment.pop_completed_games(), key=lambda g: g['env_id'])
        self.assertEqual([g['starting_stocks'] for g in games], stocks)
        self.assertEqual([tuple(g['stocks']) for g in games], [(s, s) for s in stocks])
    finally:
      single.stop()
      multi.stop()

  def test_multiprocess_peek_waits_for_worker_observations(self):
    # Regression test: peek used to return the shared obs slot without waiting
    # on the workers' obs-written events. Workers run up to `runahead` steps
    # behind the pushed actions, so a lagging worker left its shard of the
    # peeked slot stale — this corrupted the T+1 frame of RL trajectories.
    #
    # We simulate the lagging worker by clearing its obs-written event rather
    # than SIGSTOPping the process: Event.set() blocks until all waiters of
    # the underlying Condition acknowledge, so a worker frozen inside
    # `action_event.wait()` deadlocks the parent's push().
    multi = sim_env.MultiprocessSimEnvironment(
        num_envs=2,
        inner_batch_size=1,
        players=[
            {
                1: dolphin.AI(melee.Character.FOX),
                2: dolphin.AI(melee.Character.FALCO),
            },
        ] * 2,
        stage=[melee.Stage.FINAL_DESTINATION] * 2,
    )
    try:
      multi.pop()
      controllers = {
          1: sim_env.neutral_controllers(2),
          2: sim_env.neutral_controllers(2),
      }
      multi.push(controllers)

      # Wait until both workers have stepped and published their shards.
      obs_events = multi._obs_written_events[multi._obs_index]
      deadline = time.monotonic() + 60.0
      while not all(event.is_set() for event in obs_events):
        if time.monotonic() > deadline:
          self.fail('workers did not publish observations in time')
        time.sleep(0.05)

      # Pretend worker 1 is still `runahead` steps behind: its shard of the
      # slot is unwritten, so peek must not serve it.
      obs_events[1].clear()
      with mock.patch.object(multiprocess_env, '_BARRIER_TIMEOUT_S', 2.0):
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
          multi.peek()

      # Safe: workers only ever wait on action events, so there is no waiter
      # to acknowledge this set().
      obs_events[1].set()

      # Once the worker has caught up, peek and pop complete normally.
      peeked = jax.tree.map(np.copy, multi.peek())
      _assert_game_batch_equal(jax.tree.map(np.copy, multi.pop()), peeked)
    finally:
      multi.stop()

  def test_game_batch_matches_port_state_observation_conventions(self):
    env = self._sim_env(
        num_envs=3,
        players={
            1: dolphin.AI(melee.Character.FOX),
            2: dolphin.AI(melee.Character.FALCO),
        },
        frame_buffer_length=8,
        stage=[
            melee.Stage.FINAL_DESTINATION,
            melee.Stage.BATTLEFIELD,
            melee.Stage.YOSHIS_STORY,
        ],
    )
    try:
      controllers = {
          1: sim_env.neutral_controllers(3),
          2: sim_env.neutral_controllers(3),
      }
      controllers[1].main_stick.x[:] = [0.0, 0.25, 1.0]
      controllers[1].buttons.A[:] = [True, False, True]
      controllers[2].main_stick.x[:] = [0.125, 0.5, 0.875]
      controllers[2].buttons.B[:] = [False, True, True]
      env.step(controllers)

      port_state = env.current_state()
      game_batch = _game_batch(env, np.array([False, True, False], dtype=np.bool_))

      port1 = port_state.gamestates[1]
      port2 = port_state.gamestates[2]
      np.testing.assert_array_equal(game_batch.game.p0.action[:3], port1.p0.action)
      np.testing.assert_array_equal(game_batch.game.p1.action[:3], port1.p1.action)
      np.testing.assert_array_equal(game_batch.game.p0.action[3:], port2.p0.action)
      np.testing.assert_array_equal(game_batch.game.p1.action[3:], port2.p1.action)

      np.testing.assert_array_equal(game_batch.game.stage[:3], port1.stage)
      np.testing.assert_array_equal(game_batch.game.stage[3:], port2.stage)
      np.testing.assert_allclose(game_batch.game.randall.x[:3], port1.randall.x)
      np.testing.assert_allclose(game_batch.game.randall.x[3:], port2.randall.x)
      np.testing.assert_allclose(game_batch.game.fod_platforms.left, 0.0)
      np.testing.assert_allclose(game_batch.game.fod_platforms.right, 0.0)

      np.testing.assert_allclose(
          game_batch.game.p0.controller.main_stick.x,
          [0.0, 0.25, 1.0, 0.125, 0.5, 0.875],
      )
      np.testing.assert_allclose(
          game_batch.game.p1.controller.main_stick.x,
          [0.125, 0.5, 0.875, 0.0, 0.25, 1.0],
      )
      np.testing.assert_array_equal(
          game_batch.game.p0.controller.buttons.A,
          [True, False, True, False, False, False],
      )
      np.testing.assert_array_equal(
          game_batch.game.p1.controller.buttons.B,
          [False, True, True, False, False, False],
      )
      np.testing.assert_array_equal(
          game_batch.needs_reset,
          [False, True, False, False, True, False],
      )
    finally:
      env.stop()

  def test_slot_adapter_matches_libmelee_visible_conventions(self):
    slot = np.zeros(3, dtype=[
        ('present', np.bool_),
        ('stocks', np.uint8),
        ('percent', np.float32),
        ('facing', np.bool_),
        ('pos_x', np.float32),
        ('pos_y', np.float32),
        ('action_id', np.uint16),
        ('invulnerable', np.bool_),
        ('char_id', np.uint8),
        ('jumps_left', np.uint8),
        ('shield_hp', np.float32),
        ('on_ground', np.bool_),
    ])
    slot['present'] = True
    slot['stocks'] = 4
    slot['percent'] = [11.2, 11.8, 12.0]
    slot['char_id'] = melee.Character.FOX.value
    slot['jumps_left'] = [2, 2, 1]
    slot['on_ground'] = [True, False, False]
    slot['shield_hp'] = 60.0

    player = observations.player_from_slot(slot, sim_env.neutral_controllers(3))

    self.assertEqual(player.percent.tolist(), [11, 11, 12])
    self.assertEqual(player.jumps_left.tolist(), [2, 1, 1])

  def test_items_are_canonicalized_independent_of_backend_slot_order(self):
    items = np.zeros((1, len(Items._fields)), dtype=[
        ('exists', np.bool_),
        ('type', np.uint16),
        ('state', np.uint8),
        ('pos_x', np.float32),
        ('pos_y', np.float32),
    ])
    items[0, :4]['exists'] = [True, True, True, False]
    items[0, :4]['type'] = [74, 54, 74, 0]
    items[0, :4]['state'] = [4, 0, 5, 0]
    items[0, :4]['pos_x'] = [-54.0, -32.0, 60.0, 0.0]
    items[0, :4]['pos_y'] = [20.0, 40.0, 20.0, 0.0]

    out = observations.items_from_frame(items)

    self.assertEqual(out.item_0.type.tolist(), [74])
    self.assertEqual(out.item_0.x.tolist(), [-54.0])
    self.assertEqual(out.item_1.type.tolist(), [74])
    self.assertEqual(out.item_1.x.tolist(), [60.0])
    self.assertEqual(out.item_2.type.tolist(), [54])
    self.assertEqual(out.item_2.x.tolist(), [-32.0])
    self.assertFalse(out.item_3.exists[0])

def _check_arrays(path, x, y):
  np.testing.assert_array_equal(x, y, err_msg=str(path))

def _assert_game_batch_equal(actual, expected):
  jax.tree.map_with_path(_check_arrays, actual, expected)


def _game_batch(env: sim_env.SimBatchedEnvironment, needs_reset):
  env.write_current_game(env.game_batch_buffers, needs_reset)
  return observations.GameBatch(
      game=env.game_batch_buffers.game,
      needs_reset=env.game_batch_buffers.needs_reset,
  )


if __name__ == '__main__':
  unittest.main()
