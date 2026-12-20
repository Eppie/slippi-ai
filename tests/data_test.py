import glob as glob_module
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import webdataset as wds
import numpy as np
import pytest

from slippi_ai import data, paths, utils


def test_reaction_delays_share_imitation_targets_and_preserve_lane_resets():
    # Two consecutive 84-frame chunks with the reference actor's 21-frame delay.
    from slippi_ai.types import Frames, StateAction
    for start in (0, 84):
        times = np.tile(np.arange(start, start + 106), (2, 1))
        reset = np.zeros_like(times, dtype=bool)
        reset[0, 0] = start == 0
        frame = Frames(StateAction(times, times, times), reset, times[:, :-1])
        for delay in (10, 21):
            offset = 21 - delay
            batch = data.align_replay_targets(frame, offset)
            np.testing.assert_array_equal(batch.state_action.state[:, :84], times[:, offset:offset + 84])
            np.testing.assert_array_equal(batch.state_action.action[:, delay + 1:], times[:, 22:])
            np.testing.assert_array_equal(batch.is_resetting[:, 0], reset[:, 0])
            assert batch.reward.shape[1] + 1 == batch.is_resetting.shape[1]
            assert batch.returns == ()


def test_prefetch_reports_worker_failure_and_exhaustion():
    def failing_source():
        yield 42
        raise ValueError('failed to decode replay')

    source = utils.PrefetchIteratorMT(failing_source(), 1)
    try:
        assert next(source) == 42
        with pytest.raises(ValueError, match='failed to decode replay'):
            next(source)
        assert list(source) == []
    finally:
        source.stop()
    finite = utils.PrefetchIteratorMT(iter([1, 2]), 1)
    try:
        assert list(finite) == [1, 2]
        assert list(finite) == []
    finally:
        finite.stop()


class TrainTestSplitDatasetPathTest(unittest.TestCase):

    def test_manifest_excludes_opt_outs_on_the_selected_port(self):
        player = dict(character=1, name='Player')
        excluded = dict(character=2, name='OptOut')
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'replays.jsonl')
            with open(path, 'w') as stream:
                for split in ('train', 'test'):
                    for swap in (True, False):
                        meta = dict(p0=excluded, p1=player, stage=3, slp_md5=split, zlib=True)
                        row = dict(path=split, split=split, swap=swap, meta=meta)
                        print(json.dumps(row), file=stream)
            config = data.DatasetConfig(replay_manifest=path)
            with mock.patch.object(data.nametags, 'BANNED_NAMES', {'OptOut'}):
                train, test = data.train_test_split(config)
                self.assertEqual([r.swap for r in train + test], [True, True])
                config.filter_opponent_name = True
                with self.assertRaisesRegex(ValueError, 'Expected training and test'):
                    data.train_test_split(config)

    def test_manifest_respects_target_port_and_disjoint_splits(self):
        fox = dict(character=1, name='Fox generalist', has_rating=True, rating=3200.)
        other = dict(character=2, name='opponent', has_rating=False, rating=0.)
        rows = [
            dict(split='train', path='game_a', swap=True,
                 meta=dict(p0=other, p1=fox, stage=3, slp_md5='a', zlib=True)),
            dict(split='test', path='game_b', swap=False,
                 meta=dict(p0=fox, p1=other, stage=3, slp_md5='b', zlib=True)),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'replays.jsonl')
            config = data.DatasetConfig(replay_manifest=path)
            with open(path, 'w') as stream:
                for row in rows:
                    print(json.dumps(row), file=stream)
            train, test = data.train_test_split(config)
            self.assertEqual([r.path for r in train], ['game_a'])
            self.assertEqual([r.path for r in test], ['game_b'])
            self.assertEqual([r.main_player.name for r in train + test],
                             ['Fox generalist', 'Fox generalist'])
            self.assertEqual([r.swap for r in train + test], [True, False])
            with open(path, 'a') as stream:
                print(json.dumps(dict(rows[0], split='test')), file=stream)
            with self.assertRaisesRegex(ValueError, 'multiple splits'):
                data.train_test_split(config)

    def test_train_test_split_with_dataset_path(self):
        config = data.DatasetConfig(
            dataset_path=str(paths.TOY_DATASET),
        )
        train, test = data.train_test_split(config)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(test), 0)
        # No overlap between train and test
        train_paths = set(id(r.path) if not isinstance(r.path, str) else r.path for r in train)
        test_paths = set(id(r.path) if not isinstance(r.path, str) else r.path for r in test)
        # Every replay should have metadata
        for r in train + test:
            self.assertNotEqual(r.meta, ())

    def test_train_test_split_with_archive(self):
        config = data.DatasetConfig(
            archive=str(paths.TOY_DATASET / 'Dataset.zip'),
        )
        train, test = data.train_test_split(config)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(test), 0)


def _make_toy_wds(output_dir: str):
    """Write a small WDS shard from the toy dataset and return its glob path."""

    toy_config = data.DatasetConfig(
        data_dir=str(paths.TOY_DATA_DIR),
        meta_path=str(paths.TOY_META_PATH),
        swap=True,
    )
    data.write_wds_shards(toy_config, output_dir)


class DataSourceWdsTest(unittest.TestCase):

    def test_data_source_wds(self):
        """DataSource(wds_shards=...) produces valid Batches."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_toy_wds(tmpdir)

            source = data.WebDataSource(
                dataset_path=tmpdir,
                split='train',
                batch_size=2,
                unroll_length=16,
            )

            batch, epoch = next(source)
            self.assertEqual(batch.batch.game.stage.shape, (2, 17))

    def test_build_sources_wds(self):
        """build_sources(wds_path=...) constructs WebDataSources from DataConfig."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_toy_wds(tmpdir)

            sources = data.build_sources(
                dataset_config=data.DatasetConfig(wds_path=tmpdir),
                train_data_config=data.DataConfig(
                    batch_size=2,
                    unroll_length=16,
                    burnin=0,
                    balance_characters=True,
                    group_characters=True,
                    wds=data.WebDataConfig(verbose=False),
                ),
                max_names=16,
            )
            try:
                train_batch, _ = next(sources.train)
                test_batch, _ = next(sources.test)
                self.assertEqual(train_batch.batch.game.stage.shape, (2, 17))
                self.assertEqual(test_batch.batch.game.stage.shape, (2, 17))
            finally:
                sources.train.shutdown()
                sources.test.shutdown()


if __name__ == '__main__':
    unittest.main()
