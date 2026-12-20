"""Tests for parsing replays from slippack (.slpc) archives."""

import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
import zipfile

from slippi_ai import paths
from slippi_db import parse_local, utils

TOY_ZIP = paths.TOY_DATASET / 'Raw' / 'single_game.zip'


@unittest.skipUnless(
    shutil.which(utils.slippack_binary()), 'slippack is not installed')
class SlpcTest(unittest.TestCase):

  def setUp(self):
    self.test_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.test_dir)

    # A replay in a subdirectory, and a truncated one that can't be parsed.
    with zipfile.ZipFile(TOY_ZIP) as zf:
      (name,) = zf.namelist()
      self.slp_bytes = zf.read(name)
    self.files = {
        'nested/game.slp': self.slp_bytes,
        'broken.slp': self.slp_bytes[:len(self.slp_bytes) // 3],
    }

    src_dir = os.path.join(self.test_dir, 'src')
    for name, contents in self.files.items():
      path = os.path.join(src_dir, name)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, 'wb') as f:
        f.write(contents)

    self.root = os.path.join(self.test_dir, 'root')
    raw_dir = os.path.join(self.root, 'Raw')
    os.makedirs(raw_dir)
    self.archive = os.path.join(raw_dir, 'games.slpc')
    # Relative inputs keep their subdirectories in the archive.
    subprocess.check_call(
        [utils.slippack_binary(), 'c', '-o', self.archive, '--no-progress',
         *self.files],
        cwd=src_dir, stderr=subprocess.DEVNULL)

  def test_traverse(self):
    (chunk,) = utils.traverse_slpc(self.archive)
    self.assertEqual(chunk.files, list(self.files))

    # Chunks are bounded in size, but always hold at least one replay.
    chunks = utils.traverse_slpc(self.archive, chunk_size_gb=1e-6)
    self.assertEqual([c.files for c in chunks], [[f] for f in self.files])

    max_gb = (len(self.slp_bytes) + 1) / 1024**3
    chunks = utils.traverse_slpc(self.archive, chunk_size_gb=max_gb)
    self.assertEqual(len(chunks), 2)

  def test_extract(self):
    for chunk in utils.traverse_slpc(self.archive, chunk_size_gb=1e-6):
      with chunk.extract(in_memory=False) as files:
        tmpdir = files[0].root
        for file in files:
          self.assertEqual(file.read(), self.files[file.name])
      self.assertFalse(os.path.exists(tmpdir))

  def test_parse(self):
    parse_local.run_parsing(self.root, in_memory=False)

    conn = sqlite3.connect(os.path.join(self.root, 'parsed.sqlite'))
    conn.row_factory = sqlite3.Row
    rows = {row['name']: row for row in conn.execute('SELECT * FROM replays')}
    conn.close()
    self.assertEqual(set(rows), set(self.files))

    game = rows['nested/game.slp']
    self.assertEqual(game['raw'], 'games.slpc')
    self.assertTrue(game['valid'])
    self.assertTrue(game['is_training'])
    self.assertEqual(game['slp_md5'], utils.md5(self.slp_bytes))

    # The broken replay is recorded, not fatal.
    self.assertFalse(rows['broken.slp']['valid'])

    # The same replay parses to the same thing from a zip.
    zip_root = os.path.join(self.test_dir, 'zip_root')
    os.makedirs(os.path.join(zip_root, 'Raw'))
    shutil.copy(TOY_ZIP, os.path.join(zip_root, 'Raw'))
    parse_local.run_parsing(zip_root, in_memory=False)

    def parsed(root: str) -> bytes:
      with open(os.path.join(root, 'Parsed', game['slp_md5']), 'rb') as f:
        return f.read()

    self.assertEqual(os.listdir(os.path.join(self.root, 'Parsed')),
                     [game['slp_md5']])
    self.assertEqual(parsed(self.root), parsed(zip_root))

    # Processed archives aren't parsed again.
    parse_local.run_parsing(self.root, in_memory=False)


if __name__ == '__main__':
  unittest.main()
