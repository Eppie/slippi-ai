#!/usr/bin/env python
"""Add an externally validated policy to the training opponent archive."""

import argparse
import json
from pathlib import Path
import pickle

from slippi_ai.jax.rl.opponents import Archive, PoolConfig


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('checkpoint', type=Path)
  args = parser.parse_args()
  with args.checkpoint.open('rb') as stream:
    state = pickle.load(stream)
  config = PoolConfig(**state['rl_config']['pool'])
  if not config.enabled:
    return
  directory = config.directory or str(args.checkpoint.parent / 'opponents')
  archive = Archive(directory, config)
  entry = archive.add_state(state, 'history', f"validated_step{state['step']}", state['step'])
  active = Path(directory) / 'active.json'
  protected = []
  if active.exists():
    saved = json.loads(active.read_text())
    protected = [e['id'] for e in saved['active']] + [saved.get('pending_id')]
  archive.prune(protected + [entry['id']])
  print(json.dumps(entry))


if __name__ == '__main__':
  main()
