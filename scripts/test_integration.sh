#!/usr/bin/env bash
# CPU checks that use the bundled toy data and require no simulator or game files.
set -euo pipefail
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tests/no_jax_import.py
python tests/data_batch_snapshot.py
python -m pytest -q tests/{data,reward,slpc}_test.py \
  tests/rl_{evaluation,metrics,monitor,profiling,supervisor,strength_guard}_test.py
python -m pytest -q tests/{jax_agent,rl_compact_metrics,rl_kl_guard}_test.py \
  slippi_ai/jax/tests/train_policy_test.py
python -m pytest -q slippi_ai/jax/tests/{networks,rl_lib,controller_heads}_test.py
python -m pytest -q tests/{cores,fox_architecture,controller_change_temperature,fp8}_test.py
python -m pytest -q slippi_ai/jax/tests/learner_test.py
