# Training, simulation and evaluation

The integration branch combines the fast LSTM training work with the experiments that can be reused across runs. Existing training configurations remain the starting point. Keep trained policies, private panels, replay archives, game data and run directories outside Git.

## CPU setup and checks

Use Python 3.12 in a virtual environment. Run the following from the checkout root.

```sh
python -m pip install -r jax-requirements.txt
python -m pip install '.[train,tf,jax]' pytest parameterized
export PYTHONPATH="$PWD"
bash scripts/test_integration.sh
```

The script uses the bundled toy data. Tests for compressed archives also need [slippack](https://github.com/Eppie/slippack) on PATH or the path to its executable in `SLIPPACK_BINARY`. The fork runs the CPU checks in CI. Set the repository variable `SLIPPI_FULL_CI=true` to also run upstream’s full suite, which needs its private Dolphin test setup.

## Training options

- The [data loader](../slippi_ai/data.py) accepts a JSONL replay manifest through `DatasetConfig.replay_manifest`. Each row supplies `path`, `swap`, `split` (train or test) and `meta` with both players, stage, compression flag and replay digest. Use the [manifest tests](../tests/data_test.py) for examples. A game must belong to only one split. The selected port is checked against the standard player filters.
- [Advantage-weighted regression](../ARCHITECTURE.md) is available with `learner.awr.enabled`. The [imitation trainer](../slippi_ai/jax/train_policy.py) supports deterministic replay sampling and cursor recovery. Keep the same manifest and configuration when resuming.
- In [network configuration](../slippi_ai/jax/networks.py), try `tx_like.recurrent_layer` with `lstm`, `mamba2`, `mamba3`, `gdn`, `gdn2`, `gsa2`, `attn` or `memattn`. Use `scripts/bench_cores.py` for throughput, `scripts/fixed_eval.py` for paired imitation losses and `scripts/context_ablation.py` for context sensitivity.
- GPU kernels dispatch on the backend and supported shapes. Disable individual paths with `SLIPPI_LSTM_PALLAS=0`, `SLIPPI_FFW_PALLAS=0`, `SLIPPI_GDN_PALLAS=0` or `SLIPPI_GDR2_PALLAS=0`. Set these before tracing. Experimental FP8 projections require an explicit `SLIPPI_FP8=1`. Use a compatible CUDA build of JAX for the GPU checks.

```sh
python -m pytest -q tests/{cores,ffw_precision,fp8,gdr2_pallas}_test.py
python -m pytest -q slippi_ai/jax/tests/{lstm_pallas,ffw_pallas,item_sum,embed_lookup}_test.py
```

## Simulator and reinforcement learning

Use the [melee-brute tas branch](https://github.com/Eppie/melee-brute/tree/tas), tested at `aec9b9b8`. Follow its native build and extraction instructions with your own game image. Make its `melee_sim` package importable and set `MSL_DATA_DIR` and `MSL_CORE_LIBRARY` to the extracted data and matching library. The observation layout, damage and pre-frame recording APIs must match that revision.

```sh
python -m pytest -q tests/test_sim_env.py tests/test_{knee,rest,tipper}_reward.py
python -m pytest -q tests/rl_{opponents,pool_rollout}_test.py
```

The recorded Dolphin comparison uses an optional local `SLIPPI_PEACH_TECH_FIXTURE` NPZ containing input and reference arrays. To export a replay with `scripts/sim_replay.py`, supply a raw Slippi 3.18 Gecko list through `SLIPPI_GECKO_LIST`. The writer checks the Stadium freeze patch when transformations are requested.

Start with the [RL configuration](../slippi_ai/jax/rl/run_lib.py) and [launcher](../slippi_ai/jax/rl/scripts/launch_rl.py). Set `actor.use_sim_envs` to use native rollouts. Match the agent delay, rollout length and batch settings. The [opponent archive](../slippi_ai/jax/rl/opponents.py) supports a frozen roster. Knee, tipper and Rest rewards are optional and use the simulator’s damage and stock events.

Leave `rest_oracle_library` unset for normal runs. That experimental rewind helper depends on a specific recording build and a separate native library. The fork does not distribute the helper. Standard Rest tracking works independently.

## Comparing policies

Use trusted checkpoint files. Replace the paths below and use a new output directory for each evaluation. Keep the opponent checkpoint fixed. The panel fixes the opponent, stages, ports and seeds, and the comparison reports paired differences in net stocks per minute.

```sh
python scripts/rl_eval.py create-panel --opponent reference=/models/opponent.pkl --out panel.json
python scripts/rl_eval.py evaluate --panel panel.json --checkpoint /models/baseline.pkl --out baseline.json
python scripts/rl_eval.py evaluate --panel panel.json --checkpoint /models/candidate.pkl --out candidate.json
python scripts/rl_eval.py compare --baseline baseline.json --candidate candidate.json
```

See [validation](../slippi_ai/jax/rl/validation.py) for promotion criteria and [the strength guard](../scripts/rl_strength_guard.py) for recovery from regressions. Use `monitor_rl.py` and `supervise_rl.py` for long runs, `check_rl_checkpoint.py` to validate a saved state and `summarize_rl_profile.py` to inspect a trace. Run those tools from `scripts/` with `--help` to inspect their arguments.
