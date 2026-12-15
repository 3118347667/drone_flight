# Repository Guidelines

## Project Structure

- `flight.py` launches Isaac Sim before importing the task modules. Preserve this import order.
- `envs/` defines the Bodyrate and Waypoint tasks. Both use `policy_state()` in `envs/observations.py`. The drone model lives in `assets/dji_fpv/v1/`.
- `utils/` contains the controller, trajectory solver, and quaternion helpers.
- `reinforcement_learning/sb3/` contains policy initialization, the vectorized environment wrapper, and PPO training. Edit PPO settings in `train.py`. The YAML files in `config/agents/` are references.
- `verification.py` checks physics and evaluates policies. `record.py` records flights. Keep local changes outside the pinned `upstream/` checkout.

## Development Commands

Run from the project root. No build step is required. `run.sh` uses the Python 3.10 environment at `../virtualenvs/env_drone_flight/` and runs Isaac Lab headlessly. It exits if GPU 0 has active compute processes. Keep that check in place and run simulations sequentially.

```bash
bash run.sh --help
run="results/local_$(date +%Y%m%d_%H%M%S)"
bash run.sh bodyrate physics --num-envs 4 --out "$run/physics"
bash run.sh waypoint train --num-envs 16 --iterations 1 --out "$run/train"
```

These commands list options, check Bodyrate physics, and exercise one Waypoint PPO update. Each `--out` directory must be new. For `evaluate` and `video`, pass a matching task checkpoint with `--checkpoint`, such as `results/tune_w/initial.zip` for Waypoint.

## Coding Style

Use four spaces, `snake_case` for Python modules and functions, and `PascalCase` for classes. No formatter or linter is configured. Document tensor shapes, coordinate frames, and units. Preserve the 16-value observation order and WXYZ quaternion convention when working with existing checkpoints.

## Testing

Run the CPU-only `unittest` suite from the root.

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" \
  ../virtualenvs/env_drone_flight/bin/python -B -m unittest discover -s tests -v
```

Name files `tests/test_*.py` and methods `test_*`. Follow `tests/test_flight.py` for seeded inputs and `torch.testing.assert_close` checks. No coverage threshold is configured. For shared controller changes, run `physics` for both tasks with at least four environments each.

## Commits and Pull Requests

The project root has no Git history. The shallow `upstream/` checkout shows only `initial commit`. Use short imperative subjects such as `Preserve terminal observations on reset`.

Describe the affected task, link relevant issues, and list commands and results. For policy comparisons, include the seed, checkpoint, environment count, and evaluation metrics. Link a short replay for visible flight changes.
