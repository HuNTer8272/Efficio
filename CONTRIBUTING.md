# Contributing to Efficio

Thanks for helping. This page covers what Efficio is for, how the repo is laid out, and the rules every change follows.

## Project scope (v1)

Efficio helps people get more training out of every GPU hour on Google Colab, Kaggle and their own GPUs. The target users are students and individuals on free tiers and personal GPUs.

- On Colab and Kaggle, Efficio makes training faster, wastes less quota and saves progress before the limit hits, so a run can continue after the reset or on the other platform.
- On local GPUs there is no quota. There the benefit is speed, crash safety and help with small-memory GPUs. Never describe Efficio as extending time limits on a local GPU.

Out of scope for v1: company cloud training, AWS/GCP, spot instances, multi-node training and FSDP/DeepSpeed tuning. Please don't open pull requests for these.

Efficio supports PyTorch today. TensorFlow/Keras support is planned. Keep `efficio/interfaces.py`, `efficio/env/detect.py` and the budget and report code free of `torch` imports so that support can reuse them. Torch-specific code belongs in `checkpoint/`, `run.py`, `speed/` and `data/`.

## Repo layout

| Path | What it holds |
|---|---|
| `efficio/interfaces.py` | Shared data objects: `HardwareInfo`, `Budget`, `TrainState` |
| `efficio/run.py` | The `Run` class that ties everything together |
| `efficio/env/` | Platform detection (Colab, Kaggle, local) and GPU detection |
| `efficio/checkpoint/` | Atomic checkpoint save, exact resume, checkpoint modes (exact, light, smallest); `session.py` (`CheckpointSession`) runs resume, saves, uploads, the budget and shutdown-signal stop, and auto-shutdown for `Run` |
| `efficio/storage/` | Checkpoint storage on the Hugging Face Hub or a folder (such as Google Drive), background upload and manifest |
| `efficio/budget/shutdown.py` | Colab auto-shutdown (the budget stop itself is in `efficio/checkpoint/session.py`) |
| `efficio/speed/` | DataLoader tuning, channels_last, GPU data pipeline, GPU augmentation, out-of-memory recovery with micro-batches (`batch_size.py`, used by `Run.backward_batch`), multi-GPU training (`multigpu.py`: `launch()`, splitting batches across processes, the stop agreement) |
| `efficio/data/` | Image cache for large image datasets |
| `efficio/report/` | Profiler and end-of-run report |
| `efficio/adapters/` | Hugging Face Trainer and PyTorch Lightning callbacks; they share `CheckpointSession` with `Run` |
| `efficio/preflight.py` and other modules marked "Planned" | Planned features; any name used in them raises `NotImplementedError` |
| `docs/` | Documentation: the troubleshooting guide and design notes for planned features |
| `examples/` | Small runnable examples |
| `benchmarks/` | Baseline vs Efficio comparisons and their results |
| `tests/` | pytest tests (CPU only, so they run in CI) |

## Install and run the tests

```bash
git clone https://github.com/HuNTer8272/Efficio.git
cd Efficio
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

The tests run on CPU. Features that need a GPU must also be checked on Colab or Kaggle before they are marked Available in the README; `python benchmarks/verify_gpu_features.py` runs the release checks on a GPU.

### Pre-commit hooks (optional)

The repo has a `.pre-commit-config.yaml` that runs `ruff check --fix` and `ruff format` on the files you commit, with the settings from `pyproject.toml`. To use it:

```bash
pip install pre-commit
pre-commit install
```

Run `pre-commit run --all-files` to check everything once. The repo is formatted with `ruff format`, and CI fails if a file isn't. To fix formatting by hand, run `ruff format .`.

CI runs `ruff check .` and `pytest -q` on Ubuntu, Windows and macOS (Python 3.10, 3.11 and 3.12). The Ubuntu `test` job also runs `ruff format --check .`.

## Branches and pull requests

1. Branch from an up-to-date `main`: `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>`, `ci/<short-name>`, `style/<short-name>` or `release/<version>`.
2. Keep each pull request focused on one change.
3. Before opening a pull request:
   - `ruff check .`, `ruff format --check .` and `pytest -q` pass (CI runs the lint and the tests on Ubuntu, Windows and macOS with Python 3.10, 3.11 and 3.12, and the format check on Ubuntu).
   - New features have tests. Changed behavior has updated tests.
   - README feature statuses are accurate. A feature is **Available** only after it has been verified on a GPU; until then it is marked **Available, needs GPU verification**.
   - User-facing changes are listed in `CHANGELOG.md`.
4. Another maintainer reviews the pull request before it is merged into `main`.
5. Don't force-push `main`. Ask the other maintainer first if history ever has to be rewritten.

## Commit rules

- Commits are authored by the people who wrote the change, using their own name and email in `git config`.
- Write messages that describe the change: a short summary line, then details if needed.
- Credit only human authors. No co-author trailers or "generated with" lines that credit software tools, in commits, pull request titles, pull request descriptions or comments.
- Never commit `.venv/`, `data/`, `efficio_checkpoints/`, caches, build output or secrets. Never put tokens or passwords in code, notebooks or configs.

## Shared interfaces

`efficio/interfaces.py` is the contract between the maintainers. Change it only when both maintainers have agreed, and make the change together in one pull request.

## Benchmarks

- Baseline scripts (`benchmarks/*_baseline.py`) stay plain PyTorch with no Efficio features. Never "optimize" a baseline. If a setting must change for fairness (for example where the data is stored), change it the same way in both scripts.
- Never invent or estimate benchmark numbers. Only report measured results, commit the result JSON files from `benchmarks/results/`, and state the limits of each result (single runs, warm caches and so on).

## Cloning in Colab or Kaggle notebooks

The repo is public, so cloning needs no token:

```bash
git clone https://github.com/HuNTer8272/Efficio.git
```

Never put a token in a clone URL or in `.git/config`. Kaggle publishes `/kaggle/working` when you save a version, so a token left there would be published. Before sharing a notebook or its output, search it for `github_pat_` and `ghp_`.
