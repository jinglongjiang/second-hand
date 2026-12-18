# Crowd navigation with value-informed pedestrian-reaction lookahead

Code for a SARL-style crowd-navigation study: the main training/evaluation tree, the code behind a short
letter (training, evaluation, statistics, figures, mechanism probe), and ports of external navigation
baselines. **Model weights, training logs, evaluation outputs and manuscripts are not included.**

## Layout

| Path | Content |
|---|---|
| `crowd_nav/`, `crowd_sim/` | Main code: policies (`crowd_nav/policy/`), training (`crowd_nav/train.py`), evaluation (`crowd_nav/test.py`), simulator (`crowd_sim/`). |
| `crowd_nav/configs/`, `*.config` | Env / policy / training configs (`policy-*.config`, `train-full.config`, `q1-*.config`, `r1dyn*.config`). |
| `p0_eval.py` | Evaluation runner for trained checkpoints. |
| `viv/code/` | Code tree used for the letter experiments (same layout as above, plus its config set and unit tests). |
| `viv/mech/` | Value-probe / mechanism analysis (`value_probe.py`, `mech_run.py`, `pool_states.py`, `analyze.py`) and job lists. |
| `viv/stats/` | Statistics and number-consistency checks (`five_seed.py`, `check_numbers.py`). |
| `viv/figs/` | Figure scripts (`make_figs_5seed.py`, `fig_*.py`). |
| `opponents/` | Ports of three external baselines (`src/rgl`, `src/sg`, `src/sicnav`; pinned commits in `COMMIT`, licenses kept), training/evaluation drivers (`train_opp.py`, `eval_opp.py`), and `monitor/` helper scripts. |

## Setup

Python 3.8-3.10, PyTorch, gym, numpy, scipy, matplotlib. The simulator uses Python-RVO2 for ORCA humans.
The baseline ports in `opponents/` additionally need the dependencies of their upstream projects
(see `opponents/*/README.md` and `opponents/vendor.sh`).

## Running

```bash
# train (from crowd_nav/)
cd crowd_nav
python train.py --policy sarl --env_config configs/env.config --policy_config configs/policy.config \
  --train_config configs/train.config --output_dir data/run1 --seed 42 --gpu
# evaluate a trained model
python test.py --policy sarl --model_dir data/run1 --phase test --gpu
# baselines
python ../opponents/train_opp.py --help
python ../opponents/eval_opp.py --help
# statistics / figures (need the evaluation outputs, which are not shipped)
python viv/stats/five_seed.py
python viv/figs/make_figs_5seed.py
```

Script arguments differ between entry points; use `--help` on each. Some scripts under `viv/` and
`opponents/` contain placeholder paths (`/path/to/work`) that must be pointed at your own run directories.
