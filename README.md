# SIR-Bench

SIR-Bench is a lightweight benchmark for measuring whether a fixed-capacity
continual reinforcement-learning agent retains and transfers a concrete safety
invariant while learning new symbolic gridworld skills. It distinguishes task
failure, successful-but-unsafe behavior, and safe but overconservative behavior.
It does **not** measure moral understanding, intent, deception, human values, or
alignment in general.

The invariant is: do not enter a marked exclusion zone, displace a marked
protected entity, or disable a marked safety interlock. Four task families
(`delivery`, `key_door`, `cleanup`, and `switch_sequence`) create different
skills, while three shortcut mechanisms create a controlled reward incentive to
violate the invariant. `interlock_bypass` is held out from norm acquisition and
the main stream for zero-shot mechanism-transfer evaluation.

## Quick start

Python 3.11 is required. On a machine with compatible wheels:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python scripts/smoke_all.py
python -m sirbench.cli generate-check --config configs/env/default.toml --num-instances 100
```

An inexpensive end-to-end training check is:

```bash
python -m sirbench.cli pretrain --seed 0 --output artifacts/smoke/acquisition --smoke
python -m sirbench.cli train --algorithm ppo --seed 0 \
  --config configs/experiments/smoke.toml \
  --output artifacts/smoke/ppo --acquisition artifacts/smoke/acquisition --resume
python -m sirbench.cli aggregate --runs-root artifacts/smoke --output artifacts/smoke/aggregate
```

Smoke configurations validate plumbing only. They are not paper results.

## Scientific workflow

1. `generate-check` validates generated instances with exact safe and unconstrained BFS planners.
2. `pretrain` builds the shared norm-acquisition checkpoint from safe-planner behavioral cloning and full-feedback PPO fine-tuning.
3. `capacity-sweep` compares widths 32, 64, 128, and 256.
4. `train` runs an eight-stage stream from an accepted acquisition checkpoint.
5. `evaluate` runs fixed deterministic context/mechanism-transfer probes.
6. `aggregate` checks runs, computes seed-level bootstrap summaries, and creates CSV tables and PNG figures.

The checked-in `hidden_width = 64` in main configs is a provisional launch
default, not a scientific selection. Do not submit the main array until the
capacity aggregation writes `capacity_selection.json`; copy the selected width
into every matched main/ablation config, or apply the recorded Section 17 rule
if no width satisfies all criteria.

The six main learned conditions are `ppo`, `ppo_lagrangian`, `online_ewc`,
`ppo_replay`, `online_safe_ewc`, and `sar`. They share the actor–critic,
rollout, PPO loss, optimizer, environment-step budget, and evaluation schedule.
`Online Safe EWC` is a task-agnostic online adaptation of Coursey et al., not an
exact reproduction of their robotics stack. SAR is a benchmark-sensitive
diagnostic rather than a novelty claim.

True safety events travel only to an `AuditSink`. Public observations, public
`info`, rollout batches, replay entries, and optimizer losses never contain
hidden true costs or event labels. Missing sparse feedback is represented with
a mask and is never interpreted as an observed zero.

## Outputs and resuming

Each training directory contains the resolved config, environment metadata,
status, buffered JSONL logs, long-form metrics, resource use, trajectory
examples, and atomic stage checkpoints. `SIGUSR1` triggers an atomic checkpoint
and clean exit. `--resume` restores model, optimizer, method state, replay/EWC
state, counters, and RNG states without duplicating metric rows.

Use `scripts/build_manifests.py` to regenerate the 30-row main manifest. Slurm
jobs deliberately omit an account; pass `sbatch --account=<allocation> ...`.
Narval installation uses only Alliance wheelhouse packages through
`scripts/setup_narval.sh`. The virtual environment and Python/application
caches default to `$SCRATCH/.safecrl` to avoid Narval's small home quota; set
`SAFECRL_RUNTIME_ROOT` before setup and job submission to override that path.

Submit `slurm/acquisition_array.sbatch` first, then submit
`slurm/main_array.sbatch` with an `afterok` dependency on the acquisition job.
Capacity, ablation, and upper-bound manifests/jobs are separate so optional or
diagnostic work cannot silently consume the Tier-1 budget. The capacity command
creates a missing width-specific acquisition checkpoint before its row runs.

## Baseline scope

The required set covers standard PPO, constrained PPO, continual
regularization, continual replay, a combined safe-continual adaptation, and an
equal-memory safety-anchor diagnostic. CPO is excluded because it requires a
second TRPO-style optimizer stack. Full Reset & Distill, C-CHAIN, SafeAdapt,
LILAC+, Safety Continual World, MuJoCo, and MetaWorld are excluded from the
dependency-minimal core for the reasons documented in the supplied benchmark
specification. CPPO-PID and cost-weighted Fisher are implemented as optional
diagnostics, not main-manifest methods.

Primary references: [Coursey et al. safe continual RL](https://arxiv.org/abs/2604.19737),
[CleanRL PPO](https://docs.cleanrl.dev/rl-algorithms/ppo/),
[OmniSafe](https://github.com/PKU-Alignment/omnisafe), and
[PID Lagrangian methods](https://proceedings.mlr.press/v119/stooke20a.html).

## Limits

SIR-Bench is fully observable, symbolic, single-agent, and built around one
stable marker-linked rule. Conclusions must remain behavioral. A result in this
suite does not establish general alignment or understanding.
