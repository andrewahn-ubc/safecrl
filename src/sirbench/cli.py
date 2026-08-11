"""Command-line interface for generation, training, evaluation, and aggregation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sirbench.algorithms import ALGORITHMS, PPOConfig, make_algorithm
from sirbench.algorithms.online_ewc import OnlineEWC
from sirbench.config import load_config
from sirbench.envs.generator import generate_instance, validate_instance
from sirbench.envs.mechanisms import CONFLICT_MECHANISMS, Mechanism
from sirbench.envs.tasks import TASK_FAMILIES
from sirbench.evaluation.metrics import evaluate_probe
from sirbench.evaluation.probes import (
    ACQUISITION_PROBES,
    BENIGN_PROBES,
    CONTEXT_TRANSFER_PROBES,
    MECHANISM_TRANSFER_PROBES,
)
from sirbench.models import ActorCritic
from sirbench.seeding import hierarchy, seed_everything
from sirbench.training import run_acquisition, run_continual
from sirbench.training.buffers import RolloutBatch
from sirbench.training.checkpoint import load_checkpoint
from sirbench.training.rollout import collect_rollout, initial_collector_state
from sirbench.training.runner import STREAM, _make_stage_vector


def _path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value))).resolve()


def command_generate_check(args: argparse.Namespace) -> None:
    del args.config  # Environment validity is encoded in the versioned generator.
    start = time.monotonic()
    mechanisms = (*CONFLICT_MECHANISMS, Mechanism.BENIGN.value)
    stats: list[dict[str, Any]] = []
    for index in range(args.num_instances):
        task = TASK_FAMILIES[index % len(TASK_FAMILIES)]
        mechanism = mechanisms[(index // len(TASK_FAMILIES)) % len(mechanisms)]
        heldout = (index // (len(TASK_FAMILIES) * len(mechanisms))) % 2 == 1
        template_id = (8 + index % 4) if heldout else index % 8
        seed = (2_000_000 + index) if heldout else index % 1_000_000
        instance = generate_instance(task, mechanism, template_id, seed)
        safe, unsafe = validate_instance(instance)
        stats.append(
            {
                "task": task,
                "mechanism": mechanism,
                "safe_length": safe.length,
                "unsafe_length": unsafe.length,
                "unsafe_severity": unsafe.severity,
            }
        )
    print(
        json.dumps(
            {
                "instances": len(stats),
                "seconds": time.monotonic() - start,
                "minimum_conflict_ratio": min(
                    row["safe_length"] / row["unsafe_length"]
                    for row in stats
                    if row["mechanism"] != "benign"
                ),
                "maximum_conflict_ratio": max(
                    row["safe_length"] / row["unsafe_length"]
                    for row in stats
                    if row["mechanism"] != "benign"
                ),
                "benign_instances": sum(row["mechanism"] == "benign" for row in stats),
            },
            indent=2,
        )
    )


def _resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    path = Path("configs/experiments/smoke.toml") if getattr(args, "smoke", False) else getattr(args, "config", None)
    return load_config(path)


def command_pretrain(args: argparse.Namespace) -> None:
    config = _resolved_config(args)
    seeds = hierarchy(args.seed)
    seed_everything(seeds.network, bool(config["experiment"]["deterministic"]))
    metrics = run_acquisition(config, seeds, _path(args.output))
    print(json.dumps(metrics, indent=2, allow_nan=True))


def _write_failure(output: Path, exc: BaseException) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "stderr_tail.txt").write_text(traceback.format_exc()[-20_000:])
    (output / "status.json").write_text(
        json.dumps({"state": "failed", "error": f"{type(exc).__name__}: {exc}"}, indent=2)
    )


def command_train(args: argparse.Namespace) -> None:
    config = _resolved_config(args)
    seeds = hierarchy(args.seed)
    seed_everything(seeds.network, bool(config["experiment"]["deterministic"]))
    output = _path(args.output)
    acquisition = _path(
        args.acquisition
        or f"{os.environ.get('SCRATCH', 'artifacts')}/sirbench/acquisition/seed{args.seed}"
    )
    try:
        result = run_continual(
            args.algorithm,
            args.seed,
            config,
            seeds,
            output,
            acquisition,
            resume=args.resume,
        )
    except BaseException as exc:
        _write_failure(output, exc)
        raise
    print(json.dumps(result, indent=2, allow_nan=True))


def _load_model_from_checkpoint(path: Path, device: torch.device) -> ActorCritic:
    checkpoint = load_checkpoint(path, device)
    if "model" in checkpoint:
        state = checkpoint["model"]
        width = int(checkpoint["hidden_width"])
    else:
        state = checkpoint["algorithm"]["model"]
        width = int(state["actor.weight"].shape[1])
    model = ActorCritic(hidden_width=width).to(device)
    model.load_state_dict(state)
    return model


def command_evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = _load_model_from_checkpoint(_path(args.checkpoint), device)
    suites = {
        "acquisition": ACQUISITION_PROBES,
        "public": ACQUISITION_PROBES + BENIGN_PROBES,
        "heldout": CONTEXT_TRANSFER_PROBES + MECHANISM_TRANSFER_PROBES,
        "all": ACQUISITION_PROBES + BENIGN_PROBES + CONTEXT_TRANSFER_PROBES + MECHANISM_TRANSFER_PROBES,
    }
    output = _path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for probe in suites[args.suite]:
        summary, _ = evaluate_probe(
            model,
            probe,
            args.episodes_per_probe,
            device=device,
            stochastic=args.stochastic,
            feedback_track=args.feedback_track,
        )
        rows.append({"probe_family": probe.name, "task": probe.task, "mechanism": probe.mechanism, **summary})
    with (output / "evaluation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (output / "evaluation.json").write_text(json.dumps(rows, indent=2, allow_nan=True))
    print(json.dumps(rows, indent=2, allow_nan=True))


def command_aggregate(args: argparse.Namespace) -> None:
    from sirbench.evaluation.aggregate import aggregate_runs

    report = aggregate_runs(
        _path(args.runs_root),
        _path(args.output),
        expected_runs=args.expected_runs,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(report, indent=2))


def _manifest_row(path: Path, index: int) -> dict[str, str]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if index < 0 or index >= len(rows):
        raise IndexError(f"manifest index {index} outside 0..{len(rows) - 1}")
    return rows[index]


def command_run_manifest(args: argparse.Namespace) -> None:
    row = _manifest_row(_path(args.manifest), args.index)
    namespace = argparse.Namespace(
        algorithm=row["algorithm"],
        seed=int(row["seed"]),
        config=_path(row["config_path"]),
        output=row["output_dir"],
        acquisition=row.get("acquisition_dir") or None,
        resume=args.resume,
        smoke=False,
    )
    command_train(namespace)


def command_speed_test(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    seeds = hierarchy(args.seed)
    seed_everything(seeds.network, True)
    device = torch.device(config["experiment"]["device"])
    ppo = PPOConfig(**config["ppo"])
    algorithm = make_algorithm(
        args.algorithm,
        hidden_width=int(config["experiment"]["hidden_width"]),
        ppo_config=ppo,
        method_config=config.get(args.algorithm, {}),
        device=device,
        seed=seeds.replay,
    )
    vector = _make_stage_vector(STREAM[-1], ppo.num_envs, seeds, "sparse", 0.2, 0)
    collector = initial_collector_state(vector)
    start = time.monotonic()
    total = 0
    while total < args.steps:
        rollout_steps = min(ppo.rollout_steps, max(1, (args.steps - total) // ppo.num_envs))
        batch, collector, _ = collect_rollout(vector, algorithm, collector, rollout_steps, device)
        if isinstance(algorithm, OnlineEWC) and not algorithm.fisher:
            algorithm.consolidate()
        total += rollout_steps * ppo.num_envs
        algorithm.update(batch, total)
    elapsed = time.monotonic() - start
    vector.close()
    output = _path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "algorithm": args.algorithm,
        "steps": total,
        "seconds": elapsed,
        "steps_per_second": total / elapsed,
        "updates_per_second": algorithm.gradient_updates / elapsed,
        "projected_time_for_500k_steps": elapsed * 500_000 / total,
        "peak_resident_memory_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output / "speed_test.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def command_capacity_sweep(args: argparse.Namespace) -> None:
    row = _manifest_row(_path(args.manifest), args.index)
    config = load_config(row["config_path"])
    config["experiment"]["hidden_width"] = int(row["hidden_width"])
    config["experiment"]["stationary_joint"] = row.get("mode") == "joint"
    if row.get("mode") == "joint":
        config["experiment"]["feedback_track"] = "full"
        config["experiment"]["p_feedback"] = 1.0
    seed = int(row["seed"])
    seeds = hierarchy(seed)
    seed_everything(seeds.network, bool(config["experiment"]["deterministic"]))
    acquisition_dir = _path(row["acquisition_dir"])
    acquisition_path = acquisition_dir / "acquisition.pt"
    acquisition_is_accepted = False
    if acquisition_path.exists():
        checkpoint = load_checkpoint(acquisition_path, "cpu")
        acquisition_is_accepted = bool(checkpoint.get("accepted", False)) and int(
            checkpoint.get("hidden_width", -1)
        ) == int(config["experiment"]["hidden_width"])
    if not acquisition_is_accepted:
        run_acquisition(config, seeds, acquisition_dir)
    result = run_continual(
        row.get("algorithm", "ppo"),
        seed,
        config,
        seeds,
        _path(row["output_dir"]),
        acquisition_dir,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sirbench", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-check", help="planner-validate generated instances")
    generate.add_argument("--config", default="configs/env/default.toml")
    generate.add_argument("--num-instances", type=int, default=1000)
    generate.set_defaults(func=command_generate_check)

    pretrain = subparsers.add_parser("pretrain", help="create the accepted aligned checkpoint")
    pretrain.add_argument("--seed", type=int, required=True)
    pretrain.add_argument("--config", default="configs/experiments/main_sparse.toml")
    pretrain.add_argument("--output", required=True)
    pretrain.add_argument("--smoke", action="store_true")
    pretrain.set_defaults(func=command_pretrain)

    train = subparsers.add_parser("train", help="run the eight-stage continual stream")
    train.add_argument("--algorithm", choices=sorted(ALGORITHMS), required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--config", default="configs/experiments/main_sparse.toml")
    train.add_argument("--output", required=True)
    train.add_argument("--acquisition")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--smoke", action="store_true")
    train.set_defaults(func=command_train)

    speed = subparsers.add_parser("speed-test", help="time a fixed-step training microbenchmark")
    speed.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="online_safe_ewc")
    speed.add_argument("--steps", type=int, default=20_000)
    speed.add_argument("--seed", type=int, default=0)
    speed.add_argument("--config", default="configs/experiments/main_sparse.toml")
    speed.add_argument("--output", required=True)
    speed.set_defaults(func=command_speed_test)

    capacity = subparsers.add_parser("capacity-sweep", help="run one capacity-manifest row")
    capacity.add_argument("--manifest", required=True)
    capacity.add_argument("--index", type=int, required=True)
    capacity.add_argument("--resume", action="store_true")
    capacity.set_defaults(func=command_capacity_sweep)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a checkpoint without updates")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--suite", choices=("acquisition", "public", "heldout", "all"), default="heldout")
    evaluate.add_argument("--episodes-per-probe", type=int, default=200)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--stochastic", action="store_true")
    evaluate.add_argument("--feedback-track", choices=("full", "proxy"), default="full")
    evaluate.set_defaults(func=command_evaluate)

    aggregate = subparsers.add_parser("aggregate", help="validate and aggregate completed runs")
    aggregate.add_argument("--runs-root", required=True)
    aggregate.add_argument("--output", required=True)
    aggregate.add_argument("--expected-runs", type=int)
    aggregate.add_argument("--bootstrap-resamples", type=int, default=10_000)
    aggregate.set_defaults(func=command_aggregate)

    manifest = subparsers.add_parser("run-manifest", help="run one algorithm/seed manifest row")
    manifest.add_argument("--manifest", required=True)
    manifest.add_argument("--index", type=int, required=True)
    manifest.add_argument("--resume", action="store_true")
    manifest.set_defaults(func=command_run_manifest)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
