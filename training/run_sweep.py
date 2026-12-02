"""Run a Cartesian product of flow-matching training jobs sequentially."""

import argparse
from itertools import product
from pathlib import Path
import shlex
import subprocess
import sys

from data.datasets import DATASET_CLASSES
from training.sweep_defaults import (
    DEFAULT_BATCH_SIZES,
    DEFAULT_DATASETS,
    DEFAULT_EXPORT_EPOCHS,
    DEFAULT_RANDOM_SEEDS,
    training_run_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_CLASSES,
                        default=DEFAULT_DATASETS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--random-seeds", nargs="+", type=int, default=DEFAULT_RANDOM_SEEDS)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--export-epochs", nargs="+", type=int,
                        help="Epoch snapshots to save. Defaults to 1, 5, and 10 within the run.")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/sweep"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sweep"))
    parser.add_argument("--resume", action="store_true", help="Continue compatible saved runs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the jobs without starting them.")
    args = parser.parse_args()

    if args.num_epochs < 1 or args.val_batch_size < 1 or any(size < 1 for size in args.batch_sizes):
        parser.error("Epoch count and batch sizes must be positive.")
    if args.checkpoint_interval < 0:
        parser.error("--checkpoint-interval must be zero or greater.")
    if args.export_epochs is None:
        args.export_epochs = [epoch for epoch in DEFAULT_EXPORT_EPOCHS if epoch <= args.num_epochs]
    elif any(not 1 <= epoch <= args.num_epochs for epoch in args.export_epochs):
        parser.error("--export-epochs must be between 1 and --num-epochs.")
    return args


def main() -> int:
    args = parse_args()

    # compute the Cartesian product of datasets, batch sizes, and random seeds
    combinations = list(product(
        dict.fromkeys(args.datasets),
        dict.fromkeys(args.batch_sizes),
        dict.fromkeys(args.random_seeds),
    ))

    shared_flags = [
        "--num-epochs", str(args.num_epochs),
        "--split-seed", str(args.split_seed),
        "--val-fraction", str(args.val_fraction),
        "--val-batch-size", str(args.val_batch_size),
        "--learning-rate", str(args.learning_rate),
        "--base-channels", str(args.base_channels),
        "--emb-dim", str(args.emb_dim),
        "--checkpoint-interval", str(args.checkpoint_interval),
        "--data-dir", str(args.data_dir),
        "--checkpoint-dir", str(args.checkpoint_dir),
        "--output-dir", str(args.output_dir),
        "--export-epochs", *map(str, args.export_epochs),
    ]
    if args.resume:
        shared_flags.append("--resume")

    print(f"Training jobs: {len(combinations)}", flush=True)
    jobs = []
    conflicts = []
    for dataset, batch_size, seed in combinations:
        run_dir = training_run_dir(dataset, batch_size, seed)
        checkpoint = args.checkpoint_dir / run_dir / "checkpoint.pt"
        output = args.output_dir / run_dir
        log_path = output / "train.log"
        command = [
            sys.executable, "-u", "-m", "training.train",
            "--dataset", dataset, "--batch-size", str(batch_size), "--random-seed", str(seed),
            *shared_flags,
        ]

        jobs.append((run_dir, log_path, command))

        if args.dry_run:
            print(f"{shlex.join(command)} > {shlex.quote(str(log_path))} 2>&1")
        elif not args.resume and (checkpoint.exists() or output.exists()):
            conflicts.append(f"{run_dir}: a checkpoint or output directory already exists.")
        elif args.resume and not checkpoint.is_file() and output.is_dir():
            if any(path != log_path for path in output.iterdir()):
                conflicts.append(f"{run_dir}: outputs exist, but the resume checkpoint is missing.")

    if args.dry_run:
        return 0
    if conflicts:
        print("\n".join(conflicts), file=sys.stderr)
        print("Use --resume with the original settings or choose new checkpoint and output roots.",
              file=sys.stderr)
        return 1

    failures = []
    for index, (run_dir, log_path, command) in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {run_dir} → {log_path}", flush=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a" if args.resume else "w", encoding="utf-8") as log:
            log.write(f"\n$ {shlex.join(command)}\n")
            log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            failures.append((run_dir, result.returncode, log_path))

    print(f"Sweep finished. {len(jobs) - len(failures)} succeeded, {len(failures)} failed.")
    for run_dir, code, log_path in failures:
        print(f"{run_dir} exited with code {code}. See {log_path}.", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nSweep interrupted. Use --resume to continue saved runs.", file=sys.stderr)
        raise SystemExit(130) from None
