"""Package model exports and metrics from a training sweep."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import product
import json
from os import link
from pathlib import Path
import re
import sys
import tarfile
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from training.sweep_defaults import (
    DEFAULT_BATCH_SIZES,
    DEFAULT_DATASETS,
    DEFAULT_EXPORT_EPOCHS,
    DEFAULT_RANDOM_SEEDS,
    training_run_dir,
)


RUN_NAME = re.compile(r"([a-z0-9][a-z0-9-]*)-bs([1-9][0-9]*)")
EPOCH_NAME = re.compile(r"model_epoch_([0-9]+)\.pt")
METRICS_FILES = ("metrics.csv", "loss_curves.png")


@dataclass
class Run:
    directory: Path
    dataset: str
    batch_size: int
    training_seed: int
    models: dict[Path, int | None]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("outputs/sweep"))
    parser.add_argument("--archive-dir", type=Path, default=Path("outputs/archives"))
    parser.add_argument("--format", choices=("zip", "tar.gz"), default="zip")
    parser.add_argument("--group-by", nargs="+",
                        choices=("dataset", "batch-size", "training-seed"))
    parser.add_argument("--datasets", nargs="+", help="Only include these datasets.")
    parser.add_argument("--batch-sizes", nargs="+", type=int, help="Only include these batch sizes.")
    parser.add_argument("--random-seeds", nargs="+", type=int, help="Only include these training seeds.")
    parser.add_argument("--epochs", nargs="+", type=int,
                        help="Include only these epochs. The default includes all available exports.")
    parser.add_argument("--dry-run", action="store_true", help="Preview archive names and sizes.")
    args = parser.parse_args()
    if args.epochs is not None and any(epoch < 1 for epoch in args.epochs):
        parser.error("--epochs must contain positive epoch numbers.")
    if args.batch_sizes is not None and any(size < 1 for size in args.batch_sizes):
        parser.error("--batch-sizes must contain positive values.")
    return args


def final_model_epoch(path: Path) -> int | None:
    """Read an unnumbered model's epoch without materializing its weight tensors."""
    import torch

    artifact = torch.load(path, weights_only=True, map_location="meta")
    epoch = artifact.get("completed_epoch") if isinstance(artifact, dict) else None
    return epoch if type(epoch) is int else None


def discover_runs(
    root: Path, datasets: set[str], epochs: set[int], batch_sizes: set[int], seeds: set[int],
) -> list[Run]:
    if not root.is_dir():
        raise ValueError(
            f"Sweep output directory not found: {root.resolve()}\n"
            "Run python -m training.run_sweep first, or pass --sweep-dir "
            "with the directory containing your saved model runs."
        )
    runs = []
    missing = []
    found_datasets = set()
    for dataset_dir in sorted(root.iterdir()):
        match = RUN_NAME.fullmatch(dataset_dir.name)
        if match is None or not dataset_dir.is_dir() or dataset_dir.is_symlink():
            continue
        dataset = match[1]
        batch_size = int(match[2])
        if (datasets and dataset not in datasets) or (batch_sizes and batch_size not in batch_sizes):
            continue
        for directory in sorted(dataset_dir.iterdir()):
            if (not directory.is_dir() or directory.is_symlink()
                    or re.fullmatch(r"-?[0-9]+", directory.name) is None):
                continue
            seed = int(directory.name)
            if seeds and seed not in seeds:
                continue
            found_datasets.add(dataset)
            models: dict[Path, int | None] = {}
            for path in sorted(directory.iterdir()):
                if not path.is_file() or path.is_symlink():
                    continue
                numbered = EPOCH_NAME.fullmatch(path.name)
                if numbered:
                    models[path] = int(numbered[1])
                elif path.name == "model.pt":
                    models[path] = final_model_epoch(path)
            if epochs:
                absent = epochs.difference(models.values())
                if absent:
                    missing.append(f"{directory.relative_to(root)} missing epochs {sorted(absent)}")
                models = {path: epoch for path, epoch in models.items() if epoch in epochs}
            if models:
                runs.append(Run(directory, dataset, batch_size, seed, models))

    if datasets - found_datasets:
        raise ValueError(f"No sweep runs found for: {', '.join(sorted(datasets - found_datasets))}.")
    if missing:
        raise ValueError("Requested models are missing:\n" + "\n".join(missing))
    if not runs:
        raise ValueError(f"No model exports found under {root}.")
    return runs


def archive_contents(runs: list[Run], root: Path) -> tuple[dict[str, Path], bytes]:
    files = {}
    manifest_runs = []
    for run in runs:
        models = {path.relative_to(root).as_posix(): epoch for path, epoch in run.models.items()}
        metrics = [
            path for name in METRICS_FILES if (path := run.directory / name).is_file()
            and not path.is_symlink()
        ]
        run_files = {path.relative_to(root).as_posix(): path for path in [*run.models, *metrics]}
        files.update(run_files)
        manifest_runs.append({
            "dataset": run.dataset,
            "batch_size": run.batch_size,
            "training_seed": run.training_seed,
            "models": [{"file": name, "epoch": epoch} for name, epoch in models.items()],
            "files": list(run_files),
        })
    manifest = json.dumps({"runs": manifest_runs}, indent=2) + "\n"
    return files, manifest.encode("utf-8")


def write_archive(destination: Path, files: dict[str, Path], manifest: bytes, archive_format: str) -> None:
    expected_sizes = {name: path.stat().st_size for name, path in files.items()}
    expected_sizes["manifest.json"] = len(manifest)
    with NamedTemporaryFile(dir=destination.parent, prefix=".sweep-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if archive_format == "zip":
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for name, path in files.items():
                    archive.write(path, name)
                archive.writestr("manifest.json", manifest)
            with ZipFile(temporary) as archive:
                actual_sizes = {member.filename: member.file_size for member in archive.infolist()}
                if archive.testzip() is not None:
                    raise ValueError(f"ZIP integrity check failed for {destination}.")
        else:
            with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
                for name, path in files.items():
                    archive.add(path, arcname=name, recursive=False)
                entry = tarfile.TarInfo("manifest.json")
                entry.size = len(manifest)
                archive.addfile(entry, BytesIO(manifest))
            with tarfile.open(temporary, "r:gz") as archive:
                actual_sizes = {member.name: member.size for member in archive}
        if actual_sizes != expected_sizes:
            raise ValueError(f"Archive members changed while writing {destination}.")
        # Publish the complete archive without replacing an existing file.
        link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def archive_group(dataset: str, batch_size: int, seed: int, group_by: list[str]) -> tuple[str, ...]:
    labels = {"dataset": dataset, "batch-size": f"bs{batch_size}", "training-seed": f"seed{seed}"}
    return tuple(labels[group] for group in dict.fromkeys(group_by))


def archive_path(root: Path, group: tuple[str, ...], archive_format: str) -> Path:
    name = "-".join(("sweep", *(group or ("all",))))
    return root / f"{name}.{archive_format}"


def preview_planned_archives(args: argparse.Namespace) -> None:
    groups: dict[tuple[str, ...], list[Path]] = defaultdict(list)
    for dataset, batch_size, seed in product(
        dict.fromkeys(args.datasets or DEFAULT_DATASETS),
        dict.fromkeys(args.batch_sizes or DEFAULT_BATCH_SIZES),
        dict.fromkeys(args.random_seeds or DEFAULT_RANDOM_SEEDS),
    ):
        group = archive_group(dataset, batch_size, seed, args.group_by or [])
        groups[group].append(training_run_dir(dataset, batch_size, seed))
    print("Planned archives from the sweep settings. Sizes are available after training.")
    epochs = sorted(set(args.epochs or DEFAULT_EXPORT_EPOCHS))
    files = [*(f"model_epoch_{epoch:03d}.pt" for epoch in epochs), *METRICS_FILES]
    print(f"Expected per run: {', '.join(files)}")
    for group, directories in sorted(groups.items()):
        destination = archive_path(args.archive_dir, group, args.format)
        count = len(directories)
        label = "run" if count == 1 else "runs"
        print(f"{destination} | {count} planned {label}")
        for directory in directories:
            print(f"  {directory.as_posix()}/")
        print("  manifest.json")


def preview_saved_members(files: dict[str, Path]) -> None:
    directories: dict[str, list[str]] = defaultdict(list)
    for name in files:
        directory, filename = name.rsplit("/", 1)
        directories[directory].append(filename)
    for directory, filenames in directories.items():
        print(f"  {directory}/  {', '.join(filenames)}")
    print("  manifest.json")


def main() -> int:
    args = parse_args()
    try:
        if args.dry_run:
            if not args.sweep_dir.exists() or (args.sweep_dir.is_dir() and not any(args.sweep_dir.iterdir())):
                preview_planned_archives(args)
                return 0
        runs = discover_runs(
            args.sweep_dir, set(args.datasets or ()), set(args.epochs or ()),
            set(args.batch_sizes or ()), set(args.random_seeds or ()),
        )
        groups: dict[tuple[str, ...], list[Run]] = defaultdict(list)
        for run in runs:
            key = archive_group(run.dataset, run.batch_size, run.training_seed, args.group_by or [])
            groups[key].append(run)

        plans = []
        for key, group in sorted(groups.items()):
            destination = archive_path(args.archive_dir, key, args.format)
            files, manifest = archive_contents(group, args.sweep_dir)
            size = sum(path.stat().st_size for path in files.values()) + len(manifest)
            label = "run" if len(group) == 1 else "runs"
            print(f"{destination} | {len(group)} {label} | {size / 1_000_000:.2f} MB uncompressed")
            if args.dry_run:
                preview_saved_members(files)
            plans.append((destination, files, manifest))
        if args.dry_run:
            return 0

        for destination, _, _ in plans:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"{destination} already exists. Choose a different --archive-dir.")
        args.archive_dir.mkdir(parents=True, exist_ok=True)
        for destination, files, manifest in plans:
            write_archive(destination, files, manifest, args.format)
            print(f"Saved {destination}")
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
