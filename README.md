# Flow Matching

#### Implementation of the Flow Matching training algorithm based on [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) and [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)

## Setup

### Environment setup

#### Create and activate the virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
```

#### [Install torch and torchvision](https://pytorch.org/get-started/locally/) based on your platform and CPU / GPU

#### Install additional requirements
```bash
pip install -r requirements.txt
```


## Usage

#### See available options
```bash
python -m training.train --help
```

#### Download MNIST and view dims and classes
```bash
python -m training.train --dataset mnist --num-epochs 0 --info
```

#### Run test cases
```bash
python -m python -B -m unittest discover -s tests -v
```

#### Run type checking
```bash
python -m mypy --explicit-package-bases --check-untyped-defs \
    data flow models training tests
```


#### Train on supported datasets with abitrary epochs and resume
``` bash
EPOCHS=5

python -m training.train --dataset mnist --num-epochs "$EPOCHS" --batch-size 64 --resume
python -m training.train --dataset fashion-mnist --num-epochs "$EPOCHS" --batch-size 64 --resume
python -m training.train --dataset cifar10 --num-epochs "$EPOCHS" --batch-size 64 --resume
```

> Datasets downloaded into `data_cache/` by default. Pass --data-dir to change the location, or run python -m training.train --help to see all options
>
> Training uses CUDA when available and falls back to CPU otherwise


#### Run a training sweep

Preview or launch the default 18 jobs. The sweep trains MNIST, Fashion-MNIST,
and CIFAR-10 at batch sizes 32, 64, and 128 with training seeds 0 and 42.
Each job trains for 10 epochs, saves weights at epochs 1, 5, and 10,
and uses split seed 0 and validation batch size 64 across all jobs.

```bash
python -m training.run_sweep --dry-run
python -m training.run_sweep
```

Run a smaller sweep by passing subsets of the datasets, batch sizes, and seeds.

```bash
python -m training.run_sweep --datasets mnist --batch-sizes 32 \
    --random-seeds 0 42 --num-epochs 1
```

The jobs run sequentially. Each run writes a `train.log`, model exports,
and loss metrics under `outputs/sweep/<dataset>-bs<batch-size>/<seed>/`.
Resume checkpoints live under `checkpoints/sweep/` with the same run layout.
Pass `--resume` to continue compatible checkpoints. Already completed jobs
exit without another epoch. Use new checkpoint and output roots for an
independent sweep with different settings.

#### Package sweep outputs

From the repository root, preview the archive names and sizes, then package
the model exports and training metrics. The default source is `outputs/sweep/`
and the default destination is `outputs/archives/`.

```bash
python -m training.export_sweep --dry-run
python -m training.export_sweep --format zip --group-by dataset
python -m training.export_sweep --format tar.gz --group-by dataset batch-size
```

Before model outputs exist, `--dry-run` lists the planned run directories
inside each archive. These are the combinations of dataset, batch size, and
training seed. Once outputs exist, it lists the saved files in each archive
and shows the combined size.

Omit `--group-by` to create one archive. You can also group by
`training-seed` or filter with `--datasets`, `--batch-sizes`, and
`--random-seeds`. The exporter includes all saved
epochs by default. Pass `--epochs 10` to package only epoch 10. If a selected
run is missing that export, the command reports it before writing archives.

Each archive preserves the run directories and includes a `manifest.json`
listing its models and epochs. Use `--sweep-dir` or `--archive-dir` to choose
different roots. Existing archives are protected from being overwritten.

#### Run sampling & visualization experiments

The experiment runner uses CUDA when available, then Apple MPS, then CPU.
Pass `--device cpu`, `--device cuda`, or `--device mps` to select a device.

See available options
```bash
python -m experiments.run_experiments --help
```

Quick dry run (no trained checkpoint required; uses a small untrained U-Net to verify plots)
```bash
python -m experiments.run_experiments --dataset mnist --fast --output-dir outputs/dry_run
```

Generate all figures from a trained model export
```bash
python -m experiments.run_experiments \
    --dataset mnist \
    --model outputs/mnist-bs64/0/model.pt \
    --output-dir outputs/mnist
```

Save selected epochs during a single training run. The run directory contains
`metrics.csv` with training MSE, validation MSE, and seconds per epoch, plus
`loss_curves.png`. Numbered exports include weights and model configuration.
The final epoch is saved as `model.pt` when it is not in `--export-epochs`.
The rolling `checkpoint.pt` stays under `checkpoints/` for resume.

```bash
python -m training.train --dataset mnist --batch-size 64 \
    --num-epochs 10 --export-epochs 1 5 10
```

Compare progress across the saved epochs and generate two optional GIFs
```bash
python -m experiments.run_experiments \
    --dataset mnist \
    --model outputs/mnist-bs64/0/model_epoch_010.pt \
    --epoch-checkpoints outputs/mnist-bs64/0/model_epoch_{001,005,010}.pt \
    --gifs --output-dir outputs/mnist-bs64/0/figures
```

`--gifs` adds a noise-to-image trajectory and an Euler versus Heun animation
with shared starting noise and the same number of model evaluations.

Figures are saved into `outputs/` by default (`class_grid.png`, `seed_comparison.png`, `same_noise_all_classes.png`, `trajectory.png`, `solver_comparison.png`, `ode_inversion.png`, and `epoch_progression.png` when `--epoch-checkpoints` is provided). Pass `--dataset fashion-mnist` or `--dataset cifar10` with the matching checkpoint to run on the other datasets.
