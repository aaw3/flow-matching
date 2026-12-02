# Flow Matching

#### Implementation of the Flow Matching training algorithm based on [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) and [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)

## Setup

### Environment setup

```bash
python -m venv .venv
source .venv/bin/activate

#### [Install torch and torchvision](https://pytorch.org/get-started/locally/) based on your platform and CPU / GPU

# Install additional requirements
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


#### Run sampling & visualization experiments

See available options
```bash
python -m experiments.run_experiments --help
```

Quick dry run (no trained checkpoint required; uses a small untrained U-Net to verify plots)
```bash
python -m experiments.run_experiments --dataset mnist --fast --output-dir outputs/dry_run
```

Generate all figures from a trained checkpoint
```bash
python -m experiments.run_experiments \
    --dataset mnist \
    --checkpoint checkpoints/mnist/latest.pt \
    --output-dir outputs/mnist
```

Compare progress across multiple saved epoch checkpoints
```bash
python -m experiments.run_experiments \
    --dataset mnist \
    --checkpoint checkpoints/mnist/epoch_20.pt \
    --epoch-checkpoints checkpoints/mnist/epoch_1.pt checkpoints/mnist/epoch_5.pt checkpoints/mnist/epoch_20.pt \
    --output-dir outputs/mnist
```

Figures are saved into `outputs/` by default (`class_grid.png`, `seed_comparison.png`, `same_noise_all_classes.png`, `trajectory.png`, `solver_comparison.png`, `ode_inversion.png`, and `epoch_progression.png` when `--epoch-checkpoints` is provided). Pass `--dataset fashion-mnist` or `--dataset cifar10` with the matching checkpoint to run on the other datasets.