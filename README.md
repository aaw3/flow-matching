# Flow Matching

#### Implementation of the Flow Matching training algorithm based on [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) and [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)

## Setup

### Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
```

#### [Install torch and torchvision](https://pytorch.org/get-started/locally/) based on your platform and CPU / GPU

## Usage

#### See available options
```bash
python -m training.train --help
```

#### Download MNIST and view dims and classes
```bash
python -m training.train --dataset mnist --num-epochs 0 --info
```

#### Train on supported datasets with abitrary epochs and resume
``` bash
EPOCHS=5

python -m training.train --dataset mnist --num-epochs "$EPOCHS" --batch-size 64 --resume
python -m training.train --dataset fashion-mnist --num-epochs "$EPOCHS" --batch-size 64 --resume
python -m training.train --dataset cifar10 --num-epochs "$EPOCHS" --batch-size 64 --resume
```

> Datasets downloadd into `data_cache/` by default. Pass --data-dir to change the location, or run python -m training.train --help to see all options
>
> Training uses CUDA when available and falls back to CPU otherwise