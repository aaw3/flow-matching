import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms  # type: ignore[import-untyped]
from dataclasses import dataclass

DATASET_CLASSES = {
    "mnist": datasets.MNIST,
    "fashion-mnist": datasets.FashionMNIST,
    "cifar10": datasets.CIFAR10,
}

Sample = tuple[torch.Tensor, int]  # (image, class label)

@dataclass(frozen=True)
class DatasetInfo:
    channels: int
    height: int
    width: int
    num_classes: int
    class_names: tuple[str, ...]

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return self.channels, self.height, self.width

def get_dataset_info(dataset: Dataset[Sample]) -> DatasetInfo:
    image, _ = dataset[0]
    channels, height, width = image.shape

    classes = getattr(dataset, "classes", None)
    if classes is None:
        raise ValueError("Dataset does not have a 'classes' attribute.")

    return DatasetInfo(
        channels=channels,
        height=height,
        width=width,
        num_classes=len(classes),
        class_names=tuple(classes),
    )


def _scale_pixels(image: torch.Tensor) -> torch.Tensor:
    """Scale pixel values from [0, 1] to [-1, 1]."""
    return 2.0 * image - 1.0

def load_dataset(dataset_name: str, data_dir: str, *, train=True, download=True) -> Dataset[Sample]:
    """Load a dataset by name."""
    if dataset_name not in DATASET_CLASSES:
        raise ValueError(f"Dataset {dataset_name} is not supported.")
    
    dataset_class = DATASET_CLASSES[dataset_name]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(_scale_pixels)
    ])
    
    # Load the dataset
    dataset = dataset_class(root=data_dir, train=train, download=download, transform=transform)
    
    return dataset



def split_dataset(
    dataset: Dataset[Sample], *, val_fraction=0.1, random_seed=0) -> tuple[Subset[Sample], Subset[Sample]]:
    """Split a dataset into training and validation sets."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be between 0 and 1.")
    
    # set generator seed
    generator = torch.Generator().manual_seed(random_seed)

    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [1 - val_fraction, val_fraction], generator=generator)

    return train_dataset, val_dataset
