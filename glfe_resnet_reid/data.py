from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
from typing import Dict, List, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import TrainConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def extract_person_id(path: str | Path) -> str:
    return Path(path).name[:4]


def collect_image_paths(directory: str | Path) -> List[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset folder not found: {directory}")

    paths = [path for path in sorted(directory.glob("*")) if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not paths:
        raise FileNotFoundError(f"No images found in {directory}")
    return paths


def build_label_map(image_paths: Sequence[str | Path]) -> Dict[str, int]:
    person_ids = sorted({extract_person_id(path) for path in image_paths})
    return {person_id: index for index, person_id in enumerate(person_ids)}


def split_by_identity(
    image_paths: Sequence[str | Path],
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in image_paths:
        grouped[extract_person_id(path)].append(Path(path))

    rng = random.Random(seed)
    train_paths: List[Path] = []
    val_paths: List[Path] = []

    for paths in grouped.values():
        shuffled = paths.copy()
        rng.shuffle(shuffled)

        if len(shuffled) == 1:
            train_paths.extend(shuffled)
            continue

        split_index = int(round(len(shuffled) * (1.0 - val_split)))
        split_index = max(1, min(split_index, len(shuffled) - 1))
        train_paths.extend(shuffled[:split_index])
        val_paths.extend(shuffled[split_index:])

    if not val_paths and len(train_paths) > 1:
        val_paths.append(train_paths.pop())

    return train_paths, val_paths


def build_transforms(image_size: int, train: bool = True):
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                transforms.RandomCrop(image_size, padding=16),
                transforms.ToTensor(),
                transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.33)),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
        ]
    )


class FlatReIDDataset(Dataset):
    def __init__(self, image_paths: Sequence[str | Path], label_map: Dict[str, int], transform=None):
        self.paths = [Path(path) for path in image_paths]
        self.label_map = label_map
        self.transform = transform
        self.classes = [person_id for person_id, _ in sorted(label_map.items(), key=lambda item: item[1])]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.label_map[extract_person_id(path)]
        return image, label


def build_dataloaders(config: TrainConfig):
    all_paths = collect_image_paths(config.train_dir)
    label_map = build_label_map(all_paths)
    train_paths, val_paths = split_by_identity(all_paths, val_split=config.val_split, seed=config.random_seed)

    train_dataset = FlatReIDDataset(train_paths, label_map, build_transforms(config.image_size, train=True))
    val_dataset = FlatReIDDataset(val_paths, label_map, build_transforms(config.image_size, train=False))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, label_map, train_dataset, val_dataset
