from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"


@dataclass
class TrainConfig:
    train_dir: Path = DATA_DIR / "bounding_box_train"
    test_dir: Path = DATA_DIR / "bounding_box_test"
    checkpoint_dir: Path = CHECKPOINT_DIR
    num_epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 5e-4
    image_size: int = 256
    val_split: float = 0.2
    num_workers: int = 2
    random_seed: int = 42
    auto_resume: bool = True
    triplet_weight: float = 1.0
    embedding_dim: int = 512
    label_smoothing: float = 0.1
    triplet_margin: float = 0.3


def ensure_directories(config: TrainConfig) -> None:
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
