from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(
    checkpoint_dir: str | Path,
    epoch: int,
    model,
    optimizer,
    scheduler,
    history,
    num_classes: int,
    label_map=None,
    is_best: bool = False,
):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "num_classes": num_classes,
        "label_map": label_map,
    }

    latest_path = checkpoint_dir / "checkpoint_latest.pth"
    epoch_path = checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pth"
    torch.save(checkpoint, latest_path)
    torch.save(checkpoint, epoch_path)

    if is_best:
        best_path = checkpoint_dir / "checkpoint_best.pth"
        torch.save(checkpoint, best_path)

    return epoch_path


def load_latest_checkpoint(checkpoint_dir: str | Path, device, model=None, optimizer=None, scheduler=None):
    checkpoint_dir = Path(checkpoint_dir)
    latest_path = checkpoint_dir / "checkpoint_latest.pth"

    if not latest_path.exists():
        return 0, {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}, None

    checkpoint = torch.load(latest_path, map_location=device)

    if model is not None:
        model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    start_epoch = checkpoint["epoch"] + 1
    history = checkpoint.get("history", {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []})
    return start_epoch, history, checkpoint


def load_best_model(checkpoint_dir: str | Path, model_factory, device):
    checkpoint_dir = Path(checkpoint_dir)
    best_path = checkpoint_dir / "checkpoint_best.pth"
    if not best_path.exists():
        best_path = checkpoint_dir / "checkpoint_latest.pth"
    if not best_path.exists():
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")

    checkpoint = torch.load(best_path, map_location=device)
    model = model_factory(checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint
