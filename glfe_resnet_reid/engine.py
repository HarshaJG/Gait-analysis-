from __future__ import annotations

import time

import torch
from tqdm.auto import tqdm

from .checkpoints import load_latest_checkpoint, save_checkpoint
from .losses import batch_hard_triplet_loss


def train_one_epoch(
    model,
    loader,
    optimizer,
    id_loss_fn,
    triplet_loss_fn,
    device,
    triplet_weight: float,
    epoch: int,
    max_grad_norm: float = 1.0,
):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        embeddings, logits = model(images)
        loss_id = id_loss_fn(logits, labels)
        loss_triplet = batch_hard_triplet_loss(embeddings, labels, triplet_loss_fn)
        loss = loss_id + triplet_weight * loss_triplet

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def validate_epoch(
    model,
    loader,
    id_loss_fn,
    triplet_loss_fn,
    device,
    triplet_weight: float,
    epoch: int,
):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Epoch {epoch:03d} [Val]", leave=False)
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        embeddings, logits = model(images)
        loss_id = id_loss_fn(logits, labels)
        loss_triplet = batch_hard_triplet_loss(embeddings, labels, triplet_loss_fn)
        loss = loss_id + triplet_weight * loss_triplet

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    id_loss_fn,
    triplet_loss_fn,
    device,
    checkpoint_dir,
    num_classes: int,
    num_epochs: int,
    triplet_weight: float = 1.0,
    auto_resume: bool = True,
    label_map=None,
):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    start_epoch = 0
    best_val_acc = 0.0

    if auto_resume:
        start_epoch, history, checkpoint = load_latest_checkpoint(checkpoint_dir, device, model, optimizer, scheduler)
        if history.get("val_acc"):
            best_val_acc = max(history["val_acc"])

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, id_loss_fn, triplet_loss_fn, device, triplet_weight, epoch
        )
        val_loss, val_acc = validate_epoch(
            model, val_loader, id_loss_fn, triplet_loss_fn, device, triplet_weight, epoch
        )

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        save_checkpoint(
            checkpoint_dir,
            epoch,
            model,
            optimizer,
            scheduler,
            history,
            num_classes=num_classes,
            label_map=label_map,
            is_best=is_best,
        )

        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch:03d}/{num_epochs - 1:03d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Time: {elapsed:.0f}s"
        )

    return history
