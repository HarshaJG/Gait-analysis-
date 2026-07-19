from __future__ import annotations

import torch
import torch.optim as optim

from glfe_resnet_reid.config import TrainConfig, ensure_directories
from glfe_resnet_reid.data import build_dataloaders
from glfe_resnet_reid.engine import fit
from glfe_resnet_reid.losses import build_losses
from glfe_resnet_reid.model import build_model


def main():
    config = TrainConfig()
    ensure_directories(config)

    train_loader, val_loader, label_map, _, _ = build_dataloaders(config)
    num_classes = len(label_map)
    model = build_model(num_classes=num_classes, embedding_dim=config.embedding_dim, pretrained=True)

    id_loss_fn, triplet_loss_fn = build_losses(
        label_smoothing=config.label_smoothing,
        margin=config.triplet_margin,
    )

    backbone_params = list(model.backbone.parameters())
    new_params = list(model.bottleneck.parameters()) + list(model.classifier.parameters())

    optimizer = optim.Adam(
        [
            {"params": backbone_params, "lr": config.learning_rate * 0.1},
            {"params": new_params, "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: (epoch + 1) / 5 if epoch < 5 else 1.0 if epoch < 20 else 0.1 if epoch < 35 else 0.01,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        id_loss_fn=id_loss_fn,
        triplet_loss_fn=triplet_loss_fn,
        device=device,
        checkpoint_dir=config.checkpoint_dir,
        num_classes=num_classes,
        num_epochs=config.num_epochs,
        triplet_weight=config.triplet_weight,
        auto_resume=config.auto_resume,
        label_map=label_map,
    )


if __name__ == "__main__":
    main()
