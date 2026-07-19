from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from glfe_resnet_reid.checkpoints import load_best_model
from glfe_resnet_reid.config import TrainConfig, ensure_directories
from glfe_resnet_reid.data import build_transforms
from glfe_resnet_reid.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to an image for inference")
    args = parser.parse_args()

    config = TrainConfig()
    ensure_directories(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = build_transforms(config.image_size, train=False)

    def factory(num_classes):
        return build_model(num_classes=num_classes, embedding_dim=config.embedding_dim, pretrained=False)

    model, checkpoint = load_best_model(config.checkpoint_dir, factory, device)

    from PIL import Image

    image_path = Path(args.image)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding, logits = model(tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted = probabilities.argmax(dim=1).item()
        confidence = probabilities.max(dim=1).values.item()

    print(f"Predicted class: {predicted}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Embedding dim: {embedding.shape[1]}")


if __name__ == "__main__":
    main()
