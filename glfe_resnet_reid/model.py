from __future__ import annotations

import torch.nn as nn
from torchvision import models


class ResNetReID(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int = 512, pretrained: bool = True):
        super().__init__()

        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.bottleneck = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

        nn.init.kaiming_normal_(self.bottleneck[0].weight, mode="fan_out")
        nn.init.constant_(self.bottleneck[0].bias, 0)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        features = self.backbone(x)
        features = self.gap(features)
        features = features.view(features.size(0), -1)
        embedding = self.bottleneck(features)
        logits = self.classifier(embedding)
        return embedding, logits


def build_model(num_classes: int, embedding_dim: int = 512, pretrained: bool = True) -> ResNetReID:
    return ResNetReID(num_classes=num_classes, embedding_dim=embedding_dim, pretrained=pretrained)
