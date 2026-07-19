from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T


COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def load_keypoint_model(device):
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT)
    model.to(device)
    model.eval()
    return model


def extract_keypoints(image_path, model, device, threshold: float = 0.2):
    image = Image.open(image_path).convert("RGB")
    tensor = T.ToTensor()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    if not outputs or len(outputs[0]["keypoints"]) == 0:
        return []

    best_index = outputs[0]["scores"].argmax().item()
    keypoints = outputs[0]["keypoints"][best_index].cpu().numpy()
    scores = outputs[0]["keypoints_scores"][best_index].cpu().numpy()
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)

    result = []
    for name, (x, y, _), score in zip(COCO_KEYPOINTS, keypoints, scores):
        visible = score >= threshold
        result.append(
            {
                "name": name,
                "x": float(x) if visible else 0.0,
                "y": float(y) if visible else 0.0,
                "score": float(score),
                "occluded": not visible,
            }
        )
    return result


def estimate_occlusion_level(image_path, model, device, threshold: float = 0.2):
    keypoints = extract_keypoints(image_path, model, device, threshold=threshold)
    if not keypoints:
        return "heavy", 0.0

    visible_count = sum(1 for keypoint in keypoints if not keypoint["occluded"])
    visible_fraction = visible_count / len(keypoints)

    if visible_fraction >= 0.7:
        return "light", visible_fraction
    if visible_fraction >= 0.4:
        return "medium", visible_fraction
    return "heavy", visible_fraction
