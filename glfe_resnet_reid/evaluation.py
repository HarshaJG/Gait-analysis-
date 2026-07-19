from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def extract_embeddings_from_paths(model, image_paths, transform, device):
    embeddings = []
    labels = []
    filenames = []

    model.eval()
    with torch.no_grad():
        for path in image_paths:
            from PIL import Image

            image = Image.open(path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            embedding, _ = model(tensor)
            embeddings.append(F.normalize(embedding.squeeze(0).cpu(), p=2, dim=0))
            labels.append(Path(path).name[:4])
            filenames.append(Path(path).name)

    return torch.stack(embeddings), labels, filenames


def rank1_accuracy(embeddings, identities):
    distances = torch.cdist(embeddings, embeddings, p=2)
    distances.fill_diagonal_(float("inf"))
    correct = 0
    for index in range(len(identities)):
        nearest_index = distances[index].argmin().item()
        if identities[index] == identities[nearest_index]:
            correct += 1
    return 100.0 * correct / max(len(identities), 1)


def compute_cmc_map(query_embs, query_ids, gallery_embs, gallery_ids, max_rank: int = 20):
    distances = torch.cdist(query_embs, gallery_embs, p=2)
    cmc_scores = torch.zeros(max_rank)
    ap_scores = []

    for query_index in range(query_embs.size(0)):
        q_id = query_ids[query_index]
        sorted_indices = distances[query_index].argsort().tolist()
        sorted_ids = [gallery_ids[index] for index in sorted_indices]
        matches = [1 if gallery_id == q_id else 0 for gallery_id in sorted_ids]

        if sum(matches) == 0:
            continue

        for rank in range(max_rank):
            if any(matches[: rank + 1]):
                cmc_scores[rank:] += 1
                break

        num_correct = 0
        average_precision = 0.0
        for rank, match in enumerate(matches):
            if match:
                num_correct += 1
                average_precision += num_correct / (rank + 1)
        average_precision /= sum(matches)
        ap_scores.append(average_precision)

    cmc_curve = (cmc_scores / max(query_embs.size(0), 1)).numpy()
    mean_ap = float(sum(ap_scores) / len(ap_scores)) if ap_scores else 0.0
    return cmc_curve, mean_ap
