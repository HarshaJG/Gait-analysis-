from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_losses(label_smoothing: float = 0.1, margin: float = 0.3):
    id_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    triplet_loss_fn = nn.TripletMarginLoss(margin=margin, p=2, swap=True)
    return id_loss_fn, triplet_loss_fn


def batch_hard_triplet_loss(embeddings, labels, triplet_loss_fn):
    emb_norm = F.normalize(embeddings, p=2, dim=1)
    dist_mat = torch.cdist(emb_norm, emb_norm, p=2)

    same_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff_mask = ~same_mask

    anchors = []
    positives = []
    negatives = []

    for index in range(embeddings.size(0)):
        pos_mask = same_mask[index].clone()
        pos_mask[index] = False

        if not pos_mask.any() or not diff_mask[index].any():
            continue

        pos_dist = dist_mat[index].clone()
        pos_dist[~pos_mask] = -1
        hardest_pos = pos_dist.argmax()

        neg_dist = dist_mat[index].clone()
        neg_dist[~diff_mask[index]] = float("inf")
        hardest_neg = neg_dist.argmin()

        anchors.append(emb_norm[index])
        positives.append(emb_norm[hardest_pos])
        negatives.append(emb_norm[hardest_neg])

    if not anchors:
        return embeddings.sum() * 0.0

    return triplet_loss_fn(torch.stack(anchors), torch.stack(positives), torch.stack(negatives))
