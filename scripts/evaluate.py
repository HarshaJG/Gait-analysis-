from __future__ import annotations

import torch

from glfe_resnet_reid.checkpoints import load_best_model
from glfe_resnet_reid.config import TrainConfig, ensure_directories
from glfe_resnet_reid.data import build_transforms, collect_image_paths
from glfe_resnet_reid.evaluation import compute_cmc_map, extract_embeddings_from_paths, rank1_accuracy
from glfe_resnet_reid.model import build_model


def main():
    config = TrainConfig()
    ensure_directories(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_paths = collect_image_paths(config.test_dir)
    transform = build_transforms(config.image_size, train=False)

    def factory(num_classes):
        return build_model(num_classes=num_classes, embedding_dim=config.embedding_dim, pretrained=False)

    model, checkpoint = load_best_model(config.checkpoint_dir, factory, device)
    embeddings, identities, _ = extract_embeddings_from_paths(model, image_paths, transform, device)

    rank1 = rank1_accuracy(embeddings, identities)
    print(f"Rank-1 accuracy: {rank1:.2f}%")

    query_embs = []
    query_ids = []
    gallery_embs = []
    gallery_ids = []
    seen = set()
    for embedding, person_id in zip(embeddings, identities):
        if person_id not in seen:
            seen.add(person_id)
            query_embs.append(embedding)
            query_ids.append(person_id)
        else:
            gallery_embs.append(embedding)
            gallery_ids.append(person_id)

    if query_embs and gallery_embs:
        cmc_curve, mean_ap = compute_cmc_map(
            torch.stack(query_embs), query_ids, torch.stack(gallery_embs), gallery_ids, max_rank=20
        )
        print(f"Rank-1: {cmc_curve[0] * 100:.2f}%")
        print(f"Rank-5: {cmc_curve[4] * 100:.2f}%")
        print(f"mAP: {mean_ap * 100:.2f}%")


if __name__ == "__main__":
    main()
