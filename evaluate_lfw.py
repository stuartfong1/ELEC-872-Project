"""Measure LFW nearest-neighbor Precision@1 against a clean reference gallery."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from data.face_dataset import CORRELATED_DISTORTION_PROCESSORS
from data.face_metadata_dataset import FaceMetadataDataset
from data.processors import Processor
from model.model_registry import ModelRegistry


def score_retrieval(query_embeddings, gallery_embeddings, identity_labels, chunk_size=256):
    """Return Precision@1, excluding the same original photo from each query.

    Parameters
    ----------
    query_embeddings, gallery_embeddings : torch.Tensor
        L2-normalized embeddings in the same source-photo order. The query
        conditions may differ from the gallery's unmodified condition.
    identity_labels : torch.Tensor
        Identity of each source photo.
    chunk_size : int
        Number of queries compared to the gallery at once.

    Returns
    -------
    float
        Fraction of eligible queries for which the closest photo has the same identity.
    """
    eligible = identity_labels.bincount()[identity_labels] > 1
    if not eligible.any():
        raise ValueError("LFW evaluation requires two photos of at least one person")
    matches = 0
    for query_indices in eligible.nonzero(as_tuple=True)[0].split(chunk_size):
        similarities = query_embeddings[query_indices] @ gallery_embeddings.T
        # A recompressed copy of the query is the same original photo.
        similarities[torch.arange(len(query_indices)), query_indices] = -torch.inf
        closest_indices = similarities.argmax(dim=1)
        matches += int((identity_labels[query_indices] == identity_labels[closest_indices]).sum())
    return matches / int(eligible.sum())


@torch.inference_mode()
def evaluate(config, args):
    """Evaluate a saved checkpoint on clean and processed LFW queries."""
    ModelRegistry.set_config(config)
    retrieved = ModelRegistry.get_model(config["model_name"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = retrieved.model.to(device).eval()

    processors = [Processor.IDENTITY, *CORRELATED_DISTORTION_PROCESSORS]
    dataset = FaceMetadataDataset(
        dataset_dir=args.lfw_dir,
        people_csv_path=args.people_csv,
        transform=retrieved.transform,
        minimum_images_per_person=args.minimum_images,
        processors=processors,
    )
    if not dataset:
        raise ValueError("No LFW photos matched the CSV and minimum image count")
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    embeddings = torch.cat([
        F.normalize(model(images.to(device))).cpu()
        for images, _, _, _ in loader
    ]).reshape(len(dataset.image_paths), len(processors), -1)
    labels = torch.tensor(dataset.identity_labels)
    clean_gallery = embeddings[:, 0]
    rows = [
        {
            "query_condition": processor.name,
            "precision_at_1": score_retrieval(embeddings[:, index], clean_gallery, labels),
            "queries": int((labels.bincount()[labels] > 1).sum()),
        }
        for index, processor in enumerate(processors)
    ]
    return rows


def main():
    """Load paths and experiment settings, then write a result CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights_path", type=Path, required=True)
    parser.add_argument("--lfw_dir", type=Path, required=True, help="Folder containing the person directories")
    parser.add_argument("--people_csv", type=Path, required=True, help="Path to peopleDevTest.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum_images", type=int, default=5, help="Default matches Phase 2")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config["weights_path"] = args.weights_path
    rows = evaluate(config, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=["query_condition", "precision_at_1", "queries"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['query_condition']}: Precision@1={row['precision_at_1']:.4f} (n={row['queries']})")


if __name__ == "__main__":
    main()
