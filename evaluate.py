"""Evaluate face recognition performance and distortion sensitivity on the LFW test set.

Every photo is embedded once without distortion and once under each of the 8
JPEG/sharpening distortions. Three groups of metrics are computed from these embeddings:

    1. Regular Precision@1 and MAP@R, on the undistorted photos.
    2. Mixed-distortion Precision@1 and MAP@R, where every photo is given one random
       distortion. People in the gallery can share the distortion of the probe, so a
       model that encodes distortions is more likely to retrieve the wrong person.
    3. Distance ratio: the mean squared distance between distorted copies of the same
       photo, divided by the mean squared distance between photos of different people.

Usage
-----
    python evaluate.py --config config/evaluate_resnet50_correlated_no_mining.yaml

"""
from __future__ import annotations

import torch
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator

from phase2.tsne_utils import (
    IDENTITY_PROCESSOR_INDEX,
    embed_dataset_items,
    load_config_from_arguments,
    load_model_and_dataset,
)

# Each seed gives a different random assignment of distortions to photos.
# The seeds are fixed so that every model is evaluated on the same assignments.
MIXED_DISTORTION_SEEDS: list[int] = [0, 1, 2, 3, 4]


def evaluate_mixed_distortions(
    distorted_embeddings: torch.Tensor,
    identity_labels: torch.Tensor,
    accuracy_calculator: AccuracyCalculator,
) -> dict[str, torch.Tensor]:
    """Evaluate retrieval when every photo is given one random distortion.

    Parameters
    ----------
    distorted_embeddings : torch.Tensor
        Unit-norm embeddings of shape (number_of_photos, number_of_distortions, embedding_dim).
    identity_labels : torch.Tensor
        Identity of each photo, of shape (number_of_photos,).
    accuracy_calculator : AccuracyCalculator
        pytorch-metric-learning calculator.

    Returns
    -------
    dict[str, torch.Tensor]
        Maps each metric name to its values, of shape (number_of_seeds,).

    """
    number_of_photos, number_of_distortions, _ = distorted_embeddings.shape

    metrics_by_seed = []
    for seed in MIXED_DISTORTION_SEEDS:
        # Draw one distortion per photo, independently of the person's identity
        random_generator = torch.Generator().manual_seed(seed)
        assigned_distortions = torch.randint(
            number_of_distortions, (number_of_photos,), generator=random_generator,
        )

        # Select the embedding of each photo under its assigned distortion.
        # Each photo appears only once, so it cannot be matched to its own copy.
        # FAISS requires contiguous memory.
        mixed_embeddings = distorted_embeddings[
            torch.arange(number_of_photos), assigned_distortions
        ].contiguous()
        metrics_by_seed.append(accuracy_calculator.get_accuracy(mixed_embeddings, identity_labels))

    # Group the values of each metric over the seeds
    return {
        metric_name: torch.tensor([metrics[metric_name] for metrics in metrics_by_seed])
        for metric_name in metrics_by_seed[0]
    }


def distorted_copy_distance(distorted_embeddings: torch.Tensor) -> float:
    """Compute the mean squared distance between distorted copies of the same photo.

    Parameters
    ----------
    distorted_embeddings : torch.Tensor
        Unit-norm embeddings of shape (number_of_photos, number_of_distortions, embedding_dim).

    Returns
    -------
    float
        Mean over all photos and all pairs of different distortions.

    """
    # Cosine similarity between every pair of distortions of each photo,
    # of shape (number_of_photos, number_of_distortions, number_of_distortions)
    cosine_similarities = distorted_embeddings @ distorted_embeddings.transpose(1, 2)
    # For unit vectors, squared Euclidean distance = 2 * (1 - cosine similarity)
    squared_distances = 2.0 * (1.0 - cosine_similarities)

    # Exclude the diagonal, where a copy is compared to itself
    is_different_distortion = ~torch.eye(distorted_embeddings.shape[1], dtype=torch.bool)
    return squared_distances[:, is_different_distortion].mean().item()


def different_people_distance(
    distorted_embeddings: torch.Tensor,
    identity_labels: torch.Tensor,
) -> float:
    """Compute the mean squared distance between photos of different people.

    Both photos of a pair always have the same distortion, so that differences
    between distortions do not increase this distance.

    Parameters
    ----------
    distorted_embeddings : torch.Tensor
        Unit-norm embeddings of shape (number_of_photos, number_of_distortions, embedding_dim).
    identity_labels : torch.Tensor
        Identity of each photo, of shape (number_of_photos,).

    Returns
    -------
    float
        Mean over all distortions and all pairs of photos of different people.

    """
    # Boolean matrix of shape (number_of_photos, number_of_photos)
    is_different_person = identity_labels[:, None] != identity_labels[None, :]

    # Process one distortion at a time
    mean_distance_by_distortion = []
    for embeddings in distorted_embeddings.unbind(dim=1):
        # For unit vectors, squared Euclidean distance = 2 * (1 - cosine similarity)
        squared_distances = 2.0 * (1.0 - embeddings @ embeddings.T)
        mean_distance_by_distortion.append(squared_distances[is_different_person].mean())

    # Every distortion has the same number of pairs, so this is the mean over all pairs
    return torch.stack(mean_distance_by_distortion).mean().item()


def main() -> None:
    """Embed the LFW test set under every distortion, then print all metrics."""
    config = load_config_from_arguments()
    # Without a checkpoint, the registry would return a randomly initialized model
    assert config["weights_path"] is not None, "Set weights_path to a checkpoint in the YAML config"
    model, dataset, device = load_model_and_dataset(config)

    # Embed every photo under every processor, including the undistorted version
    embedded_items = embed_dataset_items(model, dataset, list(range(len(dataset))), config, device)

    # All processors of one photo are next to each other in the dataset, so the flat
    # list of embeddings can be reshaped to (photo, processor, embedding_dim)
    number_of_photos = len(dataset.image_paths)
    number_of_processors = len(dataset.processors)
    embeddings = torch.from_numpy(embedded_items["embeddings"]).reshape(
        number_of_photos, number_of_processors, -1,
    )
    identity_labels = torch.tensor(dataset.identity_labels)

    # Separate the undistorted embeddings from the distorted ones
    is_distortion = torch.arange(number_of_processors) != IDENTITY_PROCESSOR_INDEX
    # FAISS (used by the accuracy calculator) requires contiguous memory, but selecting
    # one processor gives a view with gaps between the rows, so it must be copied.
    undistorted_embeddings = embeddings[:, IDENTITY_PROCESSOR_INDEX].contiguous()
    distorted_embeddings = embeddings[:, is_distortion]

    # Same metrics as the validation in train.py. Each photo is used as the probe,
    # with all of the other photos as the gallery.
    accuracy_calculator = AccuracyCalculator(
        include=("precision_at_1", "mean_average_precision_at_r"),
        device=torch.device("cpu"),
    )
    regular_metrics = accuracy_calculator.get_accuracy(undistorted_embeddings, identity_labels)
    mixed_metrics = evaluate_mixed_distortions(distorted_embeddings, identity_labels, accuracy_calculator)

    # Sensitivity of the embeddings to distortions, relative to the spread between people
    copy_distance = distorted_copy_distance(distorted_embeddings)
    people_distance = different_people_distance(distorted_embeddings, identity_labels)

    print(f"Experiment: {config['exp_name']}")
    print(f"Checkpoint: {config['weights_path']}")
    print(f"{number_of_photos} photos of {len(dataset.identity_names)} people\n")

    for metric_name, display_name in [
        ("precision_at_1", "Precision@1"),
        ("mean_average_precision_at_r", "MAP@R"),
    ]:
        regular_value = regular_metrics[metric_name]
        mixed_values = mixed_metrics[metric_name]
        print(f"{display_name} (regular): {regular_value:.4f}")
        # The standard deviation is over the random assignments of distortions
        print(f"{display_name} (mixed-distortion): {mixed_values.mean():.4f} +/- {mixed_values.std():.4f}")
        print(f"{display_name} drop (regular - mixed): {regular_value - mixed_values.mean():.4f}\n")

    print(f"Mean squared distance between distorted copies: {copy_distance:.6f}")
    print(f"Mean squared distance between different people: {people_distance:.6f}")
    print(f"Distance ratio (copies / people): {copy_distance / people_distance:.6f}")


if __name__ == "__main__":
    main()
