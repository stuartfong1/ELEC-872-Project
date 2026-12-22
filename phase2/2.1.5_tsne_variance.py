"""Distribution of metadata-induced embedding variance, and a t-SNE of a high-variation group.

This generalises 2.1.4 from two JPEG settings to the undistorted photo
(IDENTITY) plus every metadata setting in ``CORRELATED_DISTORTION_PROCESSORS``
(``data/face_dataset.py``). For every
photo in the LFW test set, the photo is embedded under all S settings, and the
total variance of its S embeddings is measured:

    variance = (1 / S) * sum_s || e_s - e_mean ||^2,    e_mean = (1 / S) * sum_s e_s,

i.e. the trace of the (biased) covariance matrix of the S embeddings. Since the
embeddings have unit L2 norm, this equals 1 - ||e_mean||^2, which is also the
mean cosine distance over all S^2 ordered pairs of settings (including each
setting with itself). For S = 2 it is exactly half of the 2.1.4 cosine distance.

This script saves two figures:

    1. A histogram of these per-photo variances over the whole test set.
    2. A t-SNE plot (same style as 2.1.4) of a group of K people chosen as:
         - anchor: the person whose photos have the largest median variance,
         - neighbours: the K-1 people whose centroids are closest to the anchor's.

The embeddings computed for the histogram are reused for the t-SNE plot,
so the dataset is only embedded once.

Usage
-----
    PYTHONPATH=. python phase2/2.1.5_tsne_variance.py --config config/resnet50_tsne.yaml

"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from tsne_utils import (
    FIGURE_DIR,
    NUMBER_OF_PEOPLE_TO_PLOT,
    embed_dataset_items,
    flat_dataset_index,
    load_config_from_arguments,
    load_model_and_dataset,
    run_tsne,
)

from data.face_dataset import CORRELATED_DISTORTION_PROCESSORS
from data.processors import Processor

# Every metadata setting to compare, each with its own marker shape in the t-SNE plot.
# IDENTITY (the undistorted photo) is included alongside the distortions in
# CORRELATED_DISTORTION_PROCESSORS, so that the variance also covers the clean embedding.
# There must be exactly one marker per setting (currently 9 of each).
PROCESSORS_TO_COMPARE: list[Processor] = [Processor.IDENTITY, *CORRELATED_DISTORTION_PROCESSORS]
MARKERS_FOR_EACH_SETTING: list[str] = ["o", "^", "s", "D", "v", "P", "X", "*", "h"]
PROCESSORS_AND_MARKERS: list[tuple[Processor, str]] = list(
    zip(PROCESSORS_TO_COMPARE, MARKERS_FOR_EACH_SETTING, strict=True)
)


def per_photo_embedding_variances(
    embedded_items: dict[str, np.ndarray],
    processor_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Total variance of the embeddings of each photo across all metadata settings.

    Parameters
    ----------
    embedded_items : dict[str, np.ndarray]
        Output of ``embed_dataset_items`` containing every photo under every
        setting in ``processor_indices`` (embeddings have unit L2 norm).
    processor_indices : list[int]
        Distortion labels of the metadata settings to compare.

    Returns
    -------
    photo_variances : np.ndarray
        Array of shape (number_of_photos,) with one total variance per photo.
    photo_identity_labels : np.ndarray
        Array of shape (number_of_photos,) with the identity of each photo.

    """
    # Rows belonging to each setting, one list per setting
    rows_for_each_setting = [
        np.flatnonzero(embedded_items["distortion_labels"] == processor_index)
        for processor_index in processor_indices
    ]

    # Every row list is in increasing source-image order, so row i of each list is the same photo
    first_setting_source_images = embedded_items["source_image_indices"][rows_for_each_setting[0]]
    for setting_rows in rows_for_each_setting[1:]:
        assert np.array_equal(embedded_items["source_image_indices"][setting_rows], first_setting_source_images)

    # Shape (number_of_settings, number_of_photos, embedding_dimension)
    embeddings_by_setting = np.stack([
        embedded_items["embeddings"][setting_rows] for setting_rows in rows_for_each_setting
    ])

    # Mean embedding of each photo over the settings: (number_of_photos, embedding_dimension)
    mean_embedding_per_photo = embeddings_by_setting.mean(axis=0)

    # Total variance = mean (over settings) squared Euclidean distance to the photo's mean embedding
    squared_distances_to_mean = np.sum((embeddings_by_setting - mean_embedding_per_photo) ** 2, axis=2)
    photo_variances = squared_distances_to_mean.mean(axis=0)

    photo_identity_labels = embedded_items["identity_labels"][rows_for_each_setting[0]]
    return photo_variances, photo_identity_labels


def select_high_variation_group(
    embedded_items: dict[str, np.ndarray],
    photo_variances: np.ndarray,
    photo_identity_labels: np.ndarray,
    number_of_identities: int,
) -> tuple[list[int], np.ndarray]:
    """Pick the highest-variance person and the K-1 people nearest to them.

    Parameters
    ----------
    embedded_items : dict[str, np.ndarray]
        Output of ``embed_dataset_items`` (embeddings have unit L2 norm).
    photo_variances : np.ndarray
        Per-photo total variance across metadata settings.
    photo_identity_labels : np.ndarray
        Identity of each entry of ``photo_variances``.
    number_of_identities : int
        Number of people in the dataset.

    Returns
    -------
    selected_identity_labels : list[int]
        The anchor first, followed by its K-1 nearest people (closest first).
    median_variance_by_identity : np.ndarray
        Array of shape (number_of_identities,) with each person's median variance.

    """
    # Median variance of each person over their photos.
    # The median is used instead of the mean so that one or two photos with a
    # very large variance cannot make a person the anchor on their own.
    median_variance_by_identity = np.array([
        np.median(photo_variances[photo_identity_labels == identity_label])
        for identity_label in range(number_of_identities)
    ])
    # The anchor is the person with the largest median variance
    anchor_identity_label = int(np.argmax(median_variance_by_identity))

    # Centroid of each person over all their embeddings (all settings),
    # projected back onto the unit sphere
    centroids = np.stack([
        embedded_items["embeddings"][embedded_items["identity_labels"] == identity_label].mean(axis=0)
        for identity_label in range(number_of_identities)
    ])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    # Cosine distance from the anchor's centroid to every centroid.
    # The anchor itself is at distance 0, so it is always first in the sort; skip it.
    distances_to_anchor = 1.0 - centroids @ centroids[anchor_identity_label]
    distances_to_anchor[anchor_identity_label] = np.inf
    nearest_identity_labels = np.argsort(distances_to_anchor)[: NUMBER_OF_PEOPLE_TO_PLOT - 1]

    selected_identity_labels = [anchor_identity_label, *nearest_identity_labels.tolist()]
    return selected_identity_labels, median_variance_by_identity


def save_histogram(photo_variances: np.ndarray) -> None:
    """Save a histogram of the per-photo embedding variances.

    Parameters
    ----------
    photo_variances : np.ndarray
        Per-photo total variance across all metadata settings.

    """
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.hist(photo_variances, bins=50, color="tab:blue")

    # Mark the mean and median, since the distribution is expected to be skewed
    axis.axvline(photo_variances.mean(), color="black", linestyle="--", label=f"Mean = {photo_variances.mean():.4f}")
    axis.axvline(np.median(photo_variances), color="black", linestyle=":", label=f"Median = {np.median(photo_variances):.4f}")

    axis.set_title(f"Variance of the embeddings of the same photo across {len(PROCESSORS_AND_MARKERS)} metadata settings")
    axis.set_xlabel("Total variance (mean squared distance to the photo's mean embedding)")
    axis.set_ylabel("Number of photos")
    axis.legend()
    figure.tight_layout()

    figure.savefig(FIGURE_DIR / "2.1.5_variance_histogram.png", dpi=200, bbox_inches="tight")


def save_tsne_plot(
    embedded_items: dict[str, np.ndarray],
    selected_identity_labels: list[int],
    processor_indices: list[int],
    identity_names: list[str],
) -> None:
    """Save a t-SNE plot of the selected people under every metadata setting (2.1.4 style).

    Parameters
    ----------
    embedded_items : dict[str, np.ndarray]
        Output of ``embed_dataset_items`` for the whole test set.
    selected_identity_labels : list[int]
        People to plot, with the anchor first.
    processor_indices : list[int]
        Distortion labels of the metadata settings, in the order of ``PROCESSORS_AND_MARKERS``.
    identity_names : list[str]
        Names of every person, indexed by identity label.

    """
    # Keep only the rows of the selected people, then run t-SNE on just those
    is_selected = np.isin(embedded_items["identity_labels"], selected_identity_labels)
    selected_identity_label_per_row = embedded_items["identity_labels"][is_selected]
    selected_distortion_label_per_row = embedded_items["distortion_labels"][is_selected]
    tsne_coordinates = run_tsne(embedded_items["embeddings"][is_selected])

    # Colour = person (tab10 has exactly 10 colours), marker = metadata setting
    figure, axis = plt.subplots(figsize=(8, 7))
    colour_map = plt.get_cmap("tab10")
    for colour_index, identity_label in enumerate(selected_identity_labels):
        is_this_person = selected_identity_label_per_row == identity_label
        for processor_index, (_, marker) in zip(processor_indices, PROCESSORS_AND_MARKERS):
            is_this_point = is_this_person & (selected_distortion_label_per_row == processor_index)
            axis.scatter(
                tsne_coordinates[is_this_point, 0],
                tsne_coordinates[is_this_point, 1],
                color=colour_map(colour_index),
                marker=marker,
                s=30,
            )

    # Two legends: colour = person (anchor marked), marker = metadata setting
    person_legend_handles = [
        Line2D(
            [], [],
            color=colour_map(colour_index),
            marker="o",
            linestyle="",
            label=identity_names[identity_label] + (" (anchor)" if colour_index == 0 else ""),
        )
        for colour_index, identity_label in enumerate(selected_identity_labels)
    ]
    setting_legend_handles = [
        Line2D([], [], color="grey", marker=marker, linestyle="", label=processor.name)
        for processor, marker in PROCESSORS_AND_MARKERS
    ]
    person_legend = axis.legend(handles=person_legend_handles, title="Person", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.add_artist(person_legend)
    axis.legend(handles=setting_legend_handles, title="Metadata setting", bbox_to_anchor=(1.02, 0), loc="lower left")

    axis.set_title("t-SNE around the person with the largest metadata variance")
    axis.set_xticks([])
    axis.set_yticks([])
    figure.tight_layout()

    figure.savefig(FIGURE_DIR / "2.1.5_tsne_high_variation.png", dpi=200, bbox_inches="tight")


def main() -> None:
    """Embed the test set under every metadata setting, then save the histogram and t-SNE plot."""
    config = load_config_from_arguments()
    model, dataset, device = load_model_and_dataset(config)

    # Position of each metadata setting within dataset.processors (its distortion label)
    processor_indices = [
        dataset.processors.index(processor) for processor, _ in PROCESSORS_AND_MARKERS
    ]

    # Every photo in the test set, under every metadata setting
    flat_indices = [
        flat_dataset_index(dataset, source_image_index, processor_index)
        for source_image_index in range(len(dataset.image_paths))
        for processor_index in processor_indices
    ]
    embedded_items = embed_dataset_items(model, dataset, flat_indices, config, device)

    # Per-photo variances and the high-variation group
    photo_variances, photo_identity_labels = per_photo_embedding_variances(embedded_items, processor_indices)
    selected_identity_labels, median_variance_by_identity = select_high_variation_group(
        embedded_items, photo_variances, photo_identity_labels, len(dataset.identity_names),
    )

    # Summary statistics, including how much the anchor's neighbours vary
    print(f"Per-photo embedding variance over {len(photo_variances)} photos: "
          f"mean {photo_variances.mean():.4f}, median {np.median(photo_variances):.4f}, max {photo_variances.max():.4f}")
    print(f"Median of the per-person median variances: {np.median(median_variance_by_identity):.4f}")
    print("Selected people (anchor first) and their median variance:")
    for identity_label in selected_identity_labels:
        print(f"  {dataset.identity_names[identity_label]:<30}: {median_variance_by_identity[identity_label]:.4f}")

    FIGURE_DIR.mkdir(exist_ok=True)
    save_histogram(photo_variances)
    save_tsne_plot(embedded_items, selected_identity_labels, processor_indices, dataset.identity_names)


if __name__ == "__main__":
    main()
