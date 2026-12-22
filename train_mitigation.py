"""Train a linear mitigation layer on top of a frozen face recognition model.

The layer f is a single D x D matrix. For a normalized embedding x, it is trained to:

    1. Maximize <f(x), x>, so that the original embedding is preserved.
    2. Minimize <f(x), y>, where y is the original embedding of a different person
       with the same distortion, so that a shared distortion does not make two
       people similar.
    3. Fool an adversarial classifier that predicts the distortion from f(x),
       using a gradient reversal layer.

The backbone is frozen and the distortion of each image is fixed, so the embeddings
never change. They are computed once, and the layer is trained on the stored embeddings.

Usage
-----
    python train_mitigation.py --config config/resnet50_correlated_no_mining_mitigation_layer.yaml

"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data.face_dataset import CORRELATED_DISTORTION_PROCESSORS, FaceDataset
from model.adversarial_classifier import AdversarialClassifier
from model.mitigated_face_model import MitigatedFaceModel
from model.model_registry import ModelRegistry
from train import validate


def embed_dataset(
    backbone: nn.Module,
    dataset: FaceDataset,
    config: dict,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the normalized embedding of every image in a dataset.

    Parameters
    ----------
    backbone : nn.Module
        Frozen face recognition model in eval mode.
    dataset : FaceDataset
        Dataset that returns single images (return_triplets=False).
    config : dict
        Settings from the YAML config (batch_size and num_workers).
    device : str
        Device the model is on.

    Returns
    -------
    embeddings : torch.Tensor
        Unit-norm embeddings of shape (number_of_images, embedding_dim), on device.
    identity_labels : torch.Tensor
        Identity of each image, of shape (number_of_images,), on device.

    """
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
    )

    embedding_batches = []
    identity_label_batches = []
    with torch.no_grad():
        for images, identity_labels in tqdm(dataloader):
            embedding_batches.append(F.normalize(backbone(images.to(device))))
            identity_label_batches.append(identity_labels.to(device))

    return torch.cat(embedding_batches), torch.cat(identity_label_batches)


def compute_mitigation_similarities(
    mitigated_embeddings: torch.Tensor,
    original_embeddings: torch.Tensor,
    identity_labels: torch.Tensor,
    distortion_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the two dot products used to train the mitigation layer.

    Parameters
    ----------
    mitigated_embeddings : torch.Tensor
        Output f(x) of the mitigation layer, of shape (batch_size, embedding_dim).
    original_embeddings : torch.Tensor
        Unit-norm embeddings x of the backbone, of shape (batch_size, embedding_dim).
    identity_labels : torch.Tensor
        Identity of each image, of shape (batch_size,).
    distortion_labels : torch.Tensor
        Distortion of each image, of shape (batch_size,).

    Returns
    -------
    preservation_similarity : torch.Tensor
        Mean of <f(x), x> over the batch. To be maximized.
    confounded_similarity : torch.Tensor
        Mean of <f(x), y> over all pairs in the batch where y shows a different person
        with the same distortion as x. To be minimized.

    """
    # Without this normalization, both dot products are linear in the weights of the
    # layer, so the loss could decrease forever by scaling the weights.
    mitigated_embeddings = F.normalize(mitigated_embeddings)

    # Entry (i, j) is <f(x_i), x_j>, so the diagonal contains <f(x), x>
    similarities = mitigated_embeddings @ original_embeddings.T
    preservation_similarity = similarities.diagonal().mean()

    # Select the pairs with a different person but the same distortion
    is_different_person = identity_labels[:, None] != identity_labels[None, :]
    is_same_distortion = distortion_labels[:, None] == distortion_labels[None, :]
    is_confounded_pair = is_different_person & is_same_distortion

    # The clamp avoids a division by zero if a small batch has no such pair
    confounded_similarity = similarities[is_confounded_pair].sum() / is_confounded_pair.sum().clamp(min=1)
    return preservation_similarity, confounded_similarity


def train_mitigation(config: dict) -> None:
    """Train the mitigation layer and the adversarial classifier.

    Only the layer after the last epoch is saved. The layer starts as the identity
    matrix, so selecting the epoch with the best validation precision@1 could simply
    select the layer that has changed the least.

    Parameters
    ----------
    config : dict
        Settings from the YAML config file

    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Distortion labels only exist when each identity is assigned a distortion
    assert config["correlated_distortions"], "train_mitigation.py requires correlated_distortions"
    # Without a checkpoint, the backbone would be randomly initialized
    assert config["weights_path"] is not None, "Set weights_path to the baseline checkpoint"

    # Load the baseline model. Eval mode fixes the batch normalization statistics.
    ModelRegistry.set_config(config)
    retrieved_model = ModelRegistry.get_model(config["model_name"])
    backbone = retrieved_model.model.to(device).eval()

    # Add the mitigation layer after the backbone. Only this layer is given to
    # the optimizer below, so the backbone stays frozen.
    model = MitigatedFaceModel(backbone, config["embedding_dim"]).to(device)
    mitigation_layer = model.mitigation_layer

    # Same images as in train.py: distorted for training, undistorted for validation.
    # Triplets are not needed, because pairs are formed within each batch.
    train_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="train",
        transform=retrieved_model.transform,
        return_triplets=False,
        correlated_distortions=True,
    )
    val_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="val",
        transform=retrieved_model.transform,
        return_triplets=False,
        correlated_distortions=False,
    )

    # Embed every image once with the frozen backbone
    train_embeddings, train_identity_labels = embed_dataset(backbone, train_dataset, config, device)
    val_embeddings, val_identity_labels = embed_dataset(backbone, val_dataset, config, device)

    # Distortion label of each training image
    distortion_label_by_identity = torch.tensor(train_dataset.processor_index_by_identity, device=device)
    train_distortion_labels = distortion_label_by_identity[train_identity_labels]

    # The validation function of train.py can be reused by treating the
    # mitigation layer as the model and the stored embeddings as its input
    val_dataloader = DataLoader(
        TensorDataset(val_embeddings, val_identity_labels),
        batch_size=config["mitigation_batch_size"],
    )
    accuracy_calculator = AccuracyCalculator(
        include=("precision_at_1", "mean_average_precision_at_r"),
        device=torch.device("cpu"),
    )

    # The adversarial classifier is trained jointly with the mitigation layer
    adversarial_classifier = AdversarialClassifier(
        embedding_dim=config["embedding_dim"],
        number_of_distortions=len(CORRELATED_DISTORTION_PROCESSORS),
        reversal_strength=config["adversarial_reversal_strength"],
    ).to(device)
    optimizer = torch.optim.Adam(
        [*mitigation_layer.parameters(), *adversarial_classifier.parameters()],
        lr=config["learning_rate"],
    )

    # Validation metrics of the baseline, since the layer starts as the identity matrix
    val_metrics = validate(mitigation_layer, val_dataloader, accuracy_calculator, device)
    print(
        f"[Before training] \tval precision@1: {val_metrics['precision_at_1']:.3f}"
        f" \tval MAP@R: {val_metrics['mean_average_precision_at_r']:.3f}",
    )

    for epoch in range(config["num_epochs"]):
        # Sums over the batches, for logging
        total_preservation_similarity = 0.0
        total_confounded_similarity = 0.0
        total_adversarial_accuracy = 0.0

        # Shuffle the stored embeddings, then split them into batches
        shuffled_indices = torch.randperm(len(train_embeddings), device=device)
        index_batches = shuffled_indices.split(config["mitigation_batch_size"])
        for batch_indices in index_batches:
            original_embeddings = train_embeddings[batch_indices]
            distortion_labels = train_distortion_labels[batch_indices]
            mitigated_embeddings = mitigation_layer(original_embeddings)

            # Preserve each embedding, and separate people with the same distortion
            preservation_similarity, confounded_similarity = compute_mitigation_similarities(
                mitigated_embeddings,
                original_embeddings,
                identity_labels=train_identity_labels[batch_indices],
                distortion_labels=distortion_labels,
            )

            # The adversarial loss is added (not subtracted) because the gradient
            # reversal layer already flips the sign of the gradient for the layer
            distortion_logits = adversarial_classifier(mitigated_embeddings)
            adversarial_loss = F.cross_entropy(distortion_logits, distortion_labels)

            loss = (
                -preservation_similarity
                + config["separation_weight"] * confounded_similarity
                + adversarial_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            is_correct = distortion_logits.argmax(dim=1) == distortion_labels
            total_preservation_similarity += preservation_similarity.item()
            total_confounded_similarity += confounded_similarity.item()
            total_adversarial_accuracy += is_correct.float().mean().item()

        # Average training statistics over the epoch and validation metrics
        val_metrics = validate(mitigation_layer, val_dataloader, accuracy_calculator, device)
        print(
            f"[Epoch {epoch + 1}] \t<f(x), x>: {total_preservation_similarity / len(index_batches):.3f}"
            f" \t<f(x), y>: {total_confounded_similarity / len(index_batches):.3f}"
            f" \tadversarial accuracy: {total_adversarial_accuracy / len(index_batches):.3f}"
            f" \tval precision@1: {val_metrics['precision_at_1']:.3f}"
            f" \tval MAP@R: {val_metrics['mean_average_precision_at_r']:.3f}",
        )

    # Save the backbone and the mitigation layer together, so that evaluate.py
    # can load them as one model
    checkpoint_dir = Path(config["checkpoint_dir"]) / config["exp_name"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "adversarial_classifier": adversarial_classifier.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_dir / f"epoch_{config['num_epochs']}_acc_{val_metrics['precision_at_1']:.3f}.pt",
    )


if __name__ == "__main__":
    # Read YAML config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    # Just in case our dataset is in $SLURM_TMPDIR
    parser.add_argument("--data_dir", type=str)
    args = parser.parse_args()

    with args.config.open() as config_file:
        config = yaml.safe_load(config_file)

    # Override dataset directory in YAML path if specified in arguments
    if args.data_dir is not None:
        config["dataset_dir"] = args.data_dir

    train_mitigation(config)
