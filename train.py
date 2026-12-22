import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm

from data.face_dataset import CORRELATED_DISTORTION_PROCESSORS, FaceDataset
from data.processors import RandomDistortion
from model.adversarial_classifier import AdversarialClassifier
from model.model_registry import ModelRegistry


def dataset_triplet_indices(
    batch_size: int, device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get the indices of the dataset triplets within the concatenated batch.

    During training, the anchor, positive, and negative images are
    concatenated into one batch of size 3 * batch_size.
    This function returns the anchor, positive, and negative indices
    which is the format expected by pytorch-metric-learning losses.

    Parameters
    ----------
    batch_size : int
        Number of triplets in the batch (not the concatenated size).
    device : str
        Device on which to create the index tensors.

    Returns
    -------
    anchor_idx : torch.Tensor[batch_size]
        Anchor index
    positive_idx : torch.Tensor[batch_size]
        positive index
    negative_idx : torch.Tensor[batch_size]
        negative index

    """
    # Anchors occupy [0, batch_size), positives [batch_size, 2 * batch_size),
    # and negatives [2 * batch_size, 3 * batch_size), so the i-th triplet is
    # simply (i, i + batch_size, i + 2 * batch_size).
    anchor_indices = torch.arange(batch_size, device=device)
    return anchor_indices, anchor_indices + batch_size, anchor_indices + 2 * batch_size


def add_augmentations(image_transform: v2.Compose, augmentations: dict[str, dict]) -> v2.Compose:
    """Insert random augmentations into the image transform, just before normalization.

    Parameters
    ----------
    image_transform : v2.Compose
        Preprocessing transform from the model registry. Its last step must be
        v2.Normalize.
    augmentations : dict[str, dict]
        Maps the name of each torchvision v2 transform (e.g. "ColorJitter") to its
        keyword arguments. Augmentations are applied in the order they are listed.

    Returns
    -------
    v2.Compose
        New transform with the augmentations included. The input is not modified.

    """
    *preprocessing_steps, normalize_step = image_transform.transforms
    assert isinstance(normalize_step, v2.Normalize)

    # Look up each augmentation by its class name in torchvision.transforms.v2
    augmentation_steps = [
        getattr(v2, augmentation_name)(**augmentation_arguments)
        for augmentation_name, augmentation_arguments in augmentations.items()
    ]

    # Augmenting after the resize means that the blur strength does not depend on the
    # resolution of the original image. Augmenting before the normalization is
    # required because ColorJitter expects pixel values in [0, 1].
    return v2.Compose([*preprocessing_steps, *augmentation_steps, normalize_step])


def compute_same_image_triplet_loss(
    embeddings: torch.Tensor,
    redistorted_anchor_embeddings: torch.Tensor,
    identity_labels: torch.Tensor,
    distortion_labels: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the triplet loss on copies of the same image with different distortions.

    The triplets are built as follows:
        - Anchor: a photo with its identity's distortion
        - Positive: the same photo with a second, random distortion
        - Negative: a photo of a different person with the same distortion as the anchor
    The anchor shares its distortion with the negative, so a model that encodes the
    distortion has a higher loss. All valid negatives in the batch are used.

    Parameters
    ----------
    embeddings : torch.Tensor
        Embeddings of shape (3 * batch_size, embedding_dim), with the anchors first.
    redistorted_anchor_embeddings : torch.Tensor
        Embeddings of shape (batch_size, embedding_dim) of the re-distorted anchors.
    identity_labels : torch.Tensor
        Identity of each row of embeddings, of shape (3 * batch_size,).
    distortion_labels : torch.Tensor
        First distortion of each row of embeddings, of shape (3 * batch_size,).
    margin : float
        Triplet loss margin.

    Returns
    -------
    loss : torch.Tensor
        Mean loss over the triplets that violate the margin.
    active_fraction : torch.Tensor
        Fraction of the triplets that violate the margin.

    """
    # Use Euclidean distances between unit vectors, like the recognition triplet loss
    batch_size = len(redistorted_anchor_embeddings)
    embeddings = F.normalize(embeddings)
    anchor_embeddings = embeddings[:batch_size]
    positive_embeddings = F.normalize(redistorted_anchor_embeddings)

    # Shape (batch_size, 1), to be compared with every negative
    positive_distances = (anchor_embeddings - positive_embeddings).norm(dim=1, keepdim=True)
    # Shape (batch_size, 3 * batch_size)
    negative_distances = torch.cdist(anchor_embeddings, embeddings)

    # Valid negatives show a different person, but have the same first distortion
    is_different_person = identity_labels[:batch_size, None] != identity_labels[None, :]
    is_same_distortion = distortion_labels[:batch_size, None] == distortion_labels[None, :]
    is_valid_negative = is_different_person & is_same_distortion

    triplet_losses = F.relu(positive_distances - negative_distances + margin)[is_valid_negative]

    # Average over the violating triplets only, which is also the default in
    # pytorch-metric-learning. The clamps avoid a division by zero.
    number_of_active_triplets = (triplet_losses > 0).sum()
    loss = triplet_losses.sum() / number_of_active_triplets.clamp(min=1)
    active_fraction = number_of_active_triplets / is_valid_negative.sum().clamp(min=1)
    return loss, active_fraction


def train(config: dict) -> None:
    """Train the face recognition model.

    After each epoch, the model is evaluated with nearest-neighbour retrieval on
    the validation split, and a checkpoint is saved if the validation
    precision@1 improves.

    Parameters
    ----------
    config : dict
        Settings from the YAML config file

    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the model and its image transform from the registry.
    ModelRegistry.set_config(config)
    retrieved_model = ModelRegistry.get_model(config["model_name"])
    model = retrieved_model.model.to(device)
    image_transform = retrieved_model.transform

    # Augmentations are only applied to the training images, so validation metrics
    # stay comparable between runs. Configs without this key use no augmentations.
    train_image_transform = image_transform
    if config.get("augmentations"):
        train_image_transform = add_augmentations(image_transform, config["augmentations"])

    # Optional second distortion, applied on top of the identity's distortion.
    # It is used either as data augmentation or by the same-image triplet loss.
    random_distortion = None
    if config.get("random_distortion"):
        random_distortion = RandomDistortion(**config["random_distortion"])

    # Weight of the same-image triplet loss, where 0 disables it.
    # Its negatives must share the anchor's distortion, so each identity needs one.
    same_image_triplet_weight = config.get("same_image_triplet_weight", 0.0)
    if same_image_triplet_weight > 0:
        assert config["correlated_distortions"], "same_image_triplet_weight requires correlated_distortions"

    # During training, each item is an (anchor, positive, negative) triplet with
    # labels sampled every epoch.
    train_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="train",
        transform=train_image_transform,
        correlated_distortions=config["correlated_distortions"],
        random_distortion=random_distortion,
        random_distortion_probability=config.get("random_distortion_probability", 0.0),
        return_redistorted_anchor=same_image_triplet_weight > 0,
    )

    # Lookup table: distortion label of each identity label
    if config["correlated_distortions"]:
        distortion_label_by_identity = torch.tensor(
            train_dataset.processor_index_by_identity, device=device,
        )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
    )

    # During validation, each item is a single image and its label.
    # Validation embeds every image once and evaluates nearest-neighbour
    # retrieval rather than computing a triplet loss.
    # Validation images are never distorted. If each person had a fixed distortion,
    # a model that encodes distortions would get a higher precision@1, and
    # checkpoints would be selected for using this shortcut.
    val_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="val",
        transform=image_transform,
        return_triplets=False,
        correlated_distortions=False,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
    )

    # Triplet loss
    loss_function = losses.TripletMarginLoss(margin=config["triplet_margin"])
    # Semi-hard miner
    # From the current batch, choose negatives that are
    # farther than the positive but still within the margin
    miner = miners.TripletMarginMiner(margin=config["triplet_margin"], type_of_triplets="semihard")
    trainable_parameters = list(model.parameters())

    # Optionally, train a classifier jointly with the model to predict the distortion.
    # Its gradient reversal layer trains the model to remove this information.
    # Configs without this key do not use the classifier.
    adversarial_classifier = None
    if config.get("adversarial_classifier"):
        # Distortion labels only exist when each identity is assigned a distortion
        assert config["correlated_distortions"], "adversarial_classifier requires correlated_distortions"
        adversarial_classifier = AdversarialClassifier(
            embedding_dim=config["embedding_dim"],
            number_of_distortions=len(CORRELATED_DISTORTION_PROCESSORS),
            reversal_strength=config["adversarial_reversal_strength"],
        ).to(device)
        trainable_parameters += list(adversarial_classifier.parameters())

    # A single optimizer updates both the model and the classifier (if enabled)
    optimizer = torch.optim.Adam(trainable_parameters, lr=config["learning_rate"])
    if config["weights_path"] is not None:
        checkpoint = torch.load(config["weights_path"], map_location="cpu")
        optimizer.load_state_dict(checkpoint["optimizer"])
        if adversarial_classifier is not None:
            adversarial_classifier.load_state_dict(checkpoint["adversarial_classifier"])

    # precision@1: nearest-neighbour classification accuracy
    # MAP@R: rewards ranking all of a person's other images near the top
    accuracy_calculator = AccuracyCalculator(
        include=("precision_at_1", "mean_average_precision_at_r"),
        device=torch.device("cpu"),
    )

    checkpoint_dir = Path(config["checkpoint_dir"]) / config["exp_name"]
    checkpoint_dir.mkdir(exist_ok=True)

    best_val_accuracy = 0.0

    for epoch in range(config["num_epochs"]):
        model.train()
        total_loss = 0.0
        # Loss and accuracy of the adversarial classifier, summed over the batches
        total_adversarial_loss = 0.0
        total_adversarial_accuracy = 0.0
        # Same-image triplet loss and its fraction of active triplets, summed over the batches
        total_same_image_loss = 0.0
        total_same_image_active_fraction = 0.0
        # step = 0
        # redistorted_anchor_img is a list with one batch of images if the same-image
        # triplet loss is enabled, and an empty list otherwise.
        for (
            anchor_img, positive_img, negative_img, anchor_label, negative_label, *redistorted_anchor_img
        ) in tqdm(train_dataloader):
            # Concatenate the triplet into one batch so the
            # model uses a single forward pass.
            # Positives use the same label as the anchor.
            images = torch.cat([anchor_img, positive_img, negative_img, *redistorted_anchor_img]).to(device)
            labels = torch.cat([anchor_label, anchor_label, negative_label]).to(device)

            # Separate the re-distorted anchors (if any), which come after the triplets,
            # so that they are only used by the same-image triplet loss
            all_embeddings = model(images)
            embeddings = all_embeddings[:len(labels)]
            redistorted_anchor_embeddings = all_embeddings[len(labels):]

            # Choose semi-hard triplets using the labels
            if config["hard_negative_mining"]:
                indices_tuple = miner(embeddings, labels)
            else:
                indices_tuple = dataset_triplet_indices(len(anchor_img), device)
            triplet_loss = loss_function(embeddings, labels, indices_tuple)
            loss = triplet_loss

            if adversarial_classifier is not None:
                # Predict the distortion of every image in the batch.
                # The loss is added (not subtracted) because the gradient reversal
                # layer already flips the sign of the gradient for the model.
                distortion_labels = distortion_label_by_identity[labels]
                distortion_logits = adversarial_classifier(embeddings)
                adversarial_loss = F.cross_entropy(distortion_logits, distortion_labels)
                loss = loss + adversarial_loss

                is_correct = distortion_logits.argmax(dim=1) == distortion_labels
                total_adversarial_loss += adversarial_loss.item()
                total_adversarial_accuracy += is_correct.float().mean().item()

            if same_image_triplet_weight > 0:
                # Pull together copies of the same photo with different distortions
                same_image_loss, same_image_active_fraction = compute_same_image_triplet_loss(
                    embeddings,
                    redistorted_anchor_embeddings,
                    identity_labels=labels,
                    distortion_labels=distortion_label_by_identity[labels],
                    margin=config["triplet_margin"],
                )
                loss = loss + same_image_triplet_weight * same_image_loss

                total_same_image_loss += same_image_loss.item()
                total_same_image_active_fraction += same_image_active_fraction.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Only the recognition triplet loss is added here. The other losses are
            # logged separately.
            total_loss += triplet_loss.item()

            # step += 1
            # if step % 100 == 0 and step > 0:
            #     train_loss = total_loss / step
            #     val_metrics = validate(model, val_dataloader, accuracy_calculator, device)
            #     val_accuracy = val_metrics["precision_at_1"]
            #     print(
            #         f"[Epoch {epoch + 1} step {step}] \ttrain loss: {train_loss:.3f}"
            #         f" \tval precision@1: {val_accuracy:.3f}"
            #         f" \tval MAP@R: {val_metrics['mean_average_precision_at_r']:.3f}",
            #     )

        # Average training loss over the epoch and validation metrics
        train_loss = total_loss / len(train_dataloader)
        val_metrics = validate(model, val_dataloader, accuracy_calculator, device)
        val_accuracy = val_metrics["precision_at_1"]
        print(
            f"[Epoch {epoch + 1}] \ttrain loss: {train_loss:.3f}"
            f" \tval precision@1: {val_accuracy:.3f}"
            f" \tval MAP@R: {val_metrics['mean_average_precision_at_r']:.3f}",
        )
        if adversarial_classifier is not None:
            # An accuracy near 1 / number_of_distortions means that the classifier
            # cannot find the distortion in the embeddings
            print(
                f"[Epoch {epoch + 1}] \tadversarial loss: {total_adversarial_loss / len(train_dataloader):.3f}"
                f" \tadversarial accuracy: {total_adversarial_accuracy / len(train_dataloader):.3f}",
            )

        if same_image_triplet_weight > 0:
            # An active fraction near 0 means that almost all triplets already satisfy
            # the margin, so the loss has little effect on the model
            print(
                f"[Epoch {epoch + 1}] \tsame-image loss: {total_same_image_loss / len(train_dataloader):.3f}"
                f" \tactive fraction: {total_same_image_active_fraction / len(train_dataloader):.3f}",
            )

        # Save checkpoints if validation metrics improved
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            if adversarial_classifier is not None:
                checkpoint["adversarial_classifier"] = adversarial_classifier.state_dict()
            torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch + 1}_acc_{val_accuracy:.3f}.pt")


def validate(
    model: nn.Module,
    val_dataloader: DataLoader,
    accuracy_calculator: AccuracyCalculator,
    device: str,
) -> dict[str, float]:
    """Evaluate the model with nearest-neighbour retrieval on the validation set.

    Parameters
    ----------
    model : nn.Module
        Embedding model to evaluate
    val_dataloader : DataLoader
        Dataloader yielding (image, label) batches from the validation split
    accuracy_calculator : AccuracyCalculator
        pytorch-metric-learning calculator
    device : str
        Device on which to run the model

    Returns
    -------
    dict[str, float]
        Metric names and their values

    """
    torch.cuda.empty_cache()
    model.eval()

    # Embed every validation image once, collecting embeddings and labels.
    val_embeddings = []
    val_labels = []
    with torch.no_grad():
        for images, labels in tqdm(val_dataloader):
            val_embeddings.append(model(images.to(device)))
            val_labels.append(labels.to(device))

    # Normalize to match the distance used by the triplet loss
    val_embeddings = F.normalize(torch.cat(val_embeddings))
    val_labels = torch.cat(val_labels)

    # Perform nearest-neighbour retrieval
    return accuracy_calculator.get_accuracy(val_embeddings, val_labels)


if __name__ == "__main__":
    # Read YAML config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    # Just in case our dataset is in $SLURM_TMPDIR
    parser.add_argument("--data_dir", type=str)
    args = parser.parse_args()

    with Path.open(args.config) as config_file:
        config = yaml.safe_load(config_file)

    # Override dataset directory in YAML path if specified in arguments
    if args.data_dir is not None:
        config["dataset_dir"] = args.data_dir

    train(config)
