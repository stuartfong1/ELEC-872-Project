import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from pytorch_metric_learning import losses, miners
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.transforms import v2

from data.face_dataset import CORRELATED_DISTORTION_PROCESSORS, FaceDataset
from model.adversarial_classifier import AdversarialClassifier
from model.gradient_reversal import face_gradient_projection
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


def build_train_transform(image_transform, augmentation_names):
    """Apply configured image augmentations before the usual preprocessing.

    Parameters
    ----------
    image_transform : callable
        Existing preprocessing for the selected face model.
    augmentation_names : list[str]
        Ordered names from the training YAML.

    Returns
    -------
    callable
        Transform to use for training images.
    """
    if not isinstance(augmentation_names, list):
        raise ValueError("augmentations must be a YAML list")
    available = {
        "ColorJitter": v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        "Blur": v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5)),
    }
    if any(name not in available for name in augmentation_names):
        raise ValueError("augmentations must contain only ColorJitter and Blur")
    if not augmentation_names:
        return image_transform
    # These transforms take PIL images, before the model's tensor normalization.
    return v2.Compose([*(available[name] for name in augmentation_names), image_transform])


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

    # Use the same seed across comparable experiment configs.
    if "seed" in config:
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])

    # Keep the usual preprocessing for validation and compose training augmentation separately.
    ModelRegistry.set_config(config)
    retrieved_model = ModelRegistry.get_model(config["model_name"])
    model = retrieved_model.model.to(device)
    image_transform = retrieved_model.transform
    use_adversary = config.get("adversarial_classifier", False)
    project_face_gradient = config.get("project_face_gradient", False)
    if project_face_gradient and not use_adversary:
        raise ValueError("project_face_gradient requires adversarial_classifier")

    # During training, each item is an (anchor, positive, negative) triplet with
    # labels sampled every epoch.
    train_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="train",
        return_distortion_labels=use_adversary,
        transform=build_train_transform(image_transform, config.get("augmentations", [])),
        correlated_distortions=config["correlated_distortions"],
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
    val_dataset = FaceDataset(
        dataset_dir=config["dataset_dir"],
        split="val",
        transform=image_transform,
        return_triplets=False,
        correlated_distortions=config["correlated_distortions"],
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
    adversary = None
    if use_adversary:
        reversal_strength = config.get("grl_strength", 1.0)
        if reversal_strength < 0:
            raise ValueError("grl_strength must be nonnegative")
        if project_face_gradient and reversal_strength == 0:
            raise ValueError("project_face_gradient requires positive grl_strength")
        adversary = AdversarialClassifier(
            config["embedding_dim"], len(CORRELATED_DISTORTION_PROCESSORS), reversal_strength,
        ).to(device)
        trainable_parameters.extend(adversary.parameters())
    optimizer = torch.optim.Adam(trainable_parameters, lr=config["learning_rate"])

    # precision@1: nearest-neighbour classification accuracy
    # MAP@R: rewards ranking all of a person's other images near the top
    accuracy_calculator = AccuracyCalculator(
        include=("precision_at_1", "mean_average_precision_at_r"),
        device=torch.device("cpu"),
    )

    checkpoint_dir = Path(config["checkpoint_dir"]) / config["exp_name"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = -float("inf")

    start_epoch = 0
    resume_checkpoint = config.get("resume_checkpoint")
    if resume_checkpoint:
        state = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
        if state["exp_name"] != config["exp_name"]:
            raise ValueError("Resume checkpoint belongs to a different experiment")
        start_epoch = state["epoch"]
        if not 0 < start_epoch < config["num_epochs"]:
            raise ValueError("num_epochs must exceed the checkpoint's completed epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if adversary is not None:
            adversary.load_state_dict(state["adversarial_classifier"])
        best_val_accuracy = state["best_val_accuracy"]
        random.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if device == "cuda" and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"])
        print(f"Resuming after epoch {start_epoch} from {resume_checkpoint}")

    for epoch in range(start_epoch, config["num_epochs"]):
        model.train()
        total_loss = 0.0
        total_distortion_loss = 0.0
        if adversary is not None:
            adversary.train()
        for batch in tqdm(train_dataloader):
            anchor_img, positive_img, negative_img, anchor_label, negative_label = batch[:5]
            # Concatenate the triplet into one batch so the
            # model uses a single forward pass.
            # Positives use the same label as the anchor.
            images = torch.cat([anchor_img, positive_img, negative_img]).to(device)
            labels = torch.cat([anchor_label, anchor_label, negative_label]).to(device)

            embeddings = model(images)

            # Choose semi-hard triplets using the labels
            if config["hard_negative_mining"]:
                indices_tuple = miner(embeddings, labels)
            else:
                indices_tuple = dataset_triplet_indices(len(anchor_img), device)
            face_loss = loss_function(embeddings, labels, indices_tuple)
            loss = face_loss
            if adversary is not None:
                # Match the anchor, positive, negative ordering in the embedding batch.
                distortion_labels = batch[5].T.reshape(-1).to(device)
                distortion_loss = F.cross_entropy(adversary(embeddings), distortion_labels)
                loss = loss + distortion_loss
                if project_face_gradient:
                    (face_gradient,) = torch.autograd.grad(face_loss, embeddings, retain_graph=True)
                    (distortion_gradient,) = torch.autograd.grad(distortion_loss, embeddings, retain_graph=True)
                    removed_component = face_gradient_projection(face_gradient, distortion_gradient)
                    # Subtract the face component only at the encoder's output.
                    # The classifier still receives its full distortion gradient.
                    embeddings.register_hook(
                        lambda combined_gradient, removed=removed_component: combined_gradient - removed
                    )
                total_distortion_loss += distortion_loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += face_loss.item()

        # Average training loss over the epoch and validation metrics
        train_loss = total_loss / len(train_dataloader)
        val_metrics = validate(model, val_dataloader, accuracy_calculator, device)
        val_accuracy = val_metrics["precision_at_1"]
        print(
            f"[Epoch {epoch + 1}] \ttrain loss: {train_loss:.3f}"
            f" \tval precision@1: {val_accuracy:.3f}"
            f" \tval MAP@R: {val_metrics['mean_average_precision_at_r']:.3f}",
        )

        if adversary is not None:
            print(f"[Epoch {epoch + 1}] train distortion loss: {total_distortion_loss / len(train_dataloader):.3f}")

        improved = val_accuracy > best_val_accuracy
        if improved:
            best_val_accuracy = val_accuracy

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if adversary is not None:
            checkpoint["adversarial_classifier"] = adversary.state_dict()
            checkpoint["metadata_classes"] = [processor.name for processor in CORRELATED_DISTORTION_PROCESSORS]
            checkpoint["grl_strength"] = adversary.strength
            checkpoint["project_face_gradient"] = project_face_gradient
        if improved:
            torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch + 1}_acc_{val_accuracy:.3f}.pt")

        checkpoint.update(
            exp_name=config["exp_name"],
            epoch=epoch + 1,
            best_val_accuracy=best_val_accuracy,
            python_rng_state=random.getstate(),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state() if device == "cuda" else None,
        )
        temporary_checkpoint = checkpoint_dir / ".last.pt.tmp"
        torch.save(checkpoint, temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint_dir / "last.pt")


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
    parser.add_argument("--weights_path", type=Path, help="Optional checkpoint for initialization")
    args = parser.parse_args()

    with Path.open(args.config) as config_file:
        config = yaml.safe_load(config_file)

    # Override dataset directory in YAML path if specified in arguments
    if args.data_dir is not None:
        config["dataset_dir"] = args.data_dir

    if args.weights_path is not None:
        config["weights_path"] = args.weights_path

    train(config)
