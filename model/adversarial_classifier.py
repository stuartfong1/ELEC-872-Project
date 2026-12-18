"""Predict the synthetic distortion class from a face embedding."""

from torch import nn

from model.gradient_reversal import GradientReversal


class AdversarialClassifier(nn.Module):
    """Three-layer ReLU classifier with gradient reversal at its input.

    Parameters
    ----------
    embedding_dim : int
        Size of the face embedding.
    num_metadata_classes : int
        Number of JPEG and sharpening classes.
    strength : float
        Scale of the reversed gradient sent to the face encoder.
    """

    def __init__(self, embedding_dim, num_metadata_classes, strength):
        super().__init__()
        self.strength = strength
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_metadata_classes),
        )

    def forward(self, embeddings):
        """Return the distortion logits without changing the forward embeddings."""
        return self.classifier(GradientReversal.apply(embeddings, self.strength))
