from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from model.gradient_reversal import GradientReversal


class AdversarialClassifier(nn.Module):
    """Predict the distortion of an image from its face embedding.

    The classifier is trained to minimize its cross-entropy loss. The gradient
    reversal layer before it makes the face recognition model maximize the same loss,
    which encourages embeddings that do not contain information about the distortion.

    """

    def __init__(
        self,
        embedding_dim: int,
        number_of_distortions: int,
        reversal_strength: float,
    ) -> None:
        """Initialize the AdversarialClassifier class.

        Parameters
        ----------
        embedding_dim : int
            Dimension of the face embeddings.
        number_of_distortions : int
            Number of distortion classes to predict.
        reversal_strength : float
            Scale of the reversed gradient passed to the face recognition model.
            It does not affect the gradient of the classifier's own weights.

        """
        super().__init__()
        self.reversal_strength = reversal_strength

        # 3-layer ReLU network with layer widths [64, 64, number_of_distortions]
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, number_of_distortions),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute the distortion logits.

        Parameters
        ----------
        embeddings : torch.Tensor
            Face embeddings of shape (batch_size, embedding_dim), before normalization.

        Returns
        -------
        torch.Tensor
            Logits of shape (batch_size, number_of_distortions).

        """
        # The triplet loss and the evaluation only use the direction of the embeddings.
        # Normalizing here means that the classifier sees the same information, and that
        # the model cannot fool it by only changing the length of the embeddings.
        normalized_embeddings = F.normalize(embeddings)
        reversed_embeddings = GradientReversal.apply(normalized_embeddings, self.reversal_strength)
        return self.layers(reversed_embeddings)
