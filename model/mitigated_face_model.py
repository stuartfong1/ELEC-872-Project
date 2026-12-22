from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MitigatedFaceModel(nn.Module):
    """Face recognition model followed by a trainable linear mitigation layer.

    The backbone is meant to stay frozen. Only the mitigation layer is trained
    (see train_mitigation.py), to remove distortion information from the embeddings.

    """

    def __init__(self, backbone: nn.Module, embedding_dim: int) -> None:
        """Initialize the MitigatedFaceModel class.

        Parameters
        ----------
        backbone : nn.Module
            Face recognition model that maps images to embeddings.
        embedding_dim : int
            Dimension D of the face embeddings.

        """
        super().__init__()
        self.backbone = backbone

        # A single D x D matrix. It starts as the identity matrix, so that the
        # embeddings are unchanged at the start of training.
        self.mitigation_layer = nn.Linear(embedding_dim, embedding_dim, bias=False)
        nn.init.eye_(self.mitigation_layer.weight)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute the mitigated embeddings.

        Parameters
        ----------
        images : torch.Tensor
            Preprocessed images of shape (batch_size, 3, height, width).

        Returns
        -------
        torch.Tensor
            Mitigated embeddings of shape (batch_size, embedding_dim), not normalized.

        """
        # The mitigation layer is trained on unit-norm embeddings
        original_embeddings = F.normalize(self.backbone(images))
        return self.mitigation_layer(original_embeddings)
