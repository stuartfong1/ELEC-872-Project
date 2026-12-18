"""Gradient reversal for the distortion classifier."""

import torch


class GradientReversal(torch.autograd.Function):
    """Pass embeddings through and reverse their gradients from the classifier."""

    @staticmethod
    def forward(ctx, embeddings, strength):
        ctx.strength = strength
        return embeddings.view_as(embeddings)

    @staticmethod
    def backward(ctx, embedding_gradients):
        return -ctx.strength * embedding_gradients, None


def face_gradient_projection(face_gradients, adversary_gradients):
    """Return the face gradient component along the adversary gradient.

    Parameters
    ----------
    face_gradients, adversary_gradients : torch.Tensor
        Gradients with respect to the batch of face embeddings.

    Returns
    -------
    torch.Tensor
        Projection in the flattened batch-embedding space, returned with the
        original shape. A zero adversary gradient yields a zero projection.
    """
    face = face_gradients.flatten()
    adversary = adversary_gradients.flatten()
    denominator = adversary.dot(adversary)
    safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return adversary_gradients * (face.dot(adversary) / safe_denominator)
