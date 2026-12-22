from __future__ import annotations

import torch


class GradientReversal(torch.autograd.Function):
    """Identity function whose gradient is reversed and scaled in the backward pass.

    Use it through GradientReversal.apply(embeddings, reversal_strength).

    """

    @staticmethod
    def forward(ctx, embeddings: torch.Tensor, reversal_strength: float) -> torch.Tensor:
        """Return the embeddings unchanged.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Stores the values that are needed in the backward pass.
        embeddings : torch.Tensor
            Input of any shape.
        reversal_strength : float
            Non-negative factor that scales the reversed gradient.

        Returns
        -------
        torch.Tensor
            Same values as the input.

        """
        ctx.reversal_strength = reversal_strength
        # view_as creates a new tensor object, so that autograd records this operation
        return embeddings.view_as(embeddings)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Multiply the gradient by -reversal_strength.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Contains the reversal strength saved in the forward pass.
        gradient : torch.Tensor
            Gradient of the loss with respect to the output of forward.

        Returns
        -------
        tuple[torch.Tensor, None]
            Gradient for each input of forward. The reversal strength is a
            constant, so its gradient is None.

        """
        return -ctx.reversal_strength * gradient, None
