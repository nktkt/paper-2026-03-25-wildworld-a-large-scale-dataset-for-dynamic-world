"""Training losses for StateCtrl.

From Section 5.1:
- Decoder loss: ensure embedding preserves original states
- Predictor loss: supervise next-frame state prediction
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateDecoderLoss(nn.Module):
    """Reconstruct original states from state embeddings.

    Discrete states: classification loss (cross-entropy).
    Continuous states: regression loss (MSE).
    """

    def __init__(
        self,
        embed_dim: int = 256,
        continuous_dim: int = 18,
        discrete_categories: dict[str, int] | None = None,
    ):
        super().__init__()
        self.continuous_dim = continuous_dim
        categories = discrete_categories or {"entity_type": 2, "species_id": 30}

        # Continuous decoder
        self.continuous_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, continuous_dim),
        )

        # Discrete decoders (one classifier per category)
        self.discrete_decoders = nn.ModuleDict({
            name: nn.Linear(embed_dim, num_classes)
            for name, num_classes in categories.items()
        })

    def forward(
        self,
        state_embedding: torch.Tensor,
        target_continuous: torch.Tensor,
        target_discrete: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute decoder loss.

        Args:
            state_embedding: (batch, embed_dim).
            target_continuous: (batch, continuous_dim) ground truth.
            target_discrete: Dict of (batch,) integer tensors.

        Returns:
            Dict with 'total', 'continuous', 'discrete' losses.
        """
        # Continuous reconstruction
        pred_continuous = self.continuous_decoder(state_embedding)
        cont_loss = F.mse_loss(pred_continuous, target_continuous)

        # Discrete classification
        disc_loss = torch.tensor(0.0, device=state_embedding.device)
        count = 0
        for name, decoder in self.discrete_decoders.items():
            if name in target_discrete:
                logits = decoder(state_embedding)
                disc_loss = disc_loss + F.cross_entropy(logits, target_discrete[name])
                count += 1
        if count > 0:
            disc_loss = disc_loss / count

        total = cont_loss + disc_loss
        return {
            "total": total,
            "continuous": cont_loss,
            "discrete": disc_loss,
        }


class StatePredictorLoss(nn.Module):
    """Predict next-frame state embedding from current state embedding.

    Enhances temporal consistency and predictability.
    Used for StateCtrl-AR autoregressive inference.
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        current_embedding: torch.Tensor,
        next_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predictor loss.

        Args:
            current_embedding: (batch, embed_dim) at frame t.
            next_embedding: (batch, embed_dim) at frame t+1 (target).

        Returns:
            Scalar MSE loss.
        """
        predicted = self.predictor(current_embedding)
        return F.mse_loss(predicted, next_embedding.detach())

    def predict(self, current_embedding: torch.Tensor) -> torch.Tensor:
        """Predict next-frame state embedding (for autoregressive inference)."""
        return self.predictor(current_embedding)
