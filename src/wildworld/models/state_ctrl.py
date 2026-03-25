"""StateCtrl: State-conditioned video generation module.

Combines state encoding, decoding, and prediction into a single module
that provides conditioning signals for a DiT video generation backbone.

The state embedding is aligned with video frames and injected into
intermediate DiT layers via adaptive layer normalization (adaLN).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wildworld.config import StateEncoderConfig
from wildworld.models.state_encoder import HierarchicalStateEncoder
from wildworld.models.losses import StateDecoderLoss, StatePredictorLoss


class AdaLNConditioner(nn.Module):
    """Adaptive Layer Normalization conditioning for DiT injection.

    Converts state embedding into scale and shift parameters
    for modulating DiT intermediate features.
    """

    def __init__(self, embed_dim: int, dit_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, dit_dim * 2),
        )

    def forward(
        self, state_embedding: torch.Tensor, dit_features: torch.Tensor
    ) -> torch.Tensor:
        """Apply adaptive layer norm conditioning.

        Args:
            state_embedding: (batch, embed_dim).
            dit_features: (batch, seq_len, dit_dim) intermediate DiT features.

        Returns:
            Modulated features: (batch, seq_len, dit_dim).
        """
        params = self.proj(state_embedding)  # (batch, dit_dim * 2)
        scale, shift = params.chunk(2, dim=-1)  # each (batch, dit_dim)
        scale = scale.unsqueeze(1)  # (batch, 1, dit_dim)
        shift = shift.unsqueeze(1)
        return dit_features * (1 + scale) + shift


class StateCtrl(nn.Module):
    """Complete StateCtrl module.

    Components:
    1. HierarchicalStateEncoder: encode game state → embedding
    2. StateDecoderLoss: reconstruct states from embedding (training)
    3. StatePredictorLoss: predict next-frame state (training + AR inference)
    4. AdaLNConditioner: inject embedding into DiT layers

    Usage:
        Training: encode states → compute decoder + predictor losses → condition DiT
        Inference: encode first-frame state → predict subsequent states autoregressively
    """

    def __init__(
        self,
        config: StateEncoderConfig | None = None,
        dit_dim: int = 1024,
    ):
        super().__init__()
        config = config or StateEncoderConfig()
        self.config = config
        d = config.embed_dim

        self.encoder = HierarchicalStateEncoder(config)
        self.decoder_loss = StateDecoderLoss(
            embed_dim=d,
            continuous_dim=config.continuous_state_dim,
        )
        self.predictor_loss = StatePredictorLoss(embed_dim=d)
        self.conditioner = AdaLNConditioner(embed_dim=d, dit_dim=dit_dim)

    def encode_state(
        self,
        entity_discrete: list[dict[str, torch.Tensor]],
        entity_continuous: list[torch.Tensor],
        global_discrete: dict[str, torch.Tensor],
        global_continuous: torch.Tensor,
        entity_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode game state into unified embedding."""
        return self.encoder(
            entity_discrete, entity_continuous,
            global_discrete, global_continuous, entity_mask,
        )

    def compute_training_loss(
        self,
        state_embeddings: torch.Tensor,
        target_continuous: torch.Tensor,
        target_discrete: dict[str, torch.Tensor],
        next_state_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined decoder + predictor loss.

        Args:
            state_embeddings: (batch, embed_dim) current frame embeddings.
            target_continuous: (batch, continuous_dim) ground truth continuous states.
            target_discrete: Dict of (batch,) ground truth discrete states.
            next_state_embeddings: (batch, embed_dim) next frame embeddings (optional).

        Returns:
            Dict with all loss components.
        """
        losses = self.decoder_loss(state_embeddings, target_continuous, target_discrete)

        if next_state_embeddings is not None:
            pred_loss = self.predictor_loss(state_embeddings, next_state_embeddings)
            losses["predictor"] = pred_loss
            losses["total"] = losses["total"] + pred_loss

        return losses

    def condition_dit(
        self, state_embedding: torch.Tensor, dit_features: torch.Tensor
    ) -> torch.Tensor:
        """Inject state conditioning into DiT features."""
        return self.conditioner(state_embedding, dit_features)

    def autoregressive_predict(
        self, initial_embedding: torch.Tensor, num_frames: int
    ) -> list[torch.Tensor]:
        """Predict state embeddings autoregressively from first frame.

        Used for StateCtrl-AR inference mode.

        Args:
            initial_embedding: (batch, embed_dim) first-frame state embedding.
            num_frames: Number of frames to predict.

        Returns:
            List of (batch, embed_dim) predicted embeddings for each frame.
        """
        embeddings = [initial_embedding]
        current = initial_embedding
        for _ in range(num_frames - 1):
            current = self.predictor_loss.predict(current)
            embeddings.append(current)
        return embeddings
