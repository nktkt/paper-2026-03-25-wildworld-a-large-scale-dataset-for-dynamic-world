"""State encoder: discrete embeddings + continuous MLP + hierarchical transformer.

From Section 5.1:
- Discrete states (monster type, weapon) → trainable embeddings
- Continuous states (coordinates, health) → MLP → same feature space
- Entity-level encoder → per-entity representation
- Global-level transformer → unified state embedding across entities
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wildworld.config import StateEncoderConfig


class DiscreteStateEncoder(nn.Module):
    """Encode discrete categorical states via trainable embeddings."""

    def __init__(self, categories: dict[str, int], embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.embeddings = nn.ModuleDict({
            name: nn.Embedding(num_classes, embed_dim)
            for name, num_classes in categories.items()
        })

    def forward(self, discrete_states: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode discrete states.

        Args:
            discrete_states: Dict mapping category name to tensor of indices (batch,).

        Returns:
            Sum of embeddings: (batch, embed_dim).
        """
        total = None
        for name, embed_layer in self.embeddings.items():
            if name in discrete_states:
                emb = embed_layer(discrete_states[name])
                total = emb if total is None else total + emb
        if total is None:
            batch_size = next(iter(discrete_states.values())).shape[0]
            return torch.zeros(batch_size, self.embed_dim, device=next(iter(discrete_states.values())).device)
        return total


class ContinuousStateEncoder(nn.Module):
    """Encode continuous states via MLP into the same feature space."""

    def __init__(self, input_dim: int = 18, embed_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, continuous_states: torch.Tensor) -> torch.Tensor:
        """Encode continuous state vector.

        Args:
            continuous_states: (batch, input_dim) tensor.

        Returns:
            (batch, embed_dim) tensor.
        """
        return self.mlp(continuous_states)


class EntityEncoder(nn.Module):
    """Per-entity state aggregation.

    Combines discrete + continuous encodings for one entity.
    """

    def __init__(
        self,
        discrete_categories: dict[str, int],
        continuous_dim: int = 18,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.discrete_enc = DiscreteStateEncoder(discrete_categories, embed_dim)
        self.continuous_enc = ContinuousStateEncoder(continuous_dim, embed_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        discrete_states: dict[str, torch.Tensor],
        continuous_states: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a single entity's state.

        Returns:
            (batch, embed_dim) entity embedding.
        """
        d_emb = self.discrete_enc(discrete_states)
        c_emb = self.continuous_enc(continuous_states)
        return self.fusion(torch.cat([d_emb, c_emb], dim=-1))


class HierarchicalStateEncoder(nn.Module):
    """Hierarchical state encoder with entity-level and global-level transformers.

    Produces a unified state embedding representation across all entities.
    """

    def __init__(self, config: StateEncoderConfig):
        super().__init__()
        self.config = config
        d = config.embed_dim

        # Entity encoders (player + monsters share architecture)
        self.entity_encoder = EntityEncoder(
            discrete_categories={"entity_type": 2, "species_id": 30},
            continuous_dim=config.continuous_state_dim,
            embed_dim=d,
        )

        # Global state encoder
        self.global_encoder = EntityEncoder(
            discrete_categories={
                k: v for k, v in config.num_discrete_categories.items()
                if k in ("stage", "weather", "time_of_day")
            },
            continuous_dim=2,  # timestamp, recording_time
            embed_dim=d,
        )

        # Entity-level transformer
        entity_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=config.num_heads,
            dim_feedforward=d * 4, dropout=config.dropout,
            batch_first=True,
        )
        self.entity_transformer = nn.TransformerEncoder(
            entity_layer, num_layers=config.num_entity_transformer_layers,
        )

        # Global-level transformer
        global_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=config.num_heads,
            dim_feedforward=d * 4, dropout=config.dropout,
            batch_first=True,
        )
        self.global_transformer = nn.TransformerEncoder(
            global_layer, num_layers=config.num_global_transformer_layers,
        )

        # Positional embeddings for entities
        self.entity_pos = nn.Embedding(config.max_entities, d)

        # Output projection
        self.output_proj = nn.Linear(d, d)

    def forward(
        self,
        entity_discrete: list[dict[str, torch.Tensor]],
        entity_continuous: list[torch.Tensor],
        global_discrete: dict[str, torch.Tensor],
        global_continuous: torch.Tensor,
        entity_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode all entities + global state into unified embedding.

        Args:
            entity_discrete: List of dicts for each entity's discrete states.
            entity_continuous: List of (batch, continuous_dim) tensors.
            global_discrete: Dict of global discrete states.
            global_continuous: (batch, 2) tensor (timestamp, recording_time).
            entity_mask: (batch, num_entities) boolean mask. True = valid entity.

        Returns:
            (batch, embed_dim) unified state embedding.
        """
        batch_size = entity_continuous[0].shape[0]
        device = entity_continuous[0].device
        num_entities = len(entity_discrete)

        # Encode each entity
        entity_embeddings = []
        for i, (d_states, c_states) in enumerate(zip(entity_discrete, entity_continuous)):
            emb = self.entity_encoder(d_states, c_states)
            pos = self.entity_pos(torch.tensor(i, device=device)).unsqueeze(0).expand(batch_size, -1)
            entity_embeddings.append(emb + pos)

        # Stack entities: (batch, num_entities, embed_dim)
        entity_seq = torch.stack(entity_embeddings, dim=1)

        # Entity-level transformer
        if entity_mask is not None:
            # Invert mask for transformer (True = ignored)
            src_key_padding_mask = ~entity_mask
        else:
            src_key_padding_mask = None
        entity_out = self.entity_transformer(entity_seq, src_key_padding_mask=src_key_padding_mask)

        # Encode global state
        global_emb = self.global_encoder(global_discrete, global_continuous)

        # Combine: prepend global token
        combined = torch.cat([global_emb.unsqueeze(1), entity_out], dim=1)

        # Global-level transformer
        global_out = self.global_transformer(combined)

        # Take the global token as the unified representation
        unified = global_out[:, 0, :]

        return self.output_proj(unified)
