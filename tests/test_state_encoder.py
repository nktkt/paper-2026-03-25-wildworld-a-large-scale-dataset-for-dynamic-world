"""Tests for state encoder models."""

import torch
import pytest

from wildworld.config import StateEncoderConfig
from wildworld.models.state_encoder import (
    DiscreteStateEncoder, ContinuousStateEncoder,
    EntityEncoder, HierarchicalStateEncoder,
)


class TestDiscreteStateEncoder:
    def test_output_shape(self):
        enc = DiscreteStateEncoder({"weapon_type": 4, "stage": 5}, embed_dim=64)
        states = {"weapon_type": torch.tensor([0, 1, 2]), "stage": torch.tensor([3, 0, 1])}
        out = enc(states)
        assert out.shape == (3, 64)

    def test_single_category(self):
        enc = DiscreteStateEncoder({"cat": 10}, embed_dim=32)
        out = enc({"cat": torch.tensor([5])})
        assert out.shape == (1, 32)


class TestContinuousStateEncoder:
    def test_output_shape(self):
        enc = ContinuousStateEncoder(input_dim=18, embed_dim=128)
        x = torch.randn(4, 18)
        out = enc(x)
        assert out.shape == (4, 128)


class TestEntityEncoder:
    def test_output_shape(self):
        enc = EntityEncoder(
            discrete_categories={"entity_type": 2, "species_id": 30},
            continuous_dim=18, embed_dim=64,
        )
        d = {"entity_type": torch.tensor([0, 1]), "species_id": torch.tensor([5, 10])}
        c = torch.randn(2, 18)
        out = enc(d, c)
        assert out.shape == (2, 64)


class TestHierarchicalStateEncoder:
    def test_output_shape(self):
        config = StateEncoderConfig(embed_dim=64, continuous_state_dim=18)
        enc = HierarchicalStateEncoder(config)

        batch = 2
        # 2 entities (player + monster)
        entity_discrete = [
            {"entity_type": torch.tensor([0, 0]), "species_id": torch.tensor([0, 0])},
            {"entity_type": torch.tensor([1, 1]), "species_id": torch.tensor([5, 10])},
        ]
        entity_continuous = [
            torch.randn(batch, 18),
            torch.randn(batch, 18),
        ]
        global_discrete = {
            "stage": torch.tensor([0, 1]),
            "weather": torch.tensor([0, 2]),
            "time_of_day": torch.tensor([0, 1]),
        }
        global_continuous = torch.randn(batch, 2)

        out = enc(entity_discrete, entity_continuous, global_discrete, global_continuous)
        assert out.shape == (batch, 64)

    def test_gradient_flows(self):
        config = StateEncoderConfig(embed_dim=32, continuous_state_dim=10)
        enc = HierarchicalStateEncoder(config)

        entity_discrete = [{"entity_type": torch.tensor([0]), "species_id": torch.tensor([1])}]
        entity_continuous = [torch.randn(1, 10, requires_grad=True)]
        global_discrete = {"stage": torch.tensor([0]), "weather": torch.tensor([1]), "time_of_day": torch.tensor([0])}
        global_continuous = torch.randn(1, 2, requires_grad=True)

        out = enc(entity_discrete, entity_continuous, global_discrete, global_continuous)
        loss = out.sum()
        loss.backward()
        assert entity_continuous[0].grad is not None
