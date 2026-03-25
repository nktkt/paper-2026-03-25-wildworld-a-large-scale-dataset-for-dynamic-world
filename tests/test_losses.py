"""Tests for training losses."""

import torch
import pytest

from wildworld.models.losses import StateDecoderLoss, StatePredictorLoss


class TestStateDecoderLoss:
    def test_forward(self):
        loss_fn = StateDecoderLoss(embed_dim=64, continuous_dim=18)
        emb = torch.randn(4, 64)
        target_c = torch.randn(4, 18)
        target_d = {"entity_type": torch.tensor([0, 1, 0, 1]), "species_id": torch.tensor([5, 10, 3, 7])}
        result = loss_fn(emb, target_c, target_d)
        assert "total" in result
        assert "continuous" in result
        assert "discrete" in result
        assert result["total"].item() > 0

    def test_gradient(self):
        loss_fn = StateDecoderLoss(embed_dim=32, continuous_dim=10)
        emb = torch.randn(2, 32, requires_grad=True)
        target_c = torch.randn(2, 10)
        target_d = {"entity_type": torch.tensor([0, 1])}
        result = loss_fn(emb, target_c, target_d)
        result["total"].backward()
        assert emb.grad is not None


class TestStatePredictorLoss:
    def test_forward(self):
        loss_fn = StatePredictorLoss(embed_dim=64)
        current = torch.randn(4, 64)
        next_emb = torch.randn(4, 64)
        loss = loss_fn(current, next_emb)
        assert loss.item() > 0

    def test_predict(self):
        loss_fn = StatePredictorLoss(embed_dim=32)
        current = torch.randn(2, 32)
        predicted = loss_fn.predict(current)
        assert predicted.shape == (2, 32)

    def test_gradient(self):
        loss_fn = StatePredictorLoss(embed_dim=32)
        current = torch.randn(2, 32, requires_grad=True)
        next_emb = torch.randn(2, 32)
        loss = loss_fn(current, next_emb)
        loss.backward()
        assert current.grad is not None
