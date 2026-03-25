"""Tests for CamCtrl and SkelCtrl models."""

import torch
import pytest

from wildworld.models.cam_ctrl import CamCtrl, PluckerEmbedding
from wildworld.models.skel_ctrl import SkelCtrl, SkeletonRenderer
from wildworld.models.state_ctrl import StateCtrl, AdaLNConditioner
from wildworld.config import StateEncoderConfig


class TestPluckerEmbedding:
    def test_output_shape_single(self):
        plucker = PluckerEmbedding(embed_dim=64)
        pos = torch.randn(2, 3)
        rot = torch.randn(2, 4)
        fov = torch.ones(2) * 60
        out = plucker(pos, rot, fov)
        assert out.shape == (2, 64)

    def test_output_shape_temporal(self):
        plucker = PluckerEmbedding(embed_dim=64)
        pos = torch.randn(2, 10, 3)
        rot = torch.randn(2, 10, 4)
        fov = torch.ones(2, 10) * 60
        out = plucker(pos, rot, fov)
        assert out.shape == (2, 10, 64)

    def test_plucker_coordinates(self):
        plucker = PluckerEmbedding(embed_dim=64)
        pos = torch.tensor([[0.0, 0.0, 0.0]])
        rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]])  # Identity
        fov = torch.tensor([60.0])
        coords = plucker.compute_plucker_from_pose(pos, rot, fov)
        assert coords.shape == (1, 6)


class TestCamCtrl:
    def test_forward(self):
        model = CamCtrl(embed_dim=64, dit_dim=128, num_frames=20)
        pos = torch.randn(2, 20, 3)
        rot = torch.randn(2, 20, 4)
        fov = torch.ones(2, 20) * 60
        out = model(pos, rot, fov)
        assert out.shape == (2, 20, 128)

    def test_gradient(self):
        model = CamCtrl(embed_dim=32, dit_dim=64, num_frames=10)
        pos = torch.randn(1, 10, 3, requires_grad=True)
        rot = torch.randn(1, 10, 4)
        fov = torch.ones(1, 10) * 60
        out = model(pos, rot, fov)
        out.sum().backward()
        assert pos.grad is not None


class TestSkeletonRenderer:
    def test_heatmap_shape(self):
        renderer = SkeletonRenderer(num_keypoints=17, embed_dim=64)
        kps = torch.randn(2, 17, 2) * 100 + 400
        heatmaps = renderer.render_heatmaps(kps)
        assert heatmaps.shape[:2] == (2, 17)

    def test_forward_shape(self):
        renderer = SkeletonRenderer(num_keypoints=17, embed_dim=64)
        kps = torch.randn(2, 17, 2) * 100 + 400
        out = renderer(kps)
        assert out.shape == (2, 64)


class TestSkelCtrl:
    def test_forward(self):
        model = SkelCtrl(embed_dim=64, dit_dim=128, num_frames=10)
        p_kps = torch.randn(2, 10, 17, 2) * 100
        m_kps = torch.randn(2, 10, 15, 2) * 100
        out = model(p_kps, m_kps)
        assert out.shape == (2, 10, 128)

    def test_gradient(self):
        model = SkelCtrl(embed_dim=32, dit_dim=64, num_frames=5)
        p_kps = torch.randn(1, 5, 17, 2, requires_grad=True)
        m_kps = torch.randn(1, 5, 15, 2)
        out = model(p_kps, m_kps)
        out.sum().backward()
        assert p_kps.grad is not None


class TestAdaLNConditioner:
    def test_forward(self):
        cond = AdaLNConditioner(embed_dim=64, dit_dim=128)
        state_emb = torch.randn(2, 64)
        dit_feat = torch.randn(2, 50, 128)
        out = cond(state_emb, dit_feat)
        assert out.shape == (2, 50, 128)


class TestStateCtrlFull:
    def test_autoregressive_predict(self):
        config = StateEncoderConfig(embed_dim=32, continuous_state_dim=10)
        model = StateCtrl(config, dit_dim=64)
        emb = torch.randn(2, 32)
        preds = model.autoregressive_predict(emb, num_frames=5)
        assert len(preds) == 5
        assert preds[0].shape == (2, 32)

    def test_condition_dit(self):
        config = StateEncoderConfig(embed_dim=32, continuous_state_dim=10)
        model = StateCtrl(config, dit_dim=64)
        emb = torch.randn(2, 32)
        features = torch.randn(2, 20, 64)
        out = model.condition_dit(emb, features)
        assert out.shape == (2, 20, 64)

    def test_training_loss(self):
        config = StateEncoderConfig(embed_dim=32, continuous_state_dim=10)
        model = StateCtrl(config, dit_dim=64)

        entity_discrete = [{"entity_type": torch.tensor([0]), "species_id": torch.tensor([1])}]
        entity_continuous = [torch.randn(1, 10)]
        global_discrete = {"stage": torch.tensor([0]), "weather": torch.tensor([1]), "time_of_day": torch.tensor([0])}
        global_continuous = torch.randn(1, 2)

        emb = model.encode_state(entity_discrete, entity_continuous, global_discrete, global_continuous)
        next_emb = model.encode_state(entity_discrete, [torch.randn(1, 10)], global_discrete, global_continuous)

        losses = model.compute_training_loss(
            emb, entity_continuous[0],
            entity_discrete[0], next_emb,
        )
        assert "total" in losses
        assert "predictor" in losses
        assert losses["total"].item() > 0
