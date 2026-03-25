"""Tests for training pipeline."""

import tempfile
from pathlib import Path

import torch
import pytest

from wildworld.config import StateEncoderConfig
from wildworld.data.synthetic import SyntheticDataGenerator
from wildworld.data.dataset import create_dataloader
from wildworld.models.state_ctrl import StateCtrl
from wildworld.models.cam_ctrl import CamCtrl
from wildworld.models.skel_ctrl import SkelCtrl
from wildworld.training.trainer import Trainer, TrainingConfig


class TestTrainer:
    def _setup(self, tmpdir, n=4, num_frames=50):
        gen = SyntheticDataGenerator(seed=42)
        data_dir = Path(tmpdir) / "data"
        data_dir.mkdir()
        for i in range(n):
            sample = gen.generate_sample(num_frames=num_frames, sample_id=f"train_{i}")
            sample.save(data_dir / f"{sample.sample_id}.json")
        return data_dir

    def test_train_state_ctrl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup(tmpdir, n=4)
            config = TrainingConfig(
                model_type="state_ctrl",
                max_iterations=3,
                batch_size=2,
                learning_rate=1e-3,
                output_dir=Path(tmpdir) / "ckpt",
                log_interval=1,
                save_interval=999,
            )
            model = StateCtrl(
                StateEncoderConfig(embed_dim=32, continuous_state_dim=18),
                dit_dim=64,
            )
            loader = create_dataloader(data_dir, batch_size=2, num_frames=81)
            trainer = Trainer(config)
            metrics = trainer.train(model, loader)
            assert metrics.num_steps >= 3
            assert metrics.avg_loss > 0

    def test_train_cam_ctrl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup(tmpdir, n=4)
            config = TrainingConfig(
                model_type="cam_ctrl",
                max_iterations=2,
                batch_size=2,
                output_dir=Path(tmpdir) / "ckpt",
            )
            model = CamCtrl(embed_dim=32, dit_dim=64, num_frames=81)
            loader = create_dataloader(data_dir, batch_size=2, num_frames=81)
            trainer = Trainer(config)
            metrics = trainer.train(model, loader)
            assert metrics.num_steps >= 2

    def test_train_skel_ctrl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup(tmpdir, n=4)
            config = TrainingConfig(
                model_type="skel_ctrl",
                max_iterations=2,
                batch_size=2,
                output_dir=Path(tmpdir) / "ckpt",
            )
            model = SkelCtrl(embed_dim=32, dit_dim=64, num_frames=81)
            loader = create_dataloader(data_dir, batch_size=2, num_frames=81)
            trainer = Trainer(config)
            metrics = trainer.train(model, loader)
            assert metrics.num_steps >= 2

    def test_checkpoint_saved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup(tmpdir, n=2)
            ckpt_dir = Path(tmpdir) / "ckpt"
            config = TrainingConfig(
                max_iterations=2,
                batch_size=2,
                output_dir=ckpt_dir,
                save_interval=999,
            )
            model = StateCtrl(
                StateEncoderConfig(embed_dim=32, continuous_state_dim=18),
                dit_dim=64,
            )
            loader = create_dataloader(data_dir, batch_size=2, num_frames=81)
            Trainer(config).train(model, loader)
            assert (ckpt_dir / "checkpoint_final.pt").exists()

    def test_metrics_summary(self):
        from wildworld.training.trainer import TrainingMetrics

        m = TrainingMetrics(total_loss=10.0, num_steps=5, elapsed_seconds=2.0)
        s = m.summary()
        assert s["avg_total_loss"] == 2.0
        assert s["steps_per_second"] == 2.5
