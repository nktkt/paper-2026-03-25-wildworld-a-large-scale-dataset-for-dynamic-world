"""Tests for PyTorch Dataset and DataLoader."""

import tempfile
from pathlib import Path

import torch
import pytest

from wildworld.data.synthetic import SyntheticDataGenerator
from wildworld.data.dataset import WildWorldDataset, create_dataloader, wildworld_collate_fn


class TestWildWorldDataset:
    def _setup_data(self, tmpdir, n=5, num_frames=100):
        gen = SyntheticDataGenerator(seed=42)
        data_dir = Path(tmpdir) / "data"
        data_dir.mkdir()
        for i in range(n):
            sample = gen.generate_sample(num_frames=num_frames, sample_id=f"test_{i}")
            sample.save(data_dir / f"{sample.sample_id}.json")
        return data_dir

    def test_length(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup_data(tmpdir, n=5)
            dataset = WildWorldDataset(data_dir, num_frames=81)
            assert len(dataset) == 5

    def test_getitem(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup_data(tmpdir, n=3)
            dataset = WildWorldDataset(data_dir, num_frames=81)
            item = dataset[0]
            assert "entity_discrete" in item
            assert "entity_continuous" in item
            assert "camera_poses" in item
            assert "action_ids" in item
            assert item["action_ids"].shape == (81, 3)
            assert item["camera_poses"].shape[0] == 81

    def test_dataloader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = self._setup_data(tmpdir, n=4)
            loader = create_dataloader(data_dir, batch_size=2, num_frames=81)
            batch = next(iter(loader))
            assert batch["action_ids"].shape == (2, 81, 3)
            assert len(batch["entity_continuous"]) == 2  # 2 entities
            assert batch["entity_continuous"][0].shape == (2, 81, 18)  # batch, frames, dim

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = WildWorldDataset(tmpdir)
            assert len(dataset) == 0
