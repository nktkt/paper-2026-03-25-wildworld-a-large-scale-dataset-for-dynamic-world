"""Tests for synthetic data generator."""

import pytest

from wildworld.data.synthetic import SyntheticDataGenerator


class TestSyntheticDataGenerator:
    def test_generate_sample(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=100)
        assert sample.num_frames == 100
        assert sample.sample_id.startswith("syn_")

    def test_deterministic(self):
        gen1 = SyntheticDataGenerator(seed=42)
        gen2 = SyntheticDataGenerator(seed=42)
        s1 = gen1.generate_sample(num_frames=50, sample_id="test")
        s2 = gen2.generate_sample(num_frames=50, sample_id="test")
        assert s1.frames[0].player_state.position == s2.frames[0].player_state.position

    def test_action_changes(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=200, num_action_changes=5)
        segments = sample.action_segments
        assert len(segments) >= 2  # At least some action changes

    def test_generate_batch(self):
        gen = SyntheticDataGenerator(seed=42)
        batch = gen.generate_batch(n=5, num_frames=50)
        assert len(batch) == 5
        ids = [s.sample_id for s in batch]
        assert len(set(ids)) == 5  # All unique

    def test_realistic_dynamics(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=100)
        # Health should decrease during attacks
        first_health = sample.frames[0].monster_state.health
        last_health = sample.frames[-1].monster_state.health
        # Monster health should generally decrease (not always due to randomness)
        assert last_health <= first_health

    def test_skeleton_keypoints(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=10)
        assert len(sample.frames[0].player_skeleton.keypoints_3d) == 17
        assert len(sample.frames[0].monster_skeleton.keypoints_3d) == 15
