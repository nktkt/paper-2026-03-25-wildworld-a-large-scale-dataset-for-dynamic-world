"""Tests for data schema."""

import json
import tempfile
from pathlib import Path

import pytest

from wildworld.data.schema import (
    Action, EntityState, GlobalState, CameraPose,
    SkeletonKeypoints, FrameAnnotation, Sample,
)


class TestAction:
    def test_triplet(self):
        a = Action(weapon_type=1, bank_id=5, motion_id=100)
        assert a.triplet == (1, 5, 100)

    def test_category_movement(self):
        assert Action(bank_id=0).action_category == "movement"
        assert Action(bank_id=2).action_category == "movement"

    def test_category_fast_displacement(self):
        assert Action(bank_id=3).action_category == "fast_displacement"

    def test_category_attack(self):
        assert Action(bank_id=10).action_category == "attack"


class TestEntityState:
    def test_health_ratio(self):
        s = EntityState(health=50, max_health=100)
        assert s.health_ratio == 0.5

    def test_health_ratio_zero(self):
        s = EntityState(health=0, max_health=0)
        assert s.health_ratio == 0.0

    def test_continuous_vector(self):
        s = EntityState()
        vec = s.to_continuous_vector()
        assert isinstance(vec, list)
        assert len(vec) > 10

    def test_discrete_dict(self):
        s = EntityState(entity_type="player", species_id=5)
        d = s.to_discrete_dict()
        assert d["entity_type"] == 0
        assert d["species_id"] == 5


class TestSample:
    def _make_sample(self, num_frames=100):
        frames = []
        for i in range(num_frames):
            action = Action(weapon_type=0, bank_id=5 if i < 50 else 10, motion_id=i % 20)
            frames.append(FrameAnnotation(
                frame_idx=i, timestamp=i / 30.0,
                player_action=action,
                luma_avg=128,
            ))
        return Sample(sample_id="test001", frames=frames)

    def test_num_frames(self):
        s = self._make_sample()
        assert s.num_frames == 100

    def test_duration(self):
        s = self._make_sample()
        assert s.duration_seconds > 0

    def test_action_segments(self):
        s = self._make_sample()
        segments = s.action_segments
        assert len(segments) >= 2  # At least 2 because bank_id changes at frame 50

    def test_save_and_load(self):
        s = self._make_sample(20)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.json"
            s.save(path)
            loaded = Sample.load(path)
            assert loaded.sample_id == s.sample_id
            assert loaded.num_frames == s.num_frames
            assert loaded.frames[0].player_action.bank_id == s.frames[0].player_action.bank_id

    def test_empty_sample(self):
        s = Sample()
        assert s.num_frames == 0
        assert s.duration_seconds == 0.0
        assert s.action_segments == []
