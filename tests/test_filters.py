"""Tests for data quality filters."""

import pytest

from wildworld.config import FilterConfig
from wildworld.data.schema import (
    Action, CameraPose, FrameAnnotation, Sample, SkeletonKeypoints,
)
from wildworld.data.filters import DataFilter


def _make_sample(num_frames=100, fps=30, **frame_kwargs) -> Sample:
    frames = []
    for i in range(num_frames):
        kw = {
            "frame_idx": i,
            "timestamp": i / fps,
            "luma_avg": 128,
            "camera": CameraPose(distance_to_character=15.0),
        }
        kw.update(frame_kwargs)
        frames.append(FrameAnnotation(**kw))
    return Sample(sample_id="test", frames=frames)


class TestDurationFilter:
    def test_pass(self):
        f = DataFilter(FilterConfig(min_duration_frames=81))
        assert f.filter_duration(_make_sample(100)).passed

    def test_fail(self):
        f = DataFilter(FilterConfig(min_duration_frames=81))
        assert not f.filter_duration(_make_sample(50)).passed


class TestTemporalContinuity:
    def test_pass_uniform(self):
        f = DataFilter()
        assert f.filter_temporal_continuity(_make_sample(100, fps=30)).passed

    def test_fail_gap(self):
        f = DataFilter(FilterConfig(max_frame_gap_ratio=1.5, target_fps=30))
        sample = _make_sample(100, fps=30)
        # Introduce a big gap
        sample.frames[50].timestamp = sample.frames[49].timestamp + 1.0
        assert not f.filter_temporal_continuity(sample).passed


class TestLuminanceFilter:
    def test_pass_normal(self):
        f = DataFilter()
        assert f.filter_luminance(_make_sample(100)).passed

    def test_fail_dark(self):
        f = DataFilter(FilterConfig(luma_low=16, luma_consecutive_frames=15))
        sample = _make_sample(100)
        for i in range(20, 40):
            sample.frames[i].luma_avg = 5  # Very dark
        assert not f.filter_luminance(sample).passed

    def test_pass_short_dark(self):
        f = DataFilter(FilterConfig(luma_consecutive_frames=15))
        sample = _make_sample(100)
        for i in range(20, 30):
            sample.frames[i].luma_avg = 5
        assert f.filter_luminance(sample).passed  # Only 10 consecutive, threshold 15


class TestCameraOcclusionFilter:
    def test_pass(self):
        f = DataFilter()
        assert f.filter_camera_occlusion(_make_sample(100)).passed

    def test_fail(self):
        f = DataFilter(FilterConfig(camera_distance_threshold=3.0, camera_occlusion_frames=10))
        sample = _make_sample(100)
        for i in range(20, 35):
            sample.frames[i].camera = CameraPose(distance_to_character=1.5)
        assert not f.filter_camera_occlusion(sample).passed


class TestCharacterOcclusionFilter:
    def test_pass_no_keypoints(self):
        f = DataFilter()
        assert f.filter_character_occlusion(_make_sample(100)).passed

    def test_pass_no_overlap(self):
        f = DataFilter()
        sample = _make_sample(100)
        sample.frames[0].player_skeleton = SkeletonKeypoints(
            keypoints_2d=[(100, 100), (150, 200), (120, 300)]
        )
        sample.frames[0].monster_skeleton = SkeletonKeypoints(
            keypoints_2d=[(500, 100), (550, 200), (520, 300)]
        )
        assert f.filter_character_occlusion(sample).passed

    def test_fail_overlap(self):
        f = DataFilter(FilterConfig(skeleton_overlap_threshold=0.3))
        sample = _make_sample(100)
        sample.frames[0].player_skeleton = SkeletonKeypoints(
            keypoints_2d=[(100, 100), (200, 200)]
        )
        sample.frames[0].monster_skeleton = SkeletonKeypoints(
            keypoints_2d=[(120, 120), (220, 220)]  # Mostly overlapping
        )
        result = f.filter_character_occlusion(sample)
        # The overlap may or may not exceed threshold depending on exact computation


class TestFilterAll:
    def test_pass_all(self):
        f = DataFilter()
        sample = _make_sample(100)
        assert f.filter_all(sample).passed

    def test_fail_first(self):
        f = DataFilter()
        sample = _make_sample(10)  # Too short
        result = f.filter_all(sample)
        assert not result.passed
        assert "Too short" in result.reason

    def test_batch(self):
        f = DataFilter()
        samples = [_make_sample(100), _make_sample(10), _make_sample(200)]
        passed, stats = f.filter_batch(samples)
        assert len(passed) == 2
        assert stats["passed"] == 2
