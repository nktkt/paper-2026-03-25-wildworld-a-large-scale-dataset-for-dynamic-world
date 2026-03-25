"""Tests for video processing utilities."""

import numpy as np
import pytest

from wildworld.data.schema import CameraPose
from wildworld.video.processing import (
    FrameExtractor, DepthProcessor, SkeletonProjector, SkeletonVisualizer,
)


class TestFrameExtractor:
    def test_subsample_ratio(self):
        ext = FrameExtractor(target_fps=16, source_fps=30)
        assert ext.subsample_ratio == 30 / 16

    def test_select_indices(self):
        ext = FrameExtractor(target_fps=16, source_fps=30)
        indices = ext.select_frame_indices(300, max_frames=81)
        assert len(indices) == 81
        assert indices[0] == 0
        assert all(indices[i] < indices[i + 1] for i in range(len(indices) - 1))

    def test_extract_for_training(self):
        ext = FrameExtractor(target_fps=16, source_fps=30)
        frames = list(range(300))
        selected = ext.extract_for_training(frames, num_frames=81)
        assert len(selected) == 81

    def test_extract_for_captioning(self):
        ext = FrameExtractor(target_fps=16, source_fps=30)
        frames = list(range(300))
        result = ext.extract_for_captioning(frames, caption_fps=1)
        assert len(result) == 10  # 300 frames @ 30fps = 10 seconds @ 1fps
        assert all(isinstance(r, tuple) for r in result)


class TestDepthProcessor:
    def test_normalize(self):
        depth = np.array([[0.5, 100, 500]], dtype=np.float32)
        normed = DepthProcessor.normalize_depth(depth, near=0.1, far=1000)
        assert normed.min() >= 0
        assert normed.max() <= 1

    def test_colorize(self):
        depth = np.random.rand(100, 100).astype(np.float32)
        colored = DepthProcessor.colorize_depth(depth)
        assert colored.shape == (100, 100, 3)
        assert colored.dtype == np.uint8

    def test_disparity(self):
        depth = np.ones((10, 10), dtype=np.float32) * 5.0
        disp = DepthProcessor.depth_to_disparity(depth, focal_length=500)
        assert np.allclose(disp, 100.0)


class TestSkeletonProjector:
    def test_project(self):
        proj = SkeletonProjector(image_width=960, image_height=544)
        kps = np.array([[5, 1, 10], [3, 2, 8]], dtype=np.float64)
        cam = CameraPose(position=(0, 0, 0), fov=60)
        result = proj.project(kps, cam)
        assert result.shape == (2, 2)

    def test_empty_keypoints(self):
        proj = SkeletonProjector()
        result = proj.project(np.zeros((0, 3)), CameraPose())
        assert result.shape == (0, 2)

    def test_project_sequence(self):
        proj = SkeletonProjector()
        kps_seq = [[(1, 0, 5), (2, 0, 5)]] * 10
        cams = [CameraPose(position=(0, 0, 0), fov=60)] * 10
        result = proj.project_sequence(kps_seq, cams)
        assert result.shape == (10, 2, 2)


class TestSkeletonVisualizer:
    def test_render(self):
        viz = SkeletonVisualizer(image_width=100, image_height=80)
        kps = np.array([[20, 30], [50, 60]], dtype=np.float64)
        canvas = viz.render_skeleton(kps, [(0, 1)])
        assert canvas.shape == (80, 100, 3)
        assert canvas.max() > 0  # Something was drawn
