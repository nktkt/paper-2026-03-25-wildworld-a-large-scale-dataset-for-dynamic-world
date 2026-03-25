"""Video and frame processing utilities.

Handles frame extraction, depth map processing, and skeleton projection
for training and evaluation.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch

from wildworld.data.schema import CameraPose, SkeletonKeypoints

logger = logging.getLogger(__name__)


class FrameExtractor:
    """Extract and subsample frames from video sequences.

    Used for both training (81 frames @ 16 FPS) and evaluation
    (action-level caption generation at 1 FPS).
    """

    def __init__(self, target_fps: int = 16, source_fps: int = 30):
        self.target_fps = target_fps
        self.source_fps = source_fps

    @property
    def subsample_ratio(self) -> float:
        return self.source_fps / self.target_fps

    def select_frame_indices(
        self,
        total_frames: int,
        max_frames: int | None = None,
    ) -> list[int]:
        """Select frame indices for subsampling.

        Args:
            total_frames: Total number of available frames.
            max_frames: Maximum frames to select (e.g., 81 for training).

        Returns:
            List of selected frame indices.
        """
        step = self.subsample_ratio
        indices = []
        pos = 0.0
        while pos < total_frames:
            idx = int(round(pos))
            if idx < total_frames:
                indices.append(idx)
            pos += step
            if max_frames and len(indices) >= max_frames:
                break
        return indices

    def extract_for_training(
        self,
        frames: list,
        num_frames: int = 81,
    ) -> list:
        """Extract frames for training (81 frames at 16 FPS)."""
        indices = self.select_frame_indices(len(frames), max_frames=num_frames)
        return [frames[i] for i in indices]

    def extract_for_captioning(
        self,
        frames: list,
        caption_fps: int = 1,
    ) -> list[tuple[int, object]]:
        """Extract frames for caption generation (1 FPS).

        Returns (frame_index, frame) pairs.
        """
        step = self.source_fps / caption_fps
        result = []
        pos = 0.0
        while pos < len(frames):
            idx = int(round(pos))
            if idx < len(frames):
                result.append((idx, frames[idx]))
            pos += step
        return result


class DepthProcessor:
    """Process depth maps for training and visualization."""

    @staticmethod
    def normalize_depth(
        depth: np.ndarray,
        near: float = 0.1,
        far: float = 1000.0,
    ) -> np.ndarray:
        """Normalize depth values to [0, 1] range.

        Args:
            depth: Raw depth map (H, W).
            near: Near clip plane.
            far: Far clip plane.

        Returns:
            Normalized depth map in [0, 1].
        """
        depth = np.clip(depth, near, far)
        return (depth - near) / (far - near)

    @staticmethod
    def depth_to_disparity(
        depth: np.ndarray,
        focal_length: float,
        baseline: float = 1.0,
    ) -> np.ndarray:
        """Convert depth to disparity map."""
        safe_depth = np.maximum(depth, 1e-6)
        return focal_length * baseline / safe_depth

    @staticmethod
    def colorize_depth(
        depth: np.ndarray,
        cmap: str = "viridis",
    ) -> np.ndarray:
        """Colorize a depth map for visualization.

        Args:
            depth: Normalized depth map [0, 1] shape (H, W).

        Returns:
            Colorized depth (H, W, 3) uint8.
        """
        normalized = np.clip(depth, 0, 1)
        # Simple grayscale-to-color mapping without matplotlib
        r = (normalized * 255).astype(np.uint8)
        g = ((1 - normalized) * 255).astype(np.uint8)
        b = np.full_like(r, 128)
        return np.stack([r, g, b], axis=-1)


class SkeletonProjector:
    """Project 3D skeletal keypoints to 2D screen coordinates.

    Uses full perspective projection with camera intrinsics/extrinsics.
    """

    def __init__(
        self,
        image_width: int = 960,
        image_height: int = 544,
    ):
        self.image_width = image_width
        self.image_height = image_height

    def project(
        self,
        keypoints_3d: np.ndarray,
        camera_pose: CameraPose,
    ) -> np.ndarray:
        """Project 3D keypoints to 2D screen coordinates.

        Args:
            keypoints_3d: (N, 3) world-space keypoints.
            camera_pose: Camera parameters.

        Returns:
            (N, 2) screen-space keypoints.
        """
        if len(keypoints_3d) == 0:
            return np.zeros((0, 2))

        kps = np.array(keypoints_3d, dtype=np.float64)
        cam_pos = np.array(camera_pose.position, dtype=np.float64)

        # Transform to camera space (simplified - translation only)
        kps_cam = kps - cam_pos

        # Rotation from quaternion
        q = np.array(camera_pose.rotation, dtype=np.float64)
        rot_mat = self._quat_to_rotation_matrix(q)
        kps_cam = (rot_mat @ kps_cam.T).T

        # Perspective projection
        fov_rad = math.radians(camera_pose.fov)
        fx = (self.image_width / 2) / math.tan(fov_rad / 2)
        fy = fx  # Assume square pixels
        cx = self.image_width / 2
        cy = self.image_height / 2

        z = np.maximum(kps_cam[:, 2], 0.01)
        screen_x = fx * kps_cam[:, 0] / z + cx
        screen_y = fy * kps_cam[:, 1] / z + cy

        return np.stack([screen_x, screen_y], axis=-1)

    def project_sequence(
        self,
        keypoints_3d_seq: list[list[tuple[float, float, float]]],
        camera_poses: list[CameraPose],
    ) -> np.ndarray:
        """Project a sequence of 3D keypoints across frames.

        Args:
            keypoints_3d_seq: List of frames, each with N keypoints.
            camera_poses: List of camera poses per frame.

        Returns:
            (num_frames, N, 2) projected 2D keypoints.
        """
        results = []
        for kps_3d, cam in zip(keypoints_3d_seq, camera_poses):
            kps_arr = np.array(kps_3d, dtype=np.float64) if kps_3d else np.zeros((0, 3))
            projected = self.project(kps_arr, cam)
            results.append(projected)
        return np.array(results)

    @staticmethod
    def _quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """Convert quaternion (x, y, z, w) to 3x3 rotation matrix."""
        x, y, z, w = q
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
            [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
        ])


class SkeletonVisualizer:
    """Render skeleton keypoints for visualization and SkelCtrl input."""

    # Joint connections for player (17-keypoint human pose)
    PLAYER_CONNECTIONS = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # Head
        (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),  # Arms
        (5, 11), (6, 12), (11, 12),  # Torso
        (11, 13), (12, 14), (13, 15), (14, 16),  # Legs
    ]

    # Joint connections for monster (15-keypoint quadruped)
    MONSTER_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3),  # Spine
        (1, 4), (4, 5), (5, 6),  # Front legs
        (1, 7), (7, 8), (8, 9),  # Front legs (other)
        (2, 10), (10, 11), (11, 12),  # Rear legs
        (2, 13), (13, 14),  # Tail
    ]

    def __init__(self, image_width: int = 960, image_height: int = 544):
        self.width = image_width
        self.height = image_height

    def render_skeleton(
        self,
        keypoints_2d: np.ndarray,
        connections: list[tuple[int, int]],
        color: tuple[int, int, int] = (255, 0, 0),
    ) -> np.ndarray:
        """Render skeleton as an RGB image.

        Args:
            keypoints_2d: (N, 2) screen coordinates.
            connections: List of (joint_a, joint_b) pairs.
            color: RGB color for the skeleton.

        Returns:
            (H, W, 3) uint8 image.
        """
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Draw connections (bones)
        for a, b in connections:
            if a < len(keypoints_2d) and b < len(keypoints_2d):
                pt1 = (int(keypoints_2d[a, 0]), int(keypoints_2d[a, 1]))
                pt2 = (int(keypoints_2d[b, 0]), int(keypoints_2d[b, 1]))
                self._draw_line(canvas, pt1, pt2, color)

        # Draw keypoints
        for kp in keypoints_2d:
            cx, cy = int(kp[0]), int(kp[1])
            self._draw_circle(canvas, cx, cy, 3, color)

        return canvas

    @staticmethod
    def _draw_line(
        canvas: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int],
        color: tuple[int, int, int], thickness: int = 2,
    ) -> None:
        """Draw a line on canvas using Bresenham's algorithm."""
        h, w = canvas.shape[:2]
        x0, y0 = pt1
        x1, y1 = pt2
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for tx in range(-thickness // 2, thickness // 2 + 1):
                for ty in range(-thickness // 2, thickness // 2 + 1):
                    px, py = x0 + tx, y0 + ty
                    if 0 <= px < w and 0 <= py < h:
                        canvas[py, px] = color
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    @staticmethod
    def _draw_circle(
        canvas: np.ndarray, cx: int, cy: int, radius: int,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a filled circle on canvas."""
        h, w = canvas.shape[:2]
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    px, py = cx + dx, cy + dy
                    if 0 <= px < w and 0 <= py < h:
                        canvas[py, px] = color
