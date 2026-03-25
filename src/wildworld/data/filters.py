"""Data quality filters from Section 3.3.

Implements all 5 filters:
1. Duration Filtering - discard samples < 81 frames
2. Temporal Continuity Filtering - discard if gap > 1.5x target interval
3. Luminance Filtering - discard if >15 consecutive extreme-luma frames
4. Camera Occlusion Filtering - discard if camera too close for sustained period
5. Character Occlusion Filtering - discard if skeleton overlap > 30% in first frame
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from wildworld.config import FilterConfig
from wildworld.data.schema import Sample

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Result of filtering a sample."""

    passed: bool
    reason: str = ""


class DataFilter:
    """Apply all WildWorld quality filters to samples."""

    def __init__(self, config: FilterConfig | None = None):
        self.config = config or FilterConfig()

    def filter_duration(self, sample: Sample) -> FilterResult:
        """Discard samples shorter than min_duration_frames."""
        if sample.num_frames < self.config.min_duration_frames:
            return FilterResult(False, f"Too short: {sample.num_frames} < {self.config.min_duration_frames}")
        return FilterResult(True)

    def filter_temporal_continuity(self, sample: Sample) -> FilterResult:
        """Discard if gap between adjacent frames exceeds 1.5x target interval."""
        if len(sample.frames) < 2:
            return FilterResult(False, "Less than 2 frames")

        target_interval = 1.0 / self.config.target_fps
        max_gap = target_interval * self.config.max_frame_gap_ratio

        for i in range(1, len(sample.frames)):
            gap = sample.frames[i].timestamp - sample.frames[i - 1].timestamp
            if gap > max_gap:
                return FilterResult(
                    False,
                    f"Frame gap {gap:.4f}s at frame {i} exceeds max {max_gap:.4f}s",
                )
        return FilterResult(True)

    def filter_luminance(self, sample: Sample) -> FilterResult:
        """Discard if >N consecutive frames have extreme luminance."""
        consecutive = 0
        for frame in sample.frames:
            if frame.luma_avg < self.config.luma_low or frame.luma_avg > self.config.luma_high:
                consecutive += 1
                if consecutive >= self.config.luma_consecutive_frames:
                    return FilterResult(
                        False,
                        f"{consecutive} consecutive extreme-luma frames (luma={frame.luma_avg:.1f})",
                    )
            else:
                consecutive = 0
        return FilterResult(True)

    def filter_camera_occlusion(self, sample: Sample) -> FilterResult:
        """Discard if camera is too close to character for sustained period."""
        consecutive = 0
        for frame in sample.frames:
            if frame.camera.distance_to_character < self.config.camera_distance_threshold:
                consecutive += 1
                if consecutive >= self.config.camera_occlusion_frames:
                    return FilterResult(
                        False,
                        f"Camera occlusion: {consecutive} frames with distance < {self.config.camera_distance_threshold}",
                    )
            else:
                consecutive = 0
        return FilterResult(True)

    def filter_character_occlusion(self, sample: Sample) -> FilterResult:
        """Discard if character skeletons overlap > threshold in the first frame."""
        if not sample.frames:
            return FilterResult(False, "No frames")

        first = sample.frames[0]
        p_kps = first.player_skeleton.keypoints_2d
        m_kps = first.monster_skeleton.keypoints_2d

        if not p_kps or not m_kps:
            return FilterResult(True)  # No keypoints to check

        # Compute bounding boxes from 2D keypoints
        p_bbox = self._bbox_from_keypoints(p_kps)
        m_bbox = self._bbox_from_keypoints(m_kps)

        if p_bbox is None or m_bbox is None:
            return FilterResult(True)

        overlap = self._compute_overlap_ratio(p_bbox, m_bbox)
        if overlap > self.config.skeleton_overlap_threshold:
            return FilterResult(
                False,
                f"Character overlap {overlap:.2f} > {self.config.skeleton_overlap_threshold}",
            )
        return FilterResult(True)

    def filter_all(self, sample: Sample) -> FilterResult:
        """Apply all filters in order. Returns first failure or pass."""
        for filter_fn in [
            self.filter_duration,
            self.filter_temporal_continuity,
            self.filter_luminance,
            self.filter_camera_occlusion,
            self.filter_character_occlusion,
        ]:
            result = filter_fn(sample)
            if not result.passed:
                return result
        return FilterResult(True)

    def filter_batch(self, samples: list[Sample]) -> tuple[list[Sample], dict]:
        """Filter a batch of samples. Returns (passed, stats)."""
        passed = []
        stats = {"total": len(samples), "passed": 0, "filtered": {}}
        for sample in samples:
            result = self.filter_all(sample)
            if result.passed:
                passed.append(sample)
                stats["passed"] += 1
            else:
                reason = result.reason.split(":")[0] if ":" in result.reason else result.reason
                stats["filtered"][reason] = stats["filtered"].get(reason, 0) + 1
        return passed, stats

    @staticmethod
    def _bbox_from_keypoints(
        keypoints: list[tuple[float, float]],
    ) -> tuple[float, float, float, float] | None:
        if not keypoints:
            return None
        xs = [k[0] for k in keypoints]
        ys = [k[1] for k in keypoints]
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _compute_overlap_ratio(
        bbox_a: tuple[float, float, float, float],
        bbox_b: tuple[float, float, float, float],
    ) -> float:
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        min_area = min(area_a, area_b)
        if min_area <= 0:
            return 0.0
        return intersection / min_area
