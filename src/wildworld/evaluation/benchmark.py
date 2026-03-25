"""WildBench: Complete benchmark runner combining all evaluation metrics.

Evaluates interactive world models from four perspectives:
1. Video Quality (VBench metrics - external)
2. Camera Control (ATE, RPE)
3. Action Following (segment-level consistency)
4. State Alignment (keypoint coordinate accuracy)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wildworld.data.schema import Sample
from wildworld.evaluation.action_following import ActionFollowingScorer
from wildworld.evaluation.camera_metrics import CameraMetrics
from wildworld.evaluation.state_alignment import StateAlignmentScorer

logger = logging.getLogger(__name__)


@dataclass
class WildBenchResult:
    """Complete WildBench evaluation results."""

    # Video Quality (VBench)
    motion_smoothness: float | None = None
    dynamic_degree: float | None = None
    aesthetic_quality: float | None = None
    image_quality: float | None = None

    # Camera Control
    ate: float = 0.0
    rpe_translation: float = 0.0
    rpe_rotation: float = 0.0

    # Action Following
    action_following_score: float = 0.0
    action_following_per_category: dict = field(default_factory=dict)

    # State Alignment
    state_alignment_score: float = 0.0
    state_alignment_per_threshold: dict = field(default_factory=dict)

    # Metadata
    num_samples: int = 0

    def summary(self) -> dict:
        result = {
            "num_samples": self.num_samples,
            "camera_ate": self.ate,
            "camera_rpe_t": self.rpe_translation,
            "camera_rpe_r": self.rpe_rotation,
            "action_following": self.action_following_score,
            "state_alignment": self.state_alignment_score,
        }
        if self.motion_smoothness is not None:
            result["video_quality_ms"] = self.motion_smoothness
            result["video_quality_dd"] = self.dynamic_degree
            result["video_quality_aq"] = self.aesthetic_quality
            result["video_quality_iq"] = self.image_quality
        for thresh, val in self.state_alignment_per_threshold.items():
            result[f"sa@{thresh}px"] = val
        for cat, info in self.action_following_per_category.items():
            total = info.get("total", 0)
            matched = info.get("matched", 0)
            result[f"af_{cat}"] = matched / total if total > 0 else 0.0
        return result

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.summary(), f, indent=2)


class WildBench:
    """Complete WildBench benchmark runner.

    Evaluates a set of generated samples against ground truth using
    all WildBench metrics.
    """

    def __init__(
        self,
        alignment_thresholds: list[int] | None = None,
        action_following_mode: str = "rule",
        judge_model: str = "gpt-4o",
        judge_api_key: str | None = None,
    ):
        self.sa_scorer = StateAlignmentScorer(
            thresholds=alignment_thresholds or [4, 8, 16, 32]
        )
        self.af_scorer = ActionFollowingScorer(
            mode=action_following_mode,
            judge_model=judge_model,
            api_key=judge_api_key,
        )
        self.cam_metrics = CameraMetrics()

    def evaluate(
        self,
        gt_samples: list[Sample],
        pred_samples: list[Sample],
        pred_keypoints: list[np.ndarray] | None = None,
    ) -> WildBenchResult:
        """Run full WildBench evaluation.

        Args:
            gt_samples: List of ground truth samples.
            pred_samples: List of generated/predicted samples.
            pred_keypoints: Optional list of tracked keypoints from generated videos.
                           Each entry: (num_frames, num_keypoints, 2).

        Returns:
            Complete WildBenchResult.
        """
        assert len(gt_samples) == len(pred_samples), "Sample count mismatch"
        n = len(gt_samples)

        result = WildBenchResult(num_samples=n)

        # Aggregate metrics
        ate_values = []
        rpe_t_values = []
        rpe_r_values = []
        af_total = 0
        af_matched = 0
        af_per_cat: dict[str, dict[str, int]] = {}
        sa_per_threshold: dict[int, list[float]] = {t: [] for t in self.sa_scorer.thresholds}

        for i in range(n):
            gt = gt_samples[i]
            pred = pred_samples[i]

            # Camera Control
            cam_result = self._eval_camera(gt, pred)
            ate_values.append(cam_result.ate)
            rpe_t_values.append(cam_result.rpe_translation)
            rpe_r_values.append(cam_result.rpe_rotation)

            # Action Following
            gt_actions = [f.player_action.triplet for f in gt.frames]
            pred_actions = [f.player_action.triplet for f in pred.frames]
            min_len = min(len(gt_actions), len(pred_actions))
            af_result = self.af_scorer.score_by_action_ids(
                gt_actions[:min_len], pred_actions[:min_len]
            )
            af_total += af_result.total_segments
            af_matched += af_result.matching_segments
            for cat, counts in af_result.per_category.items():
                if cat not in af_per_cat:
                    af_per_cat[cat] = {"total": 0, "matched": 0}
                af_per_cat[cat]["total"] += counts["total"]
                af_per_cat[cat]["matched"] += counts["matched"]

            # State Alignment (if keypoints provided)
            if pred_keypoints is not None and i < len(pred_keypoints):
                sa_result = self._eval_state_alignment(gt, pred_keypoints[i])
                for t in self.sa_scorer.thresholds:
                    if t in sa_result.per_threshold:
                        sa_per_threshold[t].append(sa_result.per_threshold[t])

        # Aggregate
        result.ate = float(np.mean(ate_values)) if ate_values else 0.0
        result.rpe_translation = float(np.mean(rpe_t_values)) if rpe_t_values else 0.0
        result.rpe_rotation = float(np.mean(rpe_r_values)) if rpe_r_values else 0.0

        result.action_following_score = af_matched / max(1, af_total)
        result.action_following_per_category = af_per_cat

        for t in self.sa_scorer.thresholds:
            if sa_per_threshold[t]:
                result.state_alignment_per_threshold[t] = float(np.mean(sa_per_threshold[t]))
        if result.state_alignment_per_threshold:
            result.state_alignment_score = float(
                np.mean(list(result.state_alignment_per_threshold.values()))
            )

        return result

    def _eval_camera(self, gt: Sample, pred: Sample) -> CameraMetrics:
        """Evaluate camera control for a single sample pair."""
        min_frames = min(len(gt.frames), len(pred.frames))
        if min_frames < 2:
            from wildworld.evaluation.camera_metrics import CameraMetricsResult
            return CameraMetricsResult()

        gt_pos = np.array([f.camera.position for f in gt.frames[:min_frames]])
        pred_pos = np.array([f.camera.position for f in pred.frames[:min_frames]])
        gt_rot = np.array([f.camera.rotation for f in gt.frames[:min_frames]])
        pred_rot = np.array([f.camera.rotation for f in pred.frames[:min_frames]])

        return self.cam_metrics.evaluate(gt_pos, pred_pos, gt_rot, pred_rot)

    def _eval_state_alignment(
        self, gt: Sample, pred_kps: np.ndarray
    ) -> StateAlignmentScorer:
        """Evaluate state alignment for a single sample."""
        # Extract GT 2D keypoints
        gt_kps_list = []
        for frame in gt.frames:
            kps = frame.player_skeleton.keypoints_2d
            if not kps:
                # Project from 3D if 2D not available
                kps_3d = frame.player_skeleton.keypoints_3d
                if kps_3d:
                    kps = frame.player_skeleton.project_to_2d(frame.camera)
                else:
                    kps = [(0, 0)] * frame.player_skeleton.num_keypoints
            gt_kps_list.append(kps)

        num_kps = pred_kps.shape[1] if pred_kps.ndim >= 2 else 17
        min_frames = min(len(gt_kps_list), pred_kps.shape[0])

        gt_arr = np.zeros((min_frames, num_kps, 2))
        for i in range(min_frames):
            for j in range(min(num_kps, len(gt_kps_list[i]))):
                gt_arr[i, j] = gt_kps_list[i][j]

        return self.sa_scorer.compute(gt_arr, pred_kps[:min_frames])
