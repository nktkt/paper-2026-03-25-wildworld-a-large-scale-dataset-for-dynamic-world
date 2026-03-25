"""State Alignment metric from WildBench (Section 4.1).

Uses skeletal keypoints as proxy for state.
Computes coordinate accuracy between predicted and ground-truth
2D keypoint trajectories at thresholds {4, 8, 16, 32} pixels.

For each keypoint, coordinate accuracy = average fraction of frames
whose predicted locations fall within the threshold of ground truth.
Final score = mean over all keypoints and all thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StateAlignmentResult:
    """Result of State Alignment evaluation."""

    mean_accuracy: float = 0.0
    per_threshold: dict[int, float] = field(default_factory=dict)
    num_keypoints: int = 0
    num_frames: int = 0

    def summary(self) -> dict:
        result = {"state_alignment_score": self.mean_accuracy}
        for thresh, acc in self.per_threshold.items():
            result[f"sa@{thresh}px"] = acc
        return result


class StateAlignmentScorer:
    """Compute State Alignment from keypoint trajectories.

    The metric measures how well the generated video preserves the
    ground-truth state evolution using skeletal keypoints.
    """

    def __init__(self, thresholds: list[int] | None = None):
        self.thresholds = thresholds or [4, 8, 16, 32]

    def compute(
        self,
        gt_keypoints: np.ndarray,
        pred_keypoints: np.ndarray,
    ) -> StateAlignmentResult:
        """Compute state alignment score.

        Args:
            gt_keypoints: (num_frames, num_keypoints, 2) ground truth 2D coordinates.
            pred_keypoints: (num_frames, num_keypoints, 2) predicted 2D coordinates.

        Returns:
            StateAlignmentResult.
        """
        assert gt_keypoints.shape == pred_keypoints.shape, (
            f"Shape mismatch: gt={gt_keypoints.shape}, pred={pred_keypoints.shape}"
        )
        num_frames, num_keypoints, _ = gt_keypoints.shape

        # Compute per-frame per-keypoint distances
        distances = np.sqrt(np.sum((gt_keypoints - pred_keypoints) ** 2, axis=-1))
        # distances shape: (num_frames, num_keypoints)

        result = StateAlignmentResult(num_keypoints=num_keypoints, num_frames=num_frames)

        # Compute accuracy at each threshold
        all_accuracies = []
        for thresh in self.thresholds:
            within = (distances < thresh).astype(np.float32)
            # Average over frames and keypoints
            accuracy = float(within.mean())
            result.per_threshold[thresh] = accuracy
            all_accuracies.append(accuracy)

        result.mean_accuracy = float(np.mean(all_accuracies))
        return result

    def compute_from_lists(
        self,
        gt_trajectories: list[list[tuple[float, float]]],
        pred_trajectories: list[list[tuple[float, float]]],
        num_keypoints: int,
    ) -> StateAlignmentResult:
        """Compute from list-of-lists format.

        Args:
            gt_trajectories: List of frames, each frame is list of (x,y) keypoints.
            pred_trajectories: Same format, predicted.
            num_keypoints: Expected number of keypoints per frame.

        Returns:
            StateAlignmentResult.
        """
        num_frames = min(len(gt_trajectories), len(pred_trajectories))
        gt_arr = np.zeros((num_frames, num_keypoints, 2))
        pred_arr = np.zeros((num_frames, num_keypoints, 2))

        for i in range(num_frames):
            for j in range(min(num_keypoints, len(gt_trajectories[i]))):
                gt_arr[i, j] = gt_trajectories[i][j]
            for j in range(min(num_keypoints, len(pred_trajectories[i]))):
                pred_arr[i, j] = pred_trajectories[i][j]

        return self.compute(gt_arr, pred_arr)

    def compute_batch(
        self,
        gt_batch: list[np.ndarray],
        pred_batch: list[np.ndarray],
    ) -> StateAlignmentResult:
        """Average state alignment over a batch of samples."""
        all_accuracies = {t: [] for t in self.thresholds}
        total_kps = 0
        total_frames = 0

        for gt, pred in zip(gt_batch, pred_batch):
            result = self.compute(gt, pred)
            for t in self.thresholds:
                all_accuracies[t].append(result.per_threshold[t])
            total_kps += result.num_keypoints
            total_frames += result.num_frames

        batch_result = StateAlignmentResult(
            num_keypoints=total_kps,
            num_frames=total_frames,
        )
        for t in self.thresholds:
            batch_result.per_threshold[t] = float(np.mean(all_accuracies[t]))
        batch_result.mean_accuracy = float(np.mean(
            [batch_result.per_threshold[t] for t in self.thresholds]
        ))
        return batch_result
