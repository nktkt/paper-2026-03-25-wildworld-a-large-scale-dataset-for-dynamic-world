"""Camera control metrics: ATE and RPE (Section 4.1).

ATE (Absolute Trajectory Error): absolute deviation from ground-truth trajectory.
RPE (Relative Pose Error): discrepancy between relative motions (local consistency).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraMetricsResult:
    """Camera evaluation results."""

    ate: float = 0.0  # Absolute Trajectory Error (lower is better)
    rpe_translation: float = 0.0  # RPE translation (lower is better)
    rpe_rotation: float = 0.0  # RPE rotation in degrees (lower is better)

    def summary(self) -> dict:
        return {
            "ate": self.ate,
            "rpe_translation": self.rpe_translation,
            "rpe_rotation": self.rpe_rotation,
        }


class CameraMetrics:
    """Compute ATE and RPE between ground-truth and estimated camera trajectories."""

    @staticmethod
    def compute_ate(
        gt_positions: np.ndarray,
        pred_positions: np.ndarray,
    ) -> float:
        """Compute Absolute Trajectory Error.

        After scalar alignment to handle scale mismatch.

        Args:
            gt_positions: (N, 3) ground truth camera positions.
            pred_positions: (N, 3) predicted camera positions.

        Returns:
            ATE (mean L2 distance after alignment).
        """
        assert gt_positions.shape == pred_positions.shape

        # Scalar alignment: find optimal scale factor
        gt_centered = gt_positions - gt_positions.mean(axis=0)
        pred_centered = pred_positions - pred_positions.mean(axis=0)

        gt_norm = np.sqrt(np.sum(gt_centered ** 2))
        pred_norm = np.sqrt(np.sum(pred_centered ** 2))

        if pred_norm < 1e-10:
            scale = 1.0
        else:
            scale = gt_norm / pred_norm

        aligned = pred_centered * scale + gt_positions.mean(axis=0)

        errors = np.sqrt(np.sum((gt_positions - aligned) ** 2, axis=1))
        return float(errors.mean())

    @staticmethod
    def compute_rpe(
        gt_positions: np.ndarray,
        pred_positions: np.ndarray,
        gt_rotations: np.ndarray | None = None,
        pred_rotations: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Compute Relative Pose Error.

        Measures discrepancy between consecutive relative motions.

        Args:
            gt_positions: (N, 3) ground truth positions.
            pred_positions: (N, 3) predicted positions.
            gt_rotations: (N, 4) ground truth quaternions (optional).
            pred_rotations: (N, 4) predicted quaternions (optional).

        Returns:
            (rpe_translation, rpe_rotation_degrees).
        """
        n = gt_positions.shape[0]
        if n < 2:
            return 0.0, 0.0

        # Translation RPE
        gt_deltas = np.diff(gt_positions, axis=0)
        pred_deltas = np.diff(pred_positions, axis=0)
        trans_errors = np.sqrt(np.sum((gt_deltas - pred_deltas) ** 2, axis=1))
        rpe_trans = float(trans_errors.mean())

        # Rotation RPE (if provided)
        rpe_rot = 0.0
        if gt_rotations is not None and pred_rotations is not None:
            rot_errors = []
            for i in range(n - 1):
                gt_rel = _quat_multiply(_quat_inverse(gt_rotations[i]), gt_rotations[i + 1])
                pred_rel = _quat_multiply(_quat_inverse(pred_rotations[i]), pred_rotations[i + 1])
                diff = _quat_multiply(_quat_inverse(gt_rel), pred_rel)
                angle = 2.0 * math.acos(min(1.0, abs(float(diff[3]))))
                rot_errors.append(math.degrees(angle))
            rpe_rot = float(np.mean(rot_errors))

        return rpe_trans, rpe_rot

    def evaluate(
        self,
        gt_positions: np.ndarray,
        pred_positions: np.ndarray,
        gt_rotations: np.ndarray | None = None,
        pred_rotations: np.ndarray | None = None,
    ) -> CameraMetricsResult:
        """Full camera metrics evaluation."""
        ate = self.compute_ate(gt_positions, pred_positions)
        rpe_t, rpe_r = self.compute_rpe(gt_positions, pred_positions, gt_rotations, pred_rotations)
        return CameraMetricsResult(ate=ate, rpe_translation=rpe_t, rpe_rotation=rpe_r)


def _quat_inverse(q: np.ndarray) -> np.ndarray:
    """Compute quaternion inverse (conjugate for unit quaternion)."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions (x, y, z, w format)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])
