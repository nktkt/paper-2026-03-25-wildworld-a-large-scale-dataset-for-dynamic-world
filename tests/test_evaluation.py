"""Tests for evaluation metrics."""

import numpy as np
import pytest

from wildworld.evaluation.action_following import ActionFollowingScorer, ActionSegment
from wildworld.evaluation.state_alignment import StateAlignmentScorer
from wildworld.evaluation.camera_metrics import CameraMetrics


class TestStateAlignmentScorer:
    def test_perfect_alignment(self):
        scorer = StateAlignmentScorer(thresholds=[4, 8, 16, 32])
        gt = np.random.randn(50, 10, 2) * 100
        result = scorer.compute(gt, gt.copy())
        assert result.mean_accuracy == 1.0

    def test_no_alignment(self):
        scorer = StateAlignmentScorer(thresholds=[4])
        gt = np.zeros((50, 10, 2))
        pred = np.ones((50, 10, 2)) * 1000  # Far away
        result = scorer.compute(gt, pred)
        assert result.mean_accuracy == 0.0

    def test_partial_alignment(self):
        scorer = StateAlignmentScorer(thresholds=[16])
        gt = np.zeros((50, 10, 2))
        pred = gt + np.random.randn(50, 10, 2) * 5  # ~5px noise
        result = scorer.compute(gt, pred)
        assert 0 < result.mean_accuracy < 1

    def test_thresholds(self):
        scorer = StateAlignmentScorer(thresholds=[4, 8, 16, 32])
        gt = np.zeros((100, 5, 2))
        pred = gt + 6  # 6px offset
        result = scorer.compute(gt, pred)
        assert result.per_threshold[4] == 0.0  # > 4px
        assert result.per_threshold[8] < 1.0   # ~8.5px euclidean > 8
        assert result.per_threshold[32] == 1.0  # < 32px

    def test_batch(self):
        scorer = StateAlignmentScorer()
        batch_gt = [np.random.randn(30, 5, 2) for _ in range(5)]
        batch_pred = [gt + np.random.randn(*gt.shape) * 3 for gt in batch_gt]
        result = scorer.compute_batch(batch_gt, batch_pred)
        assert 0 <= result.mean_accuracy <= 1


class TestActionFollowingScorer:
    def test_perfect_match(self):
        scorer = ActionFollowingScorer(mode="rule")
        actions = [(0, 5, 10)] * 50 + [(0, 10, 20)] * 50
        result = scorer.score_by_action_ids(actions, actions)
        assert result.score == 1.0

    def test_complete_mismatch(self):
        scorer = ActionFollowingScorer(mode="rule")
        gt = [(0, 0, 10)] * 100   # bank_id=0 → movement
        pred = [(0, 10, 20)] * 100  # bank_id=10 → attack (different category)
        result = scorer.score_by_action_ids(gt, pred)
        assert result.score < 1.0

    def test_segment_count(self):
        scorer = ActionFollowingScorer()
        actions = [(0, 0, 1)] * 30 + [(0, 5, 2)] * 30 + [(0, 10, 3)] * 40
        segments = scorer._segment_actions(actions)
        assert len(segments) == 3

    def test_empty(self):
        scorer = ActionFollowingScorer()
        result = scorer.score_by_action_ids([], [])
        assert result.score == 0.0

    def test_per_category(self):
        scorer = ActionFollowingScorer(mode="rule")
        gt = [(0, 0, 1)] * 50 + [(0, 10, 2)] * 50  # movement + attack
        result = scorer.score_by_action_ids(gt, gt)
        assert "movement" in result.per_category or "attack" in result.per_category


class TestCameraMetrics:
    def test_perfect_trajectory(self):
        metrics = CameraMetrics()
        gt = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        result = metrics.evaluate(gt, gt.copy())
        assert result.ate < 1e-6
        assert result.rpe_translation < 1e-6

    def test_ate_with_offset(self):
        gt = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        pred = gt + 5.0
        ate = CameraMetrics.compute_ate(gt, pred)
        assert ate < 1e-6  # Scalar alignment should compensate

    def test_rpe(self):
        gt = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        pred = np.array([[0, 0, 0], [1.5, 0, 0], [3, 0, 0]], dtype=np.float64)
        rpe_t, rpe_r = CameraMetrics.compute_rpe(gt, pred)
        assert rpe_t > 0
