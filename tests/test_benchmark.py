"""Tests for WildBench benchmark runner."""

import numpy as np
import pytest

from wildworld.data.synthetic import SyntheticDataGenerator
from wildworld.evaluation.benchmark import WildBench, WildBenchResult


class TestWildBenchResult:
    def test_summary(self):
        result = WildBenchResult(
            num_samples=10,
            ate=1.5,
            action_following_score=0.85,
            state_alignment_score=0.45,
        )
        summary = result.summary()
        assert summary["num_samples"] == 10
        assert summary["camera_ate"] == 1.5
        assert summary["action_following"] == 0.85

    def test_save(self, tmp_path):
        result = WildBenchResult(num_samples=5, ate=2.0)
        path = tmp_path / "results.json"
        result.save(path)
        assert path.exists()


class TestWildBench:
    def test_evaluate_identical(self):
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_batch(n=3, num_frames=50)
        bench = WildBench()
        result = bench.evaluate(samples, samples)
        assert result.action_following_score == 1.0
        assert result.ate < 0.01

    def test_evaluate_with_keypoints(self):
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_batch(n=3, num_frames=50)
        pred_kps = [np.random.randn(50, 17, 2) * 100 for _ in range(3)]
        bench = WildBench()
        result = bench.evaluate(samples, samples, pred_keypoints=pred_kps)
        assert result.num_samples == 3
        assert result.state_alignment_score >= 0

    def test_evaluate_different(self):
        gen1 = SyntheticDataGenerator(seed=42)
        gen2 = SyntheticDataGenerator(seed=99)
        gt = gen1.generate_batch(n=3, num_frames=50)
        pred = gen2.generate_batch(n=3, num_frames=50)
        bench = WildBench()
        result = bench.evaluate(gt, pred)
        assert result.action_following_score < 1.0  # Should differ
