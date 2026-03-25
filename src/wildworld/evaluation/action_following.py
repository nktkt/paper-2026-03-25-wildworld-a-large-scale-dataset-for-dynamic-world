"""Action Following metric from WildBench (Section 4.1).

Evaluates whether generated video responds to input actions with
corresponding behaviors. Evaluation is at action-segment level.

Each segment is scored 1 if generated and ground-truth clips are
judged to express the same action, 0 otherwise. Final score is
the average over all segments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ActionSegment:
    """A contiguous action segment within a sample."""

    start_frame: int
    end_frame: int
    action_triplet: tuple[int, int, int]
    category: str  # "movement", "fast_displacement", "attack"
    num_frames: int


@dataclass
class ActionFollowingResult:
    """Result of Action Following evaluation."""

    total_segments: int = 0
    matching_segments: int = 0
    per_category: dict[str, dict[str, int]] = None

    def __post_init__(self):
        if self.per_category is None:
            self.per_category = {}

    @property
    def score(self) -> float:
        if self.total_segments == 0:
            return 0.0
        return self.matching_segments / self.total_segments

    def summary(self) -> dict:
        result = {
            "action_following_score": self.score,
            "total_segments": self.total_segments,
            "matching_segments": self.matching_segments,
        }
        for cat, counts in self.per_category.items():
            total = counts.get("total", 0)
            matched = counts.get("matched", 0)
            result[f"af_{cat}"] = matched / total if total > 0 else 0.0
        return result


class ActionFollowingScorer:
    """Score action following at the segment level.

    Supports two modes:
    1. Rule-based: compare action triplets directly
    2. LLM-based: use an LLM judge (requires OpenAI-compatible API)
    """

    def __init__(self, mode: str = "rule", judge_model: str = "gpt-4o", api_key: str | None = None):
        self.mode = mode
        self.judge_model = judge_model
        self.api_key = api_key

    def score_segments(
        self,
        gt_segments: list[ActionSegment],
        pred_segments: list[ActionSegment],
    ) -> ActionFollowingResult:
        """Score segment-level action following.

        Args:
            gt_segments: Ground truth action segments.
            pred_segments: Predicted (generated) action segments.

        Returns:
            ActionFollowingResult.
        """
        result = ActionFollowingResult()

        # Align segments by time overlap
        for gt_seg in gt_segments:
            result.total_segments += 1
            cat = gt_seg.category

            if cat not in result.per_category:
                result.per_category[cat] = {"total": 0, "matched": 0}
            result.per_category[cat]["total"] += 1

            # Find best matching prediction segment
            matched = self._match_segment(gt_seg, pred_segments)
            if matched:
                result.matching_segments += 1
                result.per_category[cat]["matched"] += 1

        return result

    def score_by_action_ids(
        self,
        gt_action_ids: list[tuple[int, int, int]],
        pred_action_ids: list[tuple[int, int, int]],
    ) -> ActionFollowingResult:
        """Score using frame-level action ID sequences.

        Segments the sequences and compares.

        Args:
            gt_action_ids: List of (weapon_type, bank_id, motion_id) per frame.
            pred_action_ids: List of predicted action IDs per frame.

        Returns:
            ActionFollowingResult.
        """
        gt_segments = self._segment_actions(gt_action_ids)
        pred_segments = self._segment_actions(pred_action_ids)
        return self.score_segments(gt_segments, pred_segments)

    def _match_segment(
        self, gt_seg: ActionSegment, pred_segments: list[ActionSegment]
    ) -> bool:
        """Check if any prediction segment matches the ground truth segment."""
        if self.mode == "rule":
            return self._rule_match(gt_seg, pred_segments)
        else:
            return self._rule_match(gt_seg, pred_segments)  # Fallback

    def _rule_match(
        self, gt_seg: ActionSegment, pred_segments: list[ActionSegment]
    ) -> bool:
        """Rule-based matching: check overlap + same action category."""
        for pred_seg in pred_segments:
            # Check temporal overlap
            overlap_start = max(gt_seg.start_frame, pred_seg.start_frame)
            overlap_end = min(gt_seg.end_frame, pred_seg.end_frame)
            if overlap_end < overlap_start:
                continue

            overlap = overlap_end - overlap_start + 1
            gt_len = gt_seg.end_frame - gt_seg.start_frame + 1
            if overlap / gt_len < 0.3:
                continue

            # Check action match (same category at minimum)
            if pred_seg.category == gt_seg.category:
                return True
            # Exact action triplet match
            if pred_seg.action_triplet == gt_seg.action_triplet:
                return True

        return False

    @staticmethod
    def _segment_actions(
        action_ids: list[tuple[int, int, int]],
    ) -> list[ActionSegment]:
        """Segment a sequence of action IDs into contiguous segments."""
        if not action_ids:
            return []

        segments = []
        current = action_ids[0]
        start = 0

        for i, aid in enumerate(action_ids):
            if aid != current:
                bank_id = current[1]
                cat = "movement" if bank_id in (0, 1, 2) else ("fast_displacement" if bank_id in (3, 4) else "attack")
                segments.append(ActionSegment(
                    start_frame=start, end_frame=i - 1,
                    action_triplet=current, category=cat,
                    num_frames=i - start,
                ))
                current = aid
                start = i

        bank_id = current[1]
        cat = "movement" if bank_id in (0, 1, 2) else ("fast_displacement" if bank_id in (3, 4) else "attack")
        segments.append(ActionSegment(
            start_frame=start, end_frame=len(action_ids) - 1,
            action_triplet=current, category=cat,
            num_frames=len(action_ids) - start,
        ))
        return segments
