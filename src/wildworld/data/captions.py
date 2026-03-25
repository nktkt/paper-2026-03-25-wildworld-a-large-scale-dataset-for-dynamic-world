"""Hierarchical caption annotation pipeline (Section 3.3).

Generates two levels of captions:
1. Action-level captions: per action-segment descriptions
2. Sample-level captions: summary of the entire sample

Uses VLM (Qwen3-VL) for action-level and LLM (Gemini) for sample-level.
Falls back to template-based generation when API is unavailable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from wildworld.data.schema import Sample, FrameAnnotation

logger = logging.getLogger(__name__)

# Action category descriptions
ACTION_DESCRIPTIONS = {
    # Movement (bank_id 0-2)
    0: "idle stance",
    1: "walking forward",
    2: "running",
    # Fast displacement (bank_id 3-4)
    3: "dodge roll",
    4: "sprint dash",
    # Attack banks (bank_id 5+)
    5: "light attack combo",
    6: "heavy attack charge",
    7: "aerial attack",
    8: "special move",
    9: "guard / block",
    10: "charged slash",
    11: "counter attack",
    12: "weapon skill",
    13: "item usage",
}

WEAPON_NAMES = {0: "Great Sword", 1: "Long Sword", 2: "Bow", 3: "Dual Blades"}


@dataclass
class ActionCaption:
    """Caption for a single action segment."""

    start_frame: int
    end_frame: int
    action_triplet: tuple[int, int, int]
    caption: str
    category: str


class CaptionGenerator:
    """Generate hierarchical captions for WildWorld samples.

    Supports two modes:
    1. Template-based (default): deterministic captions from action IDs and state
    2. LLM-based: uses OpenAI-compatible API for richer descriptions
    """

    def __init__(
        self,
        mode: str = "template",
        api_key: str | None = None,
        api_base: str | None = None,
        model: str = "gpt-4o",
    ):
        self.mode = mode
        self._client = None
        if mode == "llm" and api_key:
            from openai import OpenAI
            kwargs = {"api_key": api_key}
            if api_base:
                kwargs["base_url"] = api_base
            self._client = OpenAI(**kwargs)
        self.model = model

    def generate_action_captions(self, sample: Sample) -> list[ActionCaption]:
        """Generate per-segment action captions.

        Segments the sample by action ID and produces a caption for each.
        """
        segments = sample.action_segments
        captions = []

        for seg in segments:
            weapon_type, bank_id, motion_id = seg["action"]
            weapon_name = WEAPON_NAMES.get(weapon_type, f"Weapon-{weapon_type}")
            action_desc = ACTION_DESCRIPTIONS.get(bank_id, f"action-{bank_id}")

            # Get state context from segment midpoint
            mid_idx = (seg["start_frame"] + seg["end_frame"]) // 2
            if mid_idx < len(sample.frames):
                frame = sample.frames[mid_idx]
                player_hp = frame.player_state.health_ratio
                monster_hp = frame.monster_state.health_ratio
                state_ctx = (
                    f"Player HP: {player_hp:.0%}, "
                    f"Monster HP: {monster_hp:.0%}"
                )
            else:
                state_ctx = ""

            if self.mode == "llm" and self._client:
                caption = self._llm_action_caption(
                    weapon_name, action_desc, motion_id, state_ctx,
                    seg["num_frames"],
                )
            else:
                caption = self._template_action_caption(
                    weapon_name, action_desc, motion_id, state_ctx,
                    seg["num_frames"], seg["category"],
                )

            captions.append(ActionCaption(
                start_frame=seg["start_frame"],
                end_frame=seg["end_frame"],
                action_triplet=seg["action"],
                caption=caption,
                category=seg["category"],
            ))

        return captions

    def generate_sample_caption(
        self,
        sample: Sample,
        action_captions: list[ActionCaption] | None = None,
    ) -> str:
        """Generate a sample-level summary caption.

        Summarizes all action captions into one coherent description.
        """
        if action_captions is None:
            action_captions = self.generate_action_captions(sample)

        if self.mode == "llm" and self._client:
            return self._llm_sample_caption(sample, action_captions)

        return self._template_sample_caption(sample, action_captions)

    def annotate_sample(self, sample: Sample) -> Sample:
        """Add hierarchical captions to a sample in-place."""
        action_caps = self.generate_action_captions(sample)
        sample.action_captions = [
            {
                "start_frame": c.start_frame,
                "end_frame": c.end_frame,
                "action": list(c.action_triplet),
                "caption": c.caption,
                "category": c.category,
            }
            for c in action_caps
        ]
        sample.caption = self.generate_sample_caption(sample, action_caps)
        return sample

    def _template_action_caption(
        self, weapon: str, action: str, motion_id: int,
        state_ctx: str, num_frames: int, category: str,
    ) -> str:
        duration = num_frames / 30
        parts = [
            f"The player character wielding a {weapon} performs {action}",
            f"(motion {motion_id})",
            f"for {duration:.1f} seconds.",
        ]
        if state_ctx:
            parts.append(state_ctx + ".")
        return " ".join(parts)

    def _template_sample_caption(
        self, sample: Sample, captions: list[ActionCaption],
    ) -> str:
        n_attacks = sum(1 for c in captions if c.category == "attack")
        n_moves = sum(1 for c in captions if c.category == "movement")
        duration = sample.duration_seconds

        first_frame = sample.frames[0] if sample.frames else None
        monster = f"monster (species {first_frame.monster_state.species_id})" if first_frame else "a monster"

        parts = [
            f"A {duration:.0f}-second combat sequence against {monster}.",
            f"The player performs {len(captions)} distinct actions",
            f"({n_attacks} attacks, {n_moves} movements).",
        ]

        if first_frame:
            weapon = WEAPON_NAMES.get(first_frame.player_action.weapon_type, "unknown weapon")
            parts.append(f"Weapon: {weapon}.")

        return " ".join(parts)

    def _llm_action_caption(
        self, weapon: str, action: str, motion_id: int,
        state_ctx: str, num_frames: int,
    ) -> str:
        """Generate action caption using LLM."""
        prompt = (
            f"Describe this game action in one sentence:\n"
            f"- Weapon: {weapon}\n"
            f"- Action: {action} (motion ID: {motion_id})\n"
            f"- Duration: {num_frames} frames\n"
            f"- State: {state_ctx}\n"
            f"Keep it concise and descriptive."
        )
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100, temperature=0.3,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            logger.warning("LLM caption failed: %s", e)
            return self._template_action_caption(weapon, action, motion_id, state_ctx, num_frames, "")

    def _llm_sample_caption(
        self, sample: Sample, captions: list[ActionCaption],
    ) -> str:
        """Generate sample-level caption using LLM."""
        action_list = "\n".join(f"- {c.caption}" for c in captions[:20])
        prompt = (
            f"Summarize this combat sequence in 2-3 sentences:\n{action_list}\n"
            f"Duration: {sample.duration_seconds:.0f} seconds, "
            f"{len(captions)} actions total."
        )
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0.3,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            logger.warning("LLM sample caption failed: %s", e)
            return self._template_sample_caption(sample, captions)
