"""Configuration for WildWorld pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FilterConfig(BaseModel):
    """Data filtering thresholds."""

    min_duration_frames: int = Field(default=81, ge=1)
    max_frame_gap_ratio: float = Field(default=1.5, gt=1.0)
    target_fps: int = Field(default=30, ge=1)
    luma_low: int = Field(default=16, ge=0, le=255)
    luma_high: int = Field(default=240, ge=0, le=255)
    luma_consecutive_frames: int = Field(default=15, ge=1)
    camera_distance_threshold: float = Field(default=3.0, gt=0)
    camera_occlusion_frames: int = Field(default=10, ge=1)
    skeleton_overlap_threshold: float = Field(default=0.3, ge=0, le=1)


class StateEncoderConfig(BaseModel):
    """StateCtrl encoder configuration."""

    embed_dim: int = Field(default=256, ge=32)
    num_discrete_categories: dict[str, int] = Field(
        default_factory=lambda: {
            "weapon_type": 4,
            "monster_species": 30,
            "stage": 5,
            "weather": 3,
            "time_of_day": 2,
        }
    )
    continuous_state_dim: int = Field(default=18)
    num_entity_transformer_layers: int = Field(default=2, ge=1)
    num_global_transformer_layers: int = Field(default=2, ge=1)
    num_heads: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.1, ge=0, le=1)
    max_entities: int = Field(default=6)


class EvalConfig(BaseModel):
    """Evaluation configuration."""

    alignment_thresholds: list[int] = Field(default_factory=lambda: [4, 8, 16, 32])
    judge_model: str = Field(default="gpt-4o")
    judge_api_key: str | None = Field(default=None, exclude=True)
