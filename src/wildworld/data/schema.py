"""Dataset schema for WildWorld.

Each sample contains per-frame annotations with 119 columns:
- Actions: (weapon_type, bank_id, motion_id) per entity
- States: position, rotation, velocity, health, stamina, animation_id per entity
- Skeleton: 3D keypoints per entity
- Camera: intrinsic/extrinsic parameters, pose
- Depth: depth map reference
- Global: stage, weather, time_of_day, timestamp
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Action:
    """Per-frame action triplet: (weapon_type, bank_id, motion_id)."""

    weapon_type: int = 0
    bank_id: int = 0
    motion_id: int = 0

    @property
    def triplet(self) -> tuple[int, int, int]:
        return (self.weapon_type, self.bank_id, self.motion_id)

    @property
    def action_category(self) -> str:
        """Classify action into movement/fast_displacement/attack based on bank_id."""
        if self.bank_id in (0, 1, 2):
            return "movement"
        elif self.bank_id in (3, 4):
            return "fast_displacement"
        else:
            return "attack"


@dataclass
class EntityState:
    """State of a single entity (player or monster)."""

    entity_type: str = "player"  # "player" or "monster"
    species_id: int = 0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # quaternion
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    health: float = 100.0
    max_health: float = 100.0
    stamina: float = 100.0
    animation_id: int = 0
    is_alive: bool = True

    @property
    def health_ratio(self) -> float:
        if self.max_health <= 0:
            return 0.0
        return self.health / self.max_health

    def to_continuous_vector(self) -> list[float]:
        """Convert continuous states to a flat vector."""
        return [
            *self.position,
            *self.rotation,
            *self.velocity,
            self.health,
            self.max_health,
            self.stamina,
            float(self.animation_id),
            float(self.is_alive),
        ]

    def to_discrete_dict(self) -> dict[str, int]:
        """Extract discrete states."""
        return {
            "entity_type": 0 if self.entity_type == "player" else 1,
            "species_id": self.species_id,
        }


@dataclass
class GlobalState:
    """Global world state for a single frame."""

    stage: int = 0
    weather: int = 0  # 0=sunny, 1=rainy, 2=other
    time_of_day: int = 0  # 0=day, 1=night
    timestamp: float = 0.0
    recording_time: float = 0.0


@dataclass
class CameraPose:
    """Camera extrinsic and intrinsic parameters."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    fov: float = 60.0
    near_clip: float = 0.1
    far_clip: float = 1000.0
    distance_to_character: float = 15.0

    def to_vector(self) -> list[float]:
        return [*self.position, *self.rotation, self.fov, self.distance_to_character]


@dataclass
class SkeletonKeypoints:
    """3D skeleton keypoints for one entity."""

    entity_id: str = ""
    keypoints_3d: list[tuple[float, float, float]] = field(default_factory=list)
    keypoints_2d: list[tuple[float, float]] = field(default_factory=list)
    num_keypoints: int = 17

    def project_to_2d(
        self, camera: CameraPose, image_width: int = 960, image_height: int = 544
    ) -> list[tuple[float, float]]:
        """Simple perspective projection of 3D keypoints to 2D screen coords.

        This is a simplified projection; real implementation would use full
        camera intrinsics/extrinsics.
        """
        import math

        projected = []
        cx, cy, cz = camera.position
        fov_rad = math.radians(camera.fov)
        focal = (image_width / 2) / math.tan(fov_rad / 2)

        for x, y, z in self.keypoints_3d:
            # Translate to camera space (simplified)
            dx, dy, dz = x - cx, y - cy, z - cz
            if dz <= 0:
                dz = 0.01
            px = focal * dx / dz + image_width / 2
            py = focal * dy / dz + image_height / 2
            projected.append((px, py))
        self.keypoints_2d = projected
        return projected


@dataclass
class FrameAnnotation:
    """Complete annotation for a single frame."""

    frame_idx: int = 0
    timestamp: float = 0.0
    player_action: Action = field(default_factory=Action)
    monster_action: Action = field(default_factory=Action)
    player_state: EntityState = field(default_factory=lambda: EntityState(entity_type="player"))
    monster_state: EntityState = field(default_factory=lambda: EntityState(entity_type="monster"))
    global_state: GlobalState = field(default_factory=GlobalState)
    camera: CameraPose = field(default_factory=CameraPose)
    player_skeleton: SkeletonKeypoints = field(default_factory=SkeletonKeypoints)
    monster_skeleton: SkeletonKeypoints = field(default_factory=SkeletonKeypoints)
    luma_avg: float = 128.0
    depth_path: str = ""
    rgb_path: str = ""


@dataclass
class Sample:
    """A complete WildWorld sample (video clip with annotations)."""

    sample_id: str = ""
    frames: list[FrameAnnotation] = field(default_factory=list)
    caption: str = ""
    action_captions: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def duration_seconds(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp

    @property
    def action_segments(self) -> list[dict]:
        """Segment the sample into contiguous action sequences.

        Returns list of dicts with start_frame, end_frame, action.
        """
        if not self.frames:
            return []
        segments = []
        current_action = self.frames[0].player_action.triplet
        start = 0
        for i, frame in enumerate(self.frames):
            if frame.player_action.triplet != current_action:
                segments.append({
                    "start_frame": start,
                    "end_frame": i - 1,
                    "action": current_action,
                    "category": self.frames[start].player_action.action_category,
                    "num_frames": i - start,
                })
                current_action = frame.player_action.triplet
                start = i
        segments.append({
            "start_frame": start,
            "end_frame": len(self.frames) - 1,
            "action": current_action,
            "category": self.frames[start].player_action.action_category,
            "num_frames": len(self.frames) - start,
        })
        return segments

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> Sample:
        with open(path) as f:
            data = json.load(f)
        return cls._from_nested_dict(data)

    @classmethod
    def _from_nested_dict(cls, data: dict) -> Sample:
        frames_data = data.pop("frames", [])
        frames = []
        for fd in frames_data:
            frame = FrameAnnotation(
                frame_idx=fd.get("frame_idx", 0),
                timestamp=fd.get("timestamp", 0),
                player_action=Action(**fd.get("player_action", {})),
                monster_action=Action(**fd.get("monster_action", {})),
                player_state=EntityState(**fd.get("player_state", {})),
                monster_state=EntityState(**fd.get("monster_state", {})),
                global_state=GlobalState(**fd.get("global_state", {})),
                camera=CameraPose(**fd.get("camera", {})),
                player_skeleton=SkeletonKeypoints(**fd.get("player_skeleton", {})),
                monster_skeleton=SkeletonKeypoints(**fd.get("monster_skeleton", {})),
                luma_avg=fd.get("luma_avg", 128),
                depth_path=fd.get("depth_path", ""),
                rgb_path=fd.get("rgb_path", ""),
            )
            frames.append(frame)
        return cls(
            sample_id=data.get("sample_id", ""),
            frames=frames,
            caption=data.get("caption", ""),
            action_captions=data.get("action_captions", []),
            metadata=data.get("metadata", {}),
        )
