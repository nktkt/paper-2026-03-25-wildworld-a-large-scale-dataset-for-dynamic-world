"""Synthetic data generator for testing and demonstration."""

from __future__ import annotations

import math
import random
from wildworld.data.schema import (
    Action, CameraPose, EntityState, FrameAnnotation,
    GlobalState, Sample, SkeletonKeypoints,
)


class SyntheticDataGenerator:
    """Generate realistic synthetic WildWorld samples for testing."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def generate_sample(
        self,
        num_frames: int = 200,
        fps: int = 30,
        num_action_changes: int = 5,
        sample_id: str | None = None,
    ) -> Sample:
        """Generate a single synthetic sample with realistic dynamics."""
        if sample_id is None:
            sample_id = f"syn_{self.rng.randint(0, 99999):05d}"

        # Generate action change points
        change_points = sorted(self.rng.sample(range(1, num_frames), min(num_action_changes, num_frames - 1)))
        change_points = [0] + change_points + [num_frames]

        # Assign actions to segments
        actions = []
        for i in range(len(change_points) - 1):
            action = Action(
                weapon_type=self.rng.randint(0, 3),
                bank_id=self.rng.randint(0, 23),
                motion_id=self.rng.randint(0, 454),
            )
            for _ in range(change_points[i], change_points[i + 1]):
                actions.append(action)

        # Generate frames
        frames = []
        px, py, pz = 0.0, 0.0, 0.0
        mx, my, mz = 10.0, 0.0, 5.0
        player_health = 100.0
        monster_health = 5000.0

        for i in range(num_frames):
            t = i / fps

            # Player movement
            px += self.rng.gauss(0, 0.05)
            pz += self.rng.gauss(0, 0.05)

            # Monster movement
            mx += self.rng.gauss(0, 0.1)
            mz += self.rng.gauss(0, 0.1)

            # Health changes during attack actions
            if actions[i].action_category == "attack":
                monster_health = max(0, monster_health - self.rng.uniform(0, 5))
                if self.rng.random() < 0.1:
                    player_health = max(0, player_health - self.rng.uniform(0, 10))

            # Camera follows player
            cam_dist = 12 + self.rng.gauss(0, 1)

            frame = FrameAnnotation(
                frame_idx=i,
                timestamp=t,
                player_action=actions[i],
                monster_action=Action(weapon_type=0, bank_id=self.rng.randint(0, 12), motion_id=self.rng.randint(0, 526)),
                player_state=EntityState(
                    entity_type="player",
                    position=(px, py, pz),
                    velocity=(self.rng.gauss(0, 0.5), 0, self.rng.gauss(0, 0.5)),
                    health=player_health,
                    stamina=max(0, 100 - i * 0.1),
                    animation_id=actions[i].motion_id,
                    is_alive=player_health > 0,
                ),
                monster_state=EntityState(
                    entity_type="monster",
                    species_id=self.rng.randint(0, 28),
                    position=(mx, my, mz),
                    velocity=(self.rng.gauss(0, 0.3), 0, self.rng.gauss(0, 0.3)),
                    health=monster_health,
                    max_health=5000.0,
                    is_alive=monster_health > 0,
                ),
                global_state=GlobalState(
                    stage=self.rng.randint(0, 4),
                    weather=self.rng.randint(0, 2),
                    time_of_day=0 if (i / fps) % 600 < 300 else 1,
                    timestamp=t,
                ),
                camera=CameraPose(
                    position=(px - cam_dist * 0.7, py + cam_dist * 0.5, pz - cam_dist * 0.7),
                    distance_to_character=cam_dist,
                ),
                player_skeleton=self._generate_skeleton("player", px, py, pz, i, fps),
                monster_skeleton=self._generate_skeleton("monster", mx, my, mz, i, fps),
                luma_avg=128 + self.rng.gauss(0, 20),
            )
            frames.append(frame)

        return Sample(
            sample_id=sample_id,
            frames=frames,
            caption=f"Synthetic combat sample with {num_action_changes} action changes",
        )

    def _generate_skeleton(
        self, entity_type: str, x: float, y: float, z: float, frame: int, fps: int
    ) -> SkeletonKeypoints:
        n = 17 if entity_type == "player" else 15
        t = frame / fps
        keypoints = []
        for j in range(n):
            kx = x + self.rng.gauss(0, 0.3) + 0.1 * math.sin(t * 2 + j)
            ky = y + j * 0.15 + self.rng.gauss(0, 0.05)
            kz = z + self.rng.gauss(0, 0.2) + 0.05 * math.cos(t * 2 + j)
            keypoints.append((kx, ky, kz))
        return SkeletonKeypoints(
            entity_id=entity_type,
            keypoints_3d=keypoints,
            num_keypoints=n,
        )

    def generate_batch(self, n: int = 10, **kwargs) -> list[Sample]:
        return [self.generate_sample(sample_id=f"syn_{i:05d}", **kwargs) for i in range(n)]
