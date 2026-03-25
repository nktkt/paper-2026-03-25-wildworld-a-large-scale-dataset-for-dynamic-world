"""PyTorch Dataset and DataLoader for WildWorld training.

Supports loading samples from disk, converting to tensors, and batching
for StateCtrl / CamCtrl / SkelCtrl training.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from wildworld.data.schema import Sample, FrameAnnotation

logger = logging.getLogger(__name__)


class WildWorldDataset(Dataset):
    """PyTorch Dataset for WildWorld samples.

    Loads samples from a directory of JSON files and converts them to
    tensors suitable for training StateCtrl, CamCtrl, or SkelCtrl.

    Each item returns a dict with:
        - entity_discrete: list of dicts per entity
        - entity_continuous: list of tensors per entity (num_frames, cont_dim)
        - global_discrete: dict of tensors
        - global_continuous: (num_frames, 2) tensor
        - camera_poses: (num_frames, 9) tensor
        - player_skeleton_2d: (num_frames, num_kp, 2) tensor
        - monster_skeleton_2d: (num_frames, num_kp, 2) tensor
        - action_ids: (num_frames, 3) tensor (weapon_type, bank_id, motion_id)
        - sample_id: str
    """

    def __init__(
        self,
        data_dir: str | Path,
        num_frames: int = 81,
        fps: int = 16,
        player_keypoints: int = 17,
        monster_keypoints: int = 15,
        continuous_dim: int = 18,
    ):
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.fps = fps
        self.player_keypoints = player_keypoints
        self.monster_keypoints = monster_keypoints
        self.continuous_dim = continuous_dim
        self.sample_paths = sorted(self.data_dir.glob("*.json"))
        if not self.sample_paths:
            logger.warning("No JSON files found in %s", data_dir)

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, idx: int) -> dict:
        sample = Sample.load(self.sample_paths[idx])
        return self._sample_to_tensors(sample)

    def _sample_to_tensors(self, sample: Sample) -> dict:
        """Convert a Sample to a dict of tensors."""
        frames = sample.frames[: self.num_frames]
        n = len(frames)

        # Pad if needed
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else FrameAnnotation())
        n_actual = n

        # Player continuous states: (num_frames, continuous_dim)
        player_cont = []
        monster_cont = []
        action_ids = []
        camera_poses = []
        player_skel = []
        monster_skel = []
        global_cont = []

        # Per-frame discrete states (use first frame for now, same per sample)
        player_discrete = {
            "entity_type": torch.tensor(0),
            "species_id": torch.tensor(0),
        }
        monster_discrete = {
            "entity_type": torch.tensor(1),
            "species_id": torch.tensor(frames[0].monster_state.species_id),
        }
        global_discrete = {
            "stage": torch.tensor(frames[0].global_state.stage),
            "weather": torch.tensor(frames[0].global_state.weather),
            "time_of_day": torch.tensor(frames[0].global_state.time_of_day),
        }

        for frame in frames:
            # Continuous states
            pc = frame.player_state.to_continuous_vector()
            mc = frame.monster_state.to_continuous_vector()
            player_cont.append(pc[: self.continuous_dim])
            monster_cont.append(mc[: self.continuous_dim])

            # Pad/truncate to continuous_dim
            while len(player_cont[-1]) < self.continuous_dim:
                player_cont[-1].append(0.0)
            while len(monster_cont[-1]) < self.continuous_dim:
                monster_cont[-1].append(0.0)

            # Actions
            action_ids.append([
                frame.player_action.weapon_type,
                frame.player_action.bank_id,
                frame.player_action.motion_id,
            ])

            # Camera
            camera_poses.append(frame.camera.to_vector())

            # Skeletons (3D keypoints flattened)
            p_kps = frame.player_skeleton.keypoints_3d
            m_kps = frame.monster_skeleton.keypoints_3d

            # Pad to expected number of keypoints
            p_arr = [[0.0, 0.0, 0.0]] * self.player_keypoints
            for j, kp in enumerate(p_kps[: self.player_keypoints]):
                p_arr[j] = list(kp)
            player_skel.append(p_arr)

            m_arr = [[0.0, 0.0, 0.0]] * self.monster_keypoints
            for j, kp in enumerate(m_kps[: self.monster_keypoints]):
                m_arr[j] = list(kp)
            monster_skel.append(m_arr)

            # Global continuous
            global_cont.append([frame.global_state.timestamp, frame.global_state.recording_time])

        return {
            "entity_discrete": [player_discrete, monster_discrete],
            "entity_continuous": [
                torch.tensor(player_cont, dtype=torch.float32),
                torch.tensor(monster_cont, dtype=torch.float32),
            ],
            "global_discrete": global_discrete,
            "global_continuous": torch.tensor(global_cont, dtype=torch.float32),
            "camera_poses": torch.tensor(camera_poses, dtype=torch.float32),
            "player_skeleton_3d": torch.tensor(player_skel, dtype=torch.float32),
            "monster_skeleton_3d": torch.tensor(monster_skel, dtype=torch.float32),
            "action_ids": torch.tensor(action_ids, dtype=torch.long),
            "num_actual_frames": n_actual,
            "sample_id": sample.sample_id,
        }


def create_dataloader(
    data_dir: str | Path,
    batch_size: int = 8,
    num_frames: int = 81,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for WildWorld training."""
    dataset = WildWorldDataset(data_dir, num_frames=num_frames)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=wildworld_collate_fn,
    )


def wildworld_collate_fn(batch: list[dict]) -> dict:
    """Custom collate function for WildWorld batches.

    Handles nested dicts and variable-length entity lists.
    """
    if not batch:
        return {}

    result = {}
    # Stack simple tensors
    for key in ["global_continuous", "camera_poses", "player_skeleton_3d",
                "monster_skeleton_3d", "action_ids"]:
        result[key] = torch.stack([item[key] for item in batch])

    result["num_actual_frames"] = [item["num_actual_frames"] for item in batch]
    result["sample_id"] = [item["sample_id"] for item in batch]

    # Entity continuous: list of stacked tensors
    num_entities = len(batch[0]["entity_continuous"])
    result["entity_continuous"] = [
        torch.stack([item["entity_continuous"][e] for item in batch])
        for e in range(num_entities)
    ]

    # Entity discrete: list of stacked dicts
    result["entity_discrete"] = []
    for e in range(num_entities):
        d = {}
        for key in batch[0]["entity_discrete"][e]:
            d[key] = torch.stack([item["entity_discrete"][e][key] for item in batch])
        result["entity_discrete"].append(d)

    # Global discrete: stacked dict
    result["global_discrete"] = {}
    for key in batch[0]["global_discrete"]:
        result["global_discrete"][key] = torch.stack(
            [item["global_discrete"][key] for item in batch]
        )

    return result
