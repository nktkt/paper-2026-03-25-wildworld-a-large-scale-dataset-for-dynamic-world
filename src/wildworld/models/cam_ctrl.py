"""CamCtrl: Camera-conditioned video generation baseline.

From Section 5.1: Uses per-frame camera poses to compute Plücker
embeddings, which are injected into the video generation model.
Fine-tuned from Wan2.2-Fun-5B-Control-Camera.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class PluckerEmbedding(nn.Module):
    """Compute Plücker ray embeddings from camera poses.

    Plücker coordinates represent a ray as (direction, moment):
        l = (d, m) where m = o × d
    where o is the ray origin and d is the ray direction.

    For each pixel (u, v) the ray direction in camera coordinates is:
        d = K^{-1} [u, v, 1]^T  (normalized)
    and the moment is:
        m = o × d
    """

    def __init__(self, embed_dim: int = 256, image_height: int = 544, image_width: int = 960):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_height = image_height
        self.image_width = image_width
        self.projection = nn.Linear(6, embed_dim)

    def compute_plucker_from_pose(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        fov: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Plücker embedding from camera pose.

        Args:
            position: (batch, 3) camera position.
            rotation: (batch, 4) camera rotation quaternion (x,y,z,w).
            fov: (batch,) field of view in degrees.

        Returns:
            (batch, 6) Plücker coordinates (direction + moment).
        """
        batch_size = position.shape[0]
        device = position.device

        # Forward direction from quaternion (simplified: use (0,0,1) rotated)
        # For simplicity, compute the camera forward vector from quaternion
        qx, qy, qz, qw = rotation[:, 0], rotation[:, 1], rotation[:, 2], rotation[:, 3]

        # Rotation matrix row 2 (forward direction) from quaternion
        forward_x = 2 * (qx * qz + qw * qy)
        forward_y = 2 * (qy * qz - qw * qx)
        forward_z = 1 - 2 * (qx * qx + qy * qy)
        direction = torch.stack([forward_x, forward_y, forward_z], dim=-1)

        # Normalize direction
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)

        # Moment: m = o × d
        moment = torch.cross(position, direction, dim=-1)

        # Plücker coordinates: (d, m)
        plucker = torch.cat([direction, moment], dim=-1)  # (batch, 6)
        return plucker

    def forward(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        fov: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Plücker embedding and project to embed_dim.

        Args:
            position: (batch, 3) or (batch, num_frames, 3).
            rotation: (batch, 4) or (batch, num_frames, 4).
            fov: (batch,) or (batch, num_frames).

        Returns:
            (batch, embed_dim) or (batch, num_frames, embed_dim).
        """
        has_time = position.dim() == 3
        if has_time:
            B, T, _ = position.shape
            pos_flat = position.reshape(B * T, 3)
            rot_flat = rotation.reshape(B * T, 4)
            fov_flat = fov.reshape(B * T)
            plucker = self.compute_plucker_from_pose(pos_flat, rot_flat, fov_flat)
            embedded = self.projection(plucker)
            return embedded.reshape(B, T, self.embed_dim)
        else:
            plucker = self.compute_plucker_from_pose(position, rotation, fov)
            return self.projection(plucker)


class CamCtrl(nn.Module):
    """Camera-conditioned video generation controller.

    Takes per-frame camera trajectories and produces conditioning
    embeddings for injection into a DiT video generation backbone.

    The baseline model converts camera poses to Plücker embeddings
    and injects them as additional conditioning.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        dit_dim: int = 1024,
        num_frames: int = 81,
        image_height: int = 544,
        image_width: int = 960,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frames = num_frames

        self.plucker = PluckerEmbedding(embed_dim, image_height, image_width)

        # Temporal position encoding
        self.temporal_pos = nn.Embedding(num_frames, embed_dim)

        # Temporal transformer for inter-frame camera dynamics
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8,
            dim_feedforward=embed_dim * 4, dropout=0.1,
            batch_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(layer, num_layers=2)

        # Projection to DiT conditioning dimension
        self.to_dit = nn.Linear(embed_dim, dit_dim)

    def forward(
        self,
        camera_positions: torch.Tensor,
        camera_rotations: torch.Tensor,
        camera_fovs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute camera conditioning for all frames.

        Args:
            camera_positions: (batch, num_frames, 3).
            camera_rotations: (batch, num_frames, 4) quaternions.
            camera_fovs: (batch, num_frames).

        Returns:
            (batch, num_frames, dit_dim) conditioning embeddings.
        """
        B, T = camera_positions.shape[:2]
        device = camera_positions.device

        # Plücker embeddings
        cam_emb = self.plucker(camera_positions, camera_rotations, camera_fovs)

        # Add temporal position encoding
        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        cam_emb = cam_emb + self.temporal_pos(pos_ids)

        # Temporal transformer
        cam_emb = self.temporal_transformer(cam_emb)

        # Project to DiT dimension
        return self.to_dit(cam_emb)
