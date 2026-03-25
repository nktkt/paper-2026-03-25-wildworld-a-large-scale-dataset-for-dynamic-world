"""SkelCtrl: Skeleton-conditioned video generation baseline.

From Section 5.1: Takes the first frame and a skeleton video as inputs.
Per-frame 3D skeleton keypoints are projected to screen coordinates
and rendered as a colored-skeleton video for pose control.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SkeletonRenderer(nn.Module):
    """Render skeleton keypoints into a spatial feature map.

    Projects 3D keypoints to 2D screen space and creates a
    skeleton heatmap or feature representation for conditioning.
    """

    def __init__(
        self,
        num_keypoints: int = 17,
        embed_dim: int = 256,
        heatmap_size: tuple[int, int] = (34, 60),
        sigma: float = 3.0,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.embed_dim = embed_dim
        self.heatmap_h, self.heatmap_w = heatmap_size
        self.sigma = sigma

        # Per-keypoint embedding
        self.keypoint_embed = nn.Embedding(num_keypoints, embed_dim)

        # Heatmap to embedding projection
        self.heatmap_proj = nn.Sequential(
            nn.Conv2d(num_keypoints, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
        )

    def render_heatmaps(
        self,
        keypoints_2d: torch.Tensor,
        image_height: int = 544,
        image_width: int = 960,
    ) -> torch.Tensor:
        """Render Gaussian heatmaps from 2D keypoints.

        Args:
            keypoints_2d: (batch, num_keypoints, 2) in pixel coordinates.
            image_height, image_width: original image dimensions.

        Returns:
            (batch, num_keypoints, heatmap_h, heatmap_w) heatmaps.
        """
        B, K, _ = keypoints_2d.shape
        device = keypoints_2d.device

        # Scale keypoints to heatmap space
        scale_x = self.heatmap_w / image_width
        scale_y = self.heatmap_h / image_height
        kp_scaled = keypoints_2d.clone()
        kp_scaled[..., 0] *= scale_x
        kp_scaled[..., 1] *= scale_y

        # Create coordinate grids
        y_grid = torch.arange(self.heatmap_h, device=device, dtype=torch.float32)
        x_grid = torch.arange(self.heatmap_w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y_grid, x_grid, indexing="ij")

        # Compute Gaussian heatmaps
        kp_x = kp_scaled[..., 0].view(B, K, 1, 1)
        kp_y = kp_scaled[..., 1].view(B, K, 1, 1)
        xx = xx.view(1, 1, self.heatmap_h, self.heatmap_w)
        yy = yy.view(1, 1, self.heatmap_h, self.heatmap_w)

        dist_sq = (xx - kp_x) ** 2 + (yy - kp_y) ** 2
        heatmaps = torch.exp(-dist_sq / (2 * self.sigma ** 2))

        return heatmaps

    def forward(self, keypoints_2d: torch.Tensor) -> torch.Tensor:
        """Encode skeleton keypoints to embedding.

        Args:
            keypoints_2d: (batch, num_keypoints, 2).

        Returns:
            (batch, embed_dim).
        """
        heatmaps = self.render_heatmaps(keypoints_2d)
        return self.heatmap_proj(heatmaps).squeeze(-1).squeeze(-1)


class SkelCtrl(nn.Module):
    """Skeleton-conditioned video generation controller.

    Takes per-frame skeleton keypoints (player + monster) and produces
    conditioning embeddings for a DiT video backbone.

    Architecture:
    1. Render keypoint heatmaps per frame
    2. Encode with CNN + temporal transformer
    3. Project to DiT conditioning space
    """

    def __init__(
        self,
        player_keypoints: int = 17,
        monster_keypoints: int = 15,
        embed_dim: int = 256,
        dit_dim: int = 1024,
        num_frames: int = 81,
    ):
        super().__init__()
        self.num_frames = num_frames

        # Separate renderers for player and monster
        self.player_renderer = SkeletonRenderer(player_keypoints, embed_dim)
        self.monster_renderer = SkeletonRenderer(monster_keypoints, embed_dim)

        # Fusion of player + monster
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

        # Temporal position encoding
        self.temporal_pos = nn.Embedding(num_frames, embed_dim)

        # Temporal transformer
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8,
            dim_feedforward=embed_dim * 4, dropout=0.1,
            batch_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(layer, num_layers=2)

        # Project to DiT
        self.to_dit = nn.Linear(embed_dim, dit_dim)

    def forward(
        self,
        player_keypoints_2d: torch.Tensor,
        monster_keypoints_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Compute skeleton conditioning for all frames.

        Args:
            player_keypoints_2d: (batch, num_frames, player_kp, 2).
            monster_keypoints_2d: (batch, num_frames, monster_kp, 2).

        Returns:
            (batch, num_frames, dit_dim) conditioning embeddings.
        """
        B, T = player_keypoints_2d.shape[:2]
        device = player_keypoints_2d.device

        # Encode each frame
        frame_embs = []
        for t in range(T):
            p_emb = self.player_renderer(player_keypoints_2d[:, t])
            m_emb = self.monster_renderer(monster_keypoints_2d[:, t])
            fused = self.fusion(torch.cat([p_emb, m_emb], dim=-1))
            frame_embs.append(fused)

        # Stack: (batch, num_frames, embed_dim)
        seq = torch.stack(frame_embs, dim=1)

        # Temporal position encoding
        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        seq = seq + self.temporal_pos(pos_ids)

        # Temporal transformer
        seq = self.temporal_transformer(seq)

        return self.to_dit(seq)
