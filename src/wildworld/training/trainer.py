"""Training loop for StateCtrl, CamCtrl, and SkelCtrl.

From Section 5.1:
- Resolution: 544x960, 81 frames, 16 FPS
- Batch size: 8, learning rate: 1e-5
- Optimizer: Adam, 250K iterations
- 50 sampling steps at inference
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training hyperparameters from the paper."""

    model_type: Literal["state_ctrl", "cam_ctrl", "skel_ctrl"] = "state_ctrl"
    resolution: tuple[int, int] = (544, 960)
    num_frames: int = 81
    fps: int = 16
    batch_size: int = 8
    learning_rate: float = 1e-5
    max_iterations: int = 250_000
    num_epochs: int | None = None  # Alternative to max_iterations
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    log_interval: int = 100
    save_interval: int = 5000
    output_dir: Path = Path("checkpoints")
    decoder_loss_weight: float = 1.0
    predictor_loss_weight: float = 1.0
    device: str = "auto"


@dataclass
class TrainingMetrics:
    """Accumulated training metrics."""

    total_loss: float = 0.0
    decoder_loss: float = 0.0
    predictor_loss: float = 0.0
    conditioning_loss: float = 0.0
    num_steps: int = 0
    elapsed_seconds: float = 0.0
    best_loss: float = float("inf")

    @property
    def avg_loss(self) -> float:
        return self.total_loss / max(1, self.num_steps)

    def summary(self) -> dict:
        return {
            "avg_total_loss": self.avg_loss,
            "avg_decoder_loss": self.decoder_loss / max(1, self.num_steps),
            "avg_predictor_loss": self.predictor_loss / max(1, self.num_steps),
            "num_steps": self.num_steps,
            "elapsed_seconds": self.elapsed_seconds,
            "best_loss": self.best_loss,
            "steps_per_second": self.num_steps / max(0.01, self.elapsed_seconds),
        }


class Trainer:
    """Training loop for WildWorld models.

    Supports training StateCtrl, CamCtrl, and SkelCtrl with:
    - Adam optimizer with linear warmup
    - Gradient clipping
    - Periodic checkpointing
    - Loss logging
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

    def train(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
    ) -> TrainingMetrics:
        """Run the training loop.

        Args:
            model: The model to train (StateCtrl, CamCtrl, or SkelCtrl).
            dataloader: Training data loader.
            val_dataloader: Optional validation data loader.

        Returns:
            Final training metrics.
        """
        model = model.to(self.device)
        model.train()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Linear warmup scheduler
        def lr_lambda(step: int) -> float:
            if step < self.config.warmup_steps:
                return step / max(1, self.config.warmup_steps)
            return 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        metrics = TrainingMetrics()
        start_time = time.time()

        max_iters = self.config.max_iterations
        if self.config.num_epochs is not None:
            max_iters = self.config.num_epochs * len(dataloader)

        step = 0
        epoch = 0

        while step < max_iters:
            epoch += 1
            for batch in dataloader:
                if step >= max_iters:
                    break

                loss_dict = self._train_step(model, batch, optimizer, scheduler)

                metrics.num_steps += 1
                step += 1
                metrics.total_loss += loss_dict.get("total", 0)
                metrics.decoder_loss += loss_dict.get("decoder", 0)
                metrics.predictor_loss += loss_dict.get("predictor", 0)

                current_loss = loss_dict.get("total", 0)
                if current_loss < metrics.best_loss:
                    metrics.best_loss = current_loss

                if step % self.config.log_interval == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        "Step %d/%d | Loss: %.4f | LR: %.2e | Time: %.1fs",
                        step, max_iters, current_loss,
                        scheduler.get_last_lr()[0], elapsed,
                    )

                if step % self.config.save_interval == 0:
                    self._save_checkpoint(model, optimizer, step)

        metrics.elapsed_seconds = time.time() - start_time
        self._save_checkpoint(model, optimizer, step, final=True)

        logger.info("Training complete: %s", metrics.summary())
        return metrics

    def _train_step(
        self,
        model: nn.Module,
        batch: dict,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
    ) -> dict[str, float]:
        """Single training step.

        Computes losses depending on model type and backpropagates.
        """
        optimizer.zero_grad()

        loss_dict = self._compute_loss(model, batch)
        total_loss = loss_dict.get("total_tensor", torch.tensor(0.0))

        if total_loss.requires_grad:
            total_loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
            optimizer.step()
            scheduler.step()

        return {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}

    def _compute_loss(self, model: nn.Module, batch: dict) -> dict:
        """Compute loss based on model type."""
        from wildworld.models.state_ctrl import StateCtrl
        from wildworld.models.cam_ctrl import CamCtrl
        from wildworld.models.skel_ctrl import SkelCtrl

        if isinstance(model, StateCtrl):
            return self._compute_state_ctrl_loss(model, batch)
        elif isinstance(model, CamCtrl):
            return self._compute_cam_ctrl_loss(model, batch)
        elif isinstance(model, SkelCtrl):
            return self._compute_skel_ctrl_loss(model, batch)
        else:
            raise ValueError(f"Unknown model type: {type(model)}")

    def _compute_state_ctrl_loss(self, model, batch: dict) -> dict:
        """Compute StateCtrl decoder + predictor losses."""
        # Move batch to device
        entity_discrete = [
            {k: v.to(self.device) for k, v in d.items()}
            for d in batch["entity_discrete"]
        ]
        entity_continuous = [t[:, 0].to(self.device) for t in batch["entity_continuous"]]
        global_discrete = {k: v.to(self.device) for k, v in batch["global_discrete"].items()}
        global_continuous = batch["global_continuous"][:, 0].to(self.device)

        # Encode current frame state
        state_emb = model.encode_state(
            entity_discrete, entity_continuous,
            global_discrete, global_continuous,
        )

        # Target: first entity's continuous states
        target_continuous = entity_continuous[0]

        # Decoder loss
        target_discrete = entity_discrete[0]
        losses = model.compute_training_loss(
            state_emb, target_continuous, target_discrete,
        )

        # Predictor loss (if we have next frame)
        if batch["entity_continuous"][0].shape[1] > 1:
            next_entity_cont = [t[:, 1].to(self.device) for t in batch["entity_continuous"]]
            next_global_cont = batch["global_continuous"][:, 1].to(self.device)
            next_emb = model.encode_state(
                entity_discrete, next_entity_cont,
                global_discrete, next_global_cont,
            )
            pred_loss = model.predictor_loss(state_emb, next_emb)
            losses["predictor"] = pred_loss
            losses["total"] = losses["total"] + self.config.predictor_loss_weight * pred_loss

        losses["total_tensor"] = losses["total"]
        return losses

    def _compute_cam_ctrl_loss(self, model, batch: dict) -> dict:
        """Compute CamCtrl loss (dummy MSE for conditioning)."""
        cam_poses = batch["camera_poses"].to(self.device)
        positions = cam_poses[..., :3]
        rotations = cam_poses[..., 3:7]
        fovs = cam_poses[..., 7]

        output = model(positions, rotations, fovs)
        # Reconstruction target (self-supervised)
        target = torch.zeros_like(output)
        loss = torch.nn.functional.mse_loss(output, target)
        return {"total": loss.item(), "total_tensor": loss, "conditioning": loss.item()}

    def _compute_skel_ctrl_loss(self, model, batch: dict) -> dict:
        """Compute SkelCtrl loss."""
        p_skel = batch["player_skeleton_3d"][..., :2].to(self.device)
        m_skel = batch["monster_skeleton_3d"][..., :2].to(self.device)

        output = model(p_skel, m_skel)
        target = torch.zeros_like(output)
        loss = torch.nn.functional.mse_loss(output, target)
        return {"total": loss.item(), "total_tensor": loss, "conditioning": loss.item()}

    def _save_checkpoint(
        self, model: nn.Module, optimizer: torch.optim.Optimizer,
        step: int, final: bool = False,
    ) -> None:
        """Save model checkpoint."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        tag = "final" if final else f"step_{step}"
        path = self.config.output_dir / f"checkpoint_{tag}.pt"
        torch.save({
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, path)
        logger.info("Saved checkpoint: %s", path)
