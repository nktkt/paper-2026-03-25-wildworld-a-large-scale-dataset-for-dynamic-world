"""Full WildWorld pipeline demo.

Demonstrates:
1. Generate synthetic data
2. Filter samples
3. Generate captions
4. Create PyTorch DataLoader
5. Initialize and run StateCtrl, CamCtrl, SkelCtrl
6. Train for a few steps
7. Run WildBench evaluation
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from wildworld.data import (
    SyntheticDataGenerator, DataFilter, CaptionGenerator,
    WildWorldDataset, create_dataloader,
)
from wildworld.models import StateCtrl, CamCtrl, SkelCtrl
from wildworld.config import StateEncoderConfig
from wildworld.evaluation import WildBench
from wildworld.training import Trainer, TrainingConfig


def main():
    print("=" * 60)
    print("WildWorld Full Pipeline Demo")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "data"
        data_dir.mkdir()

        # Step 1: Generate synthetic data
        print("\n[1/7] Generating synthetic data...")
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_batch(n=10, num_frames=100)
        for s in samples:
            s.save(data_dir / f"{s.sample_id}.json")
        print(f"  Generated {len(samples)} samples")

        # Step 2: Filter
        print("\n[2/7] Filtering samples...")
        filt = DataFilter()
        passed, stats = filt.filter_batch(samples)
        print(f"  Passed: {stats['passed']}/{stats['total']}")

        # Step 3: Generate captions
        print("\n[3/7] Generating captions...")
        cap_gen = CaptionGenerator(mode="template")
        for s in passed[:3]:
            cap_gen.annotate_sample(s)
            print(f"  {s.sample_id}: {s.caption[:80]}...")

        # Step 4: Create DataLoader
        print("\n[4/7] Creating DataLoader...")
        dataset = WildWorldDataset(data_dir, num_frames=81)
        print(f"  Dataset size: {len(dataset)}")
        item = dataset[0]
        print(f"  Sample tensors: camera_poses={item['camera_poses'].shape}, "
              f"action_ids={item['action_ids'].shape}")

        # Step 5: Initialize models
        print("\n[5/7] Initializing models...")
        config = StateEncoderConfig(embed_dim=64, continuous_state_dim=18)

        state_ctrl = StateCtrl(config, dit_dim=128)
        cam_ctrl = CamCtrl(embed_dim=64, dit_dim=128, num_frames=81)
        skel_ctrl = SkelCtrl(embed_dim=64, dit_dim=128, num_frames=81)

        # Test StateCtrl forward pass
        entity_discrete = [
            {"entity_type": torch.tensor([0]), "species_id": torch.tensor([0])},
            {"entity_type": torch.tensor([1]), "species_id": torch.tensor([5])},
        ]
        entity_continuous = [torch.randn(1, 18), torch.randn(1, 18)]
        global_discrete = {"stage": torch.tensor([0]), "weather": torch.tensor([1]), "time_of_day": torch.tensor([0])}
        global_continuous = torch.randn(1, 2)

        emb = state_ctrl.encode_state(entity_discrete, entity_continuous, global_discrete, global_continuous)
        print(f"  StateCtrl embedding: {emb.shape}")

        # Test CamCtrl forward pass
        cam_out = cam_ctrl(torch.randn(1, 81, 3), torch.randn(1, 81, 4), torch.randn(1, 81))
        print(f"  CamCtrl output: {cam_out.shape}")

        # Test SkelCtrl forward pass
        skel_out = skel_ctrl(torch.randn(1, 81, 17, 2), torch.randn(1, 81, 15, 2))
        print(f"  SkelCtrl output: {skel_out.shape}")

        # Test StateCtrl-AR
        ar_embeddings = state_ctrl.autoregressive_predict(emb, num_frames=10)
        print(f"  StateCtrl-AR: {len(ar_embeddings)} predicted embeddings")

        # Test DiT conditioning
        dit_features = torch.randn(1, 50, 128)
        conditioned = state_ctrl.condition_dit(emb, dit_features)
        print(f"  DiT conditioning: {conditioned.shape}")

        # Step 6: Training demo
        print("\n[6/7] Training demo (5 steps)...")
        train_config = TrainingConfig(
            model_type="state_ctrl",
            max_iterations=5,
            batch_size=2,
            learning_rate=1e-4,
            log_interval=2,
            save_interval=999999,
            output_dir=Path(tmpdir) / "ckpt",
        )
        trainer = Trainer(train_config)
        loader = create_dataloader(data_dir, batch_size=2, num_frames=81, shuffle=True)
        metrics = trainer.train(state_ctrl, loader)
        print(f"  Avg loss: {metrics.avg_loss:.4f}, Steps: {metrics.num_steps}")

        # Step 7: WildBench evaluation
        print("\n[7/7] Running WildBench evaluation...")
        bench = WildBench()
        gt = samples[:5]
        pred = samples[:5]  # Same as GT for demo

        # Create fake tracked keypoints
        pred_kps = [np.random.randn(100, 17, 2) * 100 + 400 for _ in range(5)]

        result = bench.evaluate(gt, pred, pred_keypoints=pred_kps)
        print(f"  Action Following: {result.action_following_score:.4f}")
        print(f"  State Alignment: {result.state_alignment_score:.4f}")
        print(f"  Camera ATE: {result.ate:.4f}")
        for k, v in result.summary().items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
