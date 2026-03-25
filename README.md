# WildWorld: Action-Conditioned World Modeling with Explicit State

> **Unofficial implementation** of the dataset schema, state-conditioned video generation module (StateCtrl), and WildBench evaluation metrics from the paper ["WildWorld: A Large-Scale Dataset for Dynamic World Modeling with Actions and Explicit State toward Generative ARPG"](https://arxiv.org/abs/2603.23497).

## What This Project Implements

This project provides a working implementation of the core technical contributions from the WildWorld paper:

### Included

- **Dataset schema and I/O** — Complete data model for WildWorld samples: per-frame actions (weapon_type, bank_id, motion_id), entity states (position, rotation, velocity, health, stamina), 3D skeletal keypoints, camera poses, depth map references, and global state (stage, weather, time)
- **Data quality filters** — All 5 filters from Section 3.3: duration, temporal continuity, luminance, camera occlusion, and character occlusion
- **StateCtrl module** (Section 5.1) — Discrete state embeddings + continuous state MLP + hierarchical entity/global transformer encoder + adaptive layer norm (adaLN) conditioning for DiT injection + state decoder loss + state predictor loss + autoregressive inference (StateCtrl-AR)
- **WildBench evaluation metrics** (Section 4.1) — Action Following (segment-level action consistency scoring), State Alignment (coordinate accuracy at {4, 8, 16, 32}px thresholds), Camera Control (ATE and RPE)
- **Synthetic data generator** — Produces realistic samples with combat dynamics for testing
- **CLI** — Commands for data generation, filtering, and evaluation demo

### Intentionally Omitted

- Actual Monster Hunter: Wilds game data capture (requires the game + custom toolchain)
- Wan2.2 / DiT video generation backbone (too large for standalone use)
- Training on 108M frames (requires production GPU cluster)
- OBS Studio / Reshade recording integration
- VBench perceptual metrics (use existing [vbench](https://github.com/Vchitect/VBench) library)

## Relation to the Original Paper

This is an **unofficial** implementation focusing on reproducible components. The paper proposes a dataset (WildWorld) and benchmark (WildBench) collected from Monster Hunter: Wilds. Since the game data is not publicly available, this implementation provides:

1. The complete data schema matching the paper's 119 annotation columns per frame
2. A standalone StateCtrl PyTorch module that can be integrated with any DiT-based video model
3. The exact evaluation metrics described in Section 4.1

See [`docs/assumptions.md`](docs/assumptions.md) for details on assumptions made where the paper is underspecified.

## Project Structure

```
src/wildworld/
├── config.py                      # Configuration (filter thresholds, model hyperparams)
├── data/
│   ├── schema.py                  # Action, EntityState, GlobalState, CameraPose, Sample
│   ├── filters.py                 # 5 data quality filters (Sec 3.3)
│   └── synthetic.py               # Synthetic data generator
├── models/
│   ├── state_encoder.py           # DiscreteStateEncoder, ContinuousStateEncoder,
│   │                              # EntityEncoder, HierarchicalStateEncoder
│   ├── state_ctrl.py              # StateCtrl (encoder + decoder + predictor + adaLN)
│   └── losses.py                  # StateDecoderLoss, StatePredictorLoss
├── evaluation/
│   ├── action_following.py        # Action Following metric (Sec 4.1)
│   ├── state_alignment.py         # State Alignment metric (Sec 4.1)
│   └── camera_metrics.py          # ATE, RPE camera metrics
└── cli.py                         # CLI interface
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- NumPy, Pydantic, Click, Rich, tqdm

## Installation

```bash
pip install -e .

# For development
pip install -e ".[dev]"
```

## Usage

### Generate Synthetic Data

```bash
wildworld generate --num-samples 20 --num-frames 300 --output data/synthetic
```

### Filter Data

```bash
wildworld filter-data --input-dir data/synthetic --output-dir data/filtered
```

### Run Evaluation Demo

```bash
wildworld demo-eval
```

### Python API

```python
import torch
from wildworld.config import StateEncoderConfig
from wildworld.models import StateCtrl

# Create StateCtrl module
config = StateEncoderConfig(embed_dim=256)
model = StateCtrl(config, dit_dim=1024)

# Encode a game state (batch=2, 2 entities)
entity_discrete = [
    {"entity_type": torch.tensor([0, 0]), "species_id": torch.tensor([0, 0])},  # players
    {"entity_type": torch.tensor([1, 1]), "species_id": torch.tensor([5, 10])},  # monsters
]
entity_continuous = [torch.randn(2, 18), torch.randn(2, 18)]
global_discrete = {"stage": torch.tensor([0, 1]), "weather": torch.tensor([0, 2]), "time_of_day": torch.tensor([0, 1])}
global_continuous = torch.randn(2, 2)

# Get state embedding
embedding = model.encode_state(entity_discrete, entity_continuous, global_discrete, global_continuous)
print(f"State embedding: {embedding.shape}")  # (2, 256)

# Inject into DiT features
dit_features = torch.randn(2, 100, 1024)
conditioned = model.condition_dit(embedding, dit_features)  # (2, 100, 1024)

# Autoregressive prediction (StateCtrl-AR)
predicted = model.autoregressive_predict(embedding, num_frames=81)
print(f"Predicted {len(predicted)} frame embeddings")
```

### Evaluation

```python
import numpy as np
from wildworld.evaluation import StateAlignmentScorer, ActionFollowingScorer

# State Alignment
scorer = StateAlignmentScorer(thresholds=[4, 8, 16, 32])
gt_keypoints = np.random.randn(100, 17, 2) * 100 + 400
pred_keypoints = gt_keypoints + np.random.randn(100, 17, 2) * 5
result = scorer.compute(gt_keypoints, pred_keypoints)
print(f"State Alignment: {result.mean_accuracy:.4f}")

# Action Following
af_scorer = ActionFollowingScorer(mode="rule")
gt_actions = [(0, 5, 10)] * 50 + [(0, 10, 20)] * 50
pred_actions = [(0, 5, 10)] * 50 + [(0, 10, 20)] * 50
result = af_scorer.score_by_action_ids(gt_actions, pred_actions)
print(f"Action Following: {result.score:.4f}")
```

## Testing

```bash
pytest tests/ -v
```

All 58 tests pass covering: schema, filters, state encoder, losses, evaluation metrics, and synthetic data.

## Limitations

1. **No actual game data** — WildWorld requires Monster Hunter: Wilds. Synthetic data provided for demonstration.
2. **StateCtrl is standalone** — Not integrated with a full DiT video generation backbone (Wan2.2). The conditioning module can be plugged into any compatible architecture.
3. **Action Following LLM mode** requires an OpenAI-compatible API. Rule-based mode works without external dependencies.
4. **State Alignment** requires pre-tracked keypoints. The paper uses TAPNext; any keypoint tracker can be used.
5. **Training not validated on real data** — Architecture correctness verified through unit tests on synthetic data.

## Future Work

- Integration with Wan2.2-Fun or similar DiT backbone for end-to-end training
- Support for the actual WildWorld dataset when released
- TAPNext integration for automatic keypoint tracking in State Alignment
- VBench integration for Video Quality metrics (MS, DD, AQ, IQ)

## Citation

```bibtex
@article{meng2026wildworld,
  title={WildWorld: A Large-Scale Dataset for Dynamic World Modeling with Actions and Explicit State toward Generative ARPG},
  author={Meng, Zian and Shi, Shuwei and Peng, Wenshuo and Wu, Yuwei and Zheng, Bo and Li, Chuanhao and Zhang, Kaipeng},
  journal={arXiv preprint arXiv:2603.23497},
  year={2026}
}
```

## License

Apache 2.0 — This is an unofficial implementation, not affiliated with the original authors.
