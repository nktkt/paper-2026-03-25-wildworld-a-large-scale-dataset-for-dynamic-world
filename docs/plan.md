# Implementation Plan

## Summary

WildWorld proposes a large-scale action-conditioned world modeling dataset (108M frames) from
Monster Hunter: Wilds, with explicit per-frame state annotations (actions, skeletons, world states,
camera poses, depth maps). The paper introduces WildBench, an evaluation benchmark with two key
metrics: **Action Following** (LLM-based segment-level action consistency) and **State Alignment**
(keypoint tracking accuracy at multiple pixel thresholds).

The paper's main model contribution is **StateCtrl**, which conditions video generation on
structured game state by encoding discrete states via embeddings, continuous states via MLP,
applying entity-level and global-level hierarchical transformer modeling, and injecting the
resulting embedding into a DiT video generation backbone.

## MVP Scope

Given that the full paper requires game data capture from Monster Hunter: Wilds and training on
108M frames with production GPU clusters, the MVP focuses on:

1. **Dataset Schema & Format** - Complete data schema for WildWorld samples (actions, states,
   skeletons, camera poses, depth) with I/O utilities.
2. **Data Filtering Pipeline** - All 5 filters from the paper (duration, temporal continuity,
   luminance, camera occlusion, character occlusion).
3. **State Representation Module** - Discrete state embeddings + continuous state MLP encoding +
   hierarchical entity/global transformer encoder, as described in Section 5.1.
4. **StateCtrl Conditioning Module** - State decoder (reconstruction loss) + state predictor
   (next-frame prediction loss) + DiT injection interface.
5. **WildBench Evaluation Metrics** - Action Following scorer + State Alignment (coordinate
   accuracy at thresholds 4, 8, 16, 32 pixels).
6. **Synthetic Demo Data** - Generator for realistic synthetic samples to demonstrate the pipeline.

## Architecture

```
WildWorld Sample
├── frames: [RGB images at 30 FPS]
├── depth:  [per-frame depth maps]
├── actions: [per-frame (weapon_type, bank_id, motion_id)]
├── states:
│   ├── player: {position, rotation, velocity, health, stamina, animation_id}
│   ├── monster: {species, position, rotation, velocity, health, animation_id}
│   └── global: {stage, weather, time_of_day, camera_pose}
└── skeleton: [per-frame 3D keypoints for player + monster]

StateCtrl Module
├── DiscreteStateEncoder   → trainable embeddings for categorical states
├── ContinuousStateEncoder → MLP for numeric states → same feature space
├── EntityEncoder          → per-entity state aggregation
├── GlobalEncoder          → global state encoding
├── HierarchicalTransformer → entity relations → unified state embedding
├── StateDecoder           → reconstruct original states (decoder loss)
└── StatePredictor         → predict next-frame state (predictor loss)

WildBench Evaluation
├── ActionFollowingScorer  → segment-level action consistency (LLM or rule-based)
└── StateAlignmentScorer   → keypoint coordinate accuracy @ {4,8,16,32}px
```

## File Plan

```
src/wildworld/
├── __init__.py
├── config.py              # Configuration classes
├── data/
│   ├── __init__.py
│   ├── schema.py          # Dataset schema: Sample, Frame, Action, State, Skeleton
│   ├── filters.py         # 5 data quality filters
│   └── synthetic.py       # Synthetic data generator for demos
├── models/
│   ├── __init__.py
│   ├── state_encoder.py   # Discrete/continuous state encoding + hierarchical transformer
│   ├── state_ctrl.py      # StateCtrl conditioning (decoder + predictor + injection)
│   └── losses.py          # Decoder loss + predictor loss
├── evaluation/
│   ├── __init__.py
│   ├── action_following.py   # Action Following metric
│   ├── state_alignment.py    # State Alignment metric (coordinate accuracy)
│   └── camera_metrics.py     # ATE / RPE camera metrics
└── cli.py                 # CLI interface
tests/
├── test_schema.py
├── test_filters.py
├── test_state_encoder.py
├── test_losses.py
├── test_evaluation.py
└── test_synthetic.py
```

## Test Plan

- Unit tests for data schema (serialization, validation)
- Unit tests for all 5 filters with edge cases
- Unit tests for state encoder dimensions and forward pass
- Unit tests for losses (decoder + predictor)
- Unit tests for evaluation metrics (known inputs → known outputs)
- Integration test: synthetic data → filter → encode → evaluate

## Risks

- StateCtrl's exact DiT injection mechanism is not fully specified (layer indices, injection method).
  We implement a general conditioning interface.
- The paper uses Wan2.2 as the backbone, which we do not include (too large).
  We provide the conditioning module as a standalone component.
- Action Following uses Gemini 3 Flash as judge. We implement both LLM-based and rule-based modes.

## Explicit Non-Goals

- Full Wan2.2 / DiT backbone training or inference
- Game data acquisition from Monster Hunter: Wilds
- Training on 108M frames
- OBS Studio / Reshade integration
- Full VBench metric suite (MS, DD, AQ, IQ) — use existing vbench library
- Automated gameplay AI
