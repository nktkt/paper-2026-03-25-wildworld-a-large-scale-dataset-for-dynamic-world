# Assumptions and Limitations

## Assumptions

1. **State embedding dimension**: The paper does not specify the exact embedding dimension for
   the state encoder. We assume 256-d based on typical practice in DiT conditioning.

2. **Hierarchical transformer depth**: Number of transformer layers for entity-level and
   global-level encoding is not specified. We default to 2 layers each.

3. **DiT injection mechanism**: The paper says state embeddings are "injected into the
   intermediate layers of DiT as a conditioning signal" but does not specify which layers or
   the injection method (cross-attention, adaptive layer norm, concatenation). We implement
   an adaptive layer norm (adaLN) interface, which is standard for DiT conditioning.

4. **Skeleton keypoint count**: The exact number of skeletal keypoints per entity is not stated.
   We assume 17 keypoints for the player (standard human pose) and 15 for monsters (based on
   quadruped skeletons), both configurable.

5. **State decoder architecture**: Not detailed in the paper. We implement a symmetric MLP
   decoder that reconstructs both discrete (via classification) and continuous (via regression)
   states.

6. **State predictor architecture**: Not detailed. We implement an MLP that takes the current
   state embedding and predicts the next-frame state embedding.

7. **Camera occlusion threshold**: The paper mentions "below a threshold for a sustained number
   of frames" without specifying values. We default to distance < 3.0 units for > 10
   consecutive frames.

8. **Luminance thresholds**: The paper says "extremely high or low average brightness" without
   exact values. We default to luma < 16 or luma > 240 (on 0-255 scale).

9. **Action Following prompt design**: The paper mentions "detailed prompts for each category"
   (movement, fast displacement, attack) but does not provide them. We design prompts based
   on the described categories.

10. **State Alignment coordinate accuracy**: Computed as "average fraction of frames whose
    predicted locations fall within thresholds of 4, 8, 16, and 32 pixels". We implement this
    as the mean over all thresholds, matching the paper's formulation.

## Known Limitations

1. **No actual game data**: WildWorld dataset requires Monster Hunter: Wilds. We provide
   synthetic data for testing and demonstration.

2. **No video generation backbone**: The full StateCtrl requires Wan2.2-Fun-5B-Control as
   backbone. We provide the conditioning module as a standalone PyTorch module.

3. **No keypoint tracker**: State Alignment in the paper uses TAPNext for keypoint tracking.
   We compute metrics assuming tracked keypoints are provided.

4. **No LLM judge for Action Following**: Full Action Following requires Gemini 3 Flash.
   We provide both LLM-based (via OpenAI-compatible API) and rule-based fallback modes.

5. **Training not validated**: The model architecture is implemented but not trained on real
   data. Correctness is verified through unit tests on synthetic data.
