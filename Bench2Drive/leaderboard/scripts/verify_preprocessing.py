"""
Verify Preprocessing Consistency Between Training and Inference
===============================================================

Compare preprocess_observation (inference) vs _preprocess_batch (training)
to ensure they produce identical outputs.
"""

import sys
sys.path.insert(0, '/home/tmp2/Bench2Drive')
sys.path.insert(0, '/home/tmp2/Bench2DriveZoo')
sys.path.insert(0, '/home/tmp2/Bench2DriveZoo/adzoo/vad')

import numpy as np
import torch
from rl.vad_sac_agent_v2 import VADSACAgentV2
from rl.vad_sac_config import VADSACConfig

def main():
    print("=" * 70)
    print("Verifying Preprocessing Consistency")
    print("=" * 70)

    # Create agent
    config = VADSACConfig()
    agent = VADSACAgentV2(config)

    # Create identical input
    np.random.seed(42)
    rgb = np.random.randint(0, 255, (6, 128, 224, 3), dtype=np.uint8)
    state = np.random.randn(21).astype(np.float32)

    # Add batch dimension for _preprocess_batch
    rgb_batch = rgb[np.newaxis]  # [1, 6, 128, 224, 3]
    state_batch = state[np.newaxis]  # [1, 21]

    print(f"\nInput shapes:")
    print(f"  rgb (single): {rgb.shape}")
    print(f"  rgb (batch): {rgb_batch.shape}")

    # 1. Inference preprocessing (preprocess_observation)
    print("\n" + "-" * 70)
    print("1. Inference preprocessing (preprocess_observation)")
    print("-" * 70)
    obs = {'rgb': rgb, 'state': state, 'scene_token': 'test'}
    obs_processed = agent.preprocess_observation(obs)
    img_inference = obs_processed['rgb']  # [1, 6, 3, H, W]
    print(f"Output image shape: {img_inference.shape}")
    print(f"Output image dtype: {img_inference.dtype}")
    print(f"Output image range: [{img_inference.min():.3f}, {img_inference.max():.3f}]")
    print(f"Output image mean: {img_inference.mean():.3f}, std: {img_inference.std():.3f}")

    # 2. Training preprocessing (_preprocess_batch)
    print("\n" + "-" * 70)
    print("2. Training preprocessing (_preprocess_batch)")
    print("-" * 70)
    observations = {'rgb': torch.from_numpy(rgb_batch), 'state': torch.from_numpy(state_batch)}
    batch_processed = agent._preprocess_batch(observations)
    img_training = batch_processed['rgb']  # [1, 6, 3, H, W]
    print(f"Output image shape: {img_training.shape}")
    print(f"Output image dtype: {img_training.dtype}")
    print(f"Output image range: [{img_training.min():.3f}, {img_training.max():.3f}]")
    print(f"Output image mean: {img_training.mean():.3f}, std: {img_training.std():.3f}")

    # 3. Compare
    print("\n" + "=" * 70)
    print("3. Comparison")
    print("=" * 70)

    # Check shape
    if img_inference.shape != img_training.shape:
        print(f"❌ SHAPE MISMATCH!")
        print(f"   Inference: {img_inference.shape}")
        print(f"   Training:  {img_training.shape}")
    else:
        print(f"✓ Shapes match: {img_inference.shape}")

    # Check values
    diff = (img_inference - img_training).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"\nValue differences:")
    print(f"  Max absolute diff: {max_diff:.6f}")
    print(f"  Mean absolute diff: {mean_diff:.6f}")

    if max_diff < 1e-5:
        print(f"  ✓ PASS: Outputs are identical (within tolerance)")
    else:
        print(f"  ❌ FAIL: Outputs differ significantly!")

        # Find where max diff occurs
        max_idx = (diff == diff.max()).nonzero()[0]
        print(f"  Location of max diff: {max_idx}")

    # 4. Check img_metas
    print("\n" + "-" * 70)
    print("4. img_metas comparison")
    print("-" * 70)
    import copy
    img_metas_inference = [copy.deepcopy(obs_processed['img_metas'])]
    img_metas_training = batch_processed['img_metas']

    print(f"Inference img_metas type: {type(img_metas_inference[0])}")
    print(f"Training img_metas type: {type(img_metas_training[0])}")

    # Check can_bus
    can_bus_inf = img_metas_inference[0].get('can_bus', None)
    can_bus_train = img_metas_training[0].get('can_bus', None)
    print(f"\nInference can_bus: {can_bus_inf}")
    print(f"Training can_bus: {can_bus_train}")

    # 5. Test with actual network forward
    print("\n" + "=" * 70)
    print("5. Network output comparison")
    print("=" * 70)

    with torch.no_grad():
        # Inference path
        mlvl_feats_inf, prev_bev_inf = agent.backbone(img_inference, img_metas_inference, prev_bev=None)
        print(f"Inference BEV output: {prev_bev_inf.shape}")

        # Training path
        mlvl_feats_train, prev_bev_train = agent.backbone(img_training, img_metas_training, prev_bev=None)
        print(f"Training BEV output: {prev_bev_train.shape}")

        # Compare BEV features
        bev_diff = (prev_bev_inf - prev_bev_train).abs()
        bev_max_diff = bev_diff.max().item()
        bev_mean_diff = bev_diff.mean().item()

        print(f"\nBEV feature differences:")
        print(f"  Max absolute diff: {bev_max_diff:.6f}")
        print(f"  Mean absolute diff: {bev_mean_diff:.6f}")

        if bev_max_diff < 1e-5:
            print(f"  ✓ PASS: BEV outputs are identical")
        else:
            print(f"  ❌ FAIL: BEV outputs differ!")

    print("\n" + "=" * 70)
    if max_diff < 1e-5 and bev_max_diff < 1e-5:
        print("✓ ALL TESTS PASSED: Preprocessing is consistent!")
    else:
        print("❌ TESTS FAILED: Preprocessing differs between train and inference!")
    print("=" * 70)

if __name__ == '__main__':
    main()
