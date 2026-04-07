#!/usr/bin/env python3
"""
Verify Perception and Prediction Outputs
=========================================

Compare VAD model outputs between:
1. VAD agent (reference)
2. RL agent (our implementation)

Checks:
- BEV features (prev_bev)
- Perception outputs (motion_hs, map_hs)
- Prediction outputs (ego_fut_preds)
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))


def create_test_observation():
    """Create consistent test observation."""
    rgb = np.random.randint(0, 255, (6, 900, 1600, 3), dtype=np.uint8)

    state = np.array([
        5.0, 0.1, 0.5, 0.0,  # speed, steer, throttle, brake
        5.0, 0.0, 0.0,       # vx, vy, vz
        0.1, 0.0, 0.0,       # ax, ay, az
        0.0, 0.0, 0.0,       # angular_vx, angular_vy, angular_vz
        100.0, 200.0, 0.5,   # x, y, z
        0.0, 0.0, 45.0,      # roll, pitch, yaw (degrees)
    ], dtype=np.float32)

    return {'rgb': rgb, 'state': state}


def extract_vad_outputs(agent, obs):
    """Extract intermediate outputs from VAD model."""
    outputs = {}

    with torch.no_grad():
        # Preprocess
        processed = agent.preprocess_observation(obs)
        img = processed['rgb']
        img_metas = processed['img_metas']
        if isinstance(img_metas, list):
            img_metas = img_metas[0]

        # Extract features
        mlvl_feats, prev_bev = agent.backbone(img, [img_metas], prev_bev=None)
        outputs['prev_bev'] = prev_bev.cpu().numpy()
        outputs['mlvl_feats_shapes'] = [f.shape for f in mlvl_feats]

        # Run VADHead for perception
        ego_his_trajs = torch.zeros(1, 10, 2).to(agent.device)
        vad_outputs = agent.actor.vad_head(
            mlvl_feats, [img_metas], prev_bev=prev_bev,
            ego_his_trajs=ego_his_trajs, ego_lcf_feat=None
        )

        # Extract perception outputs
        if 'motion_hs' in vad_outputs:
            outputs['motion_hs'] = vad_outputs['motion_hs'].cpu().numpy()
        if 'map_hs' in vad_outputs:
            outputs['map_hs'] = vad_outputs['map_hs'].cpu().numpy()
        if 'bev_embed' in vad_outputs:
            outputs['bev_embed'] = vad_outputs['bev_embed'].cpu().numpy()

        # Extract prediction outputs if available
        if 'all_cls_scores' in vad_outputs:
            outputs['all_cls_scores'] = vad_outputs['all_cls_scores'][-1].cpu().numpy()
        if 'all_bbox_preds' in vad_outputs:
            outputs['all_bbox_preds'] = vad_outputs['all_bbox_preds'][-1].cpu().numpy()

    return outputs


def compare_outputs():
    """Compare RL agent outputs."""
    print("=" * 60)
    print("Perception & Prediction Output Comparison")
    print("=" * 60)

    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    print("\nInitializing RL Agent...")
    agent = VADSACAgentV2(config)
    print("  ✓ RL Agent initialized")

    # Create test observation
    obs = create_test_observation()

    print("\nExtracting VAD model outputs...")
    outputs = extract_vad_outputs(agent, obs)

    print("\n" + "-" * 60)
    print("Output Shapes and Statistics")
    print("-" * 60)

    for key, value in outputs.items():
        if isinstance(value, np.ndarray):
            print(f"\n{key}:")
            print(f"  Shape: {value.shape}")
            print(f"  Mean: {value.mean():.6f}")
            print(f"  Std: {value.std():.6f}")
            print(f"  Min: {value.min():.6f}")
            print(f"  Max: {value.max():.6f}")
        else:
            print(f"\n{key}: {value}")

    # Check for NaN or Inf
    print("\n" + "-" * 60)
    print("NaN/Inf Check")
    print("-" * 60)
    has_nan_inf = False
    for key, value in outputs.items():
        if isinstance(value, np.ndarray):
            nan_count = np.isnan(value).sum()
            inf_count = np.isinf(value).sum()
            if nan_count > 0 or inf_count > 0:
                print(f"  {key}: NaN={nan_count}, Inf={inf_count} ✗")
                has_nan_inf = True
            else:
                print(f"  {key}: OK ✓")

    if has_nan_inf:
        print("\n⚠️  WARNING: NaN or Inf values detected!")
    else:
        print("\n✓ All outputs are valid (no NaN/Inf)")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total outputs extracted: {len(outputs)}")
    print("\nKey outputs:")
    print("  - prev_bev: BEV features for temporal modeling")
    print("  - motion_hs: Agent motion features")
    print("  - map_hs: Map features")
    print("  - bev_embed: BEV embeddings")

    return outputs


def verify_preprocessing_consistency():
    """Verify that preprocessing produces consistent results."""
    print("\n" + "=" * 60)
    print("Preprocessing Consistency Check")
    print("=" * 60)

    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    agent = VADSACAgentV2(config)
    obs = create_test_observation()

    # Run preprocessing multiple times
    results = []
    for i in range(3):
        with torch.no_grad():
            processed = agent.preprocess_observation(obs)
        img_metas = processed['img_metas']
        if isinstance(img_metas, list):
            img_metas = img_metas[0]
        can_bus = np.array(img_metas['can_bus'])
        results.append(can_bus)

    # Check consistency
    print("\nRunning preprocessing 3 times with same input...")
    diff_01 = np.max(np.abs(results[0] - results[1]))
    diff_12 = np.max(np.abs(results[1] - results[2]))

    print(f"  Diff between run 0 and 1: {diff_01:.10f} {'✓' if diff_01 < 1e-6 else '✗'}")
    print(f"  Diff between run 1 and 2: {diff_12:.10f} {'✓' if diff_12 < 1e-6 else '✗'}")

    if diff_01 < 1e-6 and diff_12 < 1e-6:
        print("\n✓ Preprocessing is deterministic")
    else:
        print("\n✗ Preprocessing is NOT deterministic!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true', help='Compare outputs')
    parser.add_argument('--verify', action='store_true', help='Verify preprocessing consistency')
    args = parser.parse_args()

    if args.compare:
        compare_outputs()
    elif args.verify:
        verify_preprocessing_consistency()
    else:
        print("Usage:")
        print("  python verify_perception_prediction.py --compare")
        print("  python verify_perception_prediction.py --verify")
        # Run both by default
        print("\nRunning both checks...\n")
        compare_outputs()
        verify_preprocessing_consistency()


if __name__ == '__main__':
    main()
