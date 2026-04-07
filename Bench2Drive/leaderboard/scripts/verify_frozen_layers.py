#!/usr/bin/env python3
"""
Verify Frozen Layer Output Consistency
======================================

Compare the frozen VAD backbone outputs between:
1. VAD-SAC RL Agent (vad_sac_agent_v2.py)
2. Original VAD Agent (vad_b2d_agent.py)

This ensures both agents produce identical outputs for the same input,
confirming the RL agent correctly uses pre-trained weights.

Usage:
    python verify_frozen_layers.py
"""

import os
import sys
import copy
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo' / 'adzoo' / 'vad'))

from mmcv import Config
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as mm_collate_to_batch_form

# Import VAD modules
try:
    from mmcv.models.dense_heads.VAD_head import VADHead
    from mmcv.models.detectors.VAD import VAD
    from mmcv.models import build_model
    from mmcv.utils import load_checkpoint
except ImportError as e:
    print(f"Error importing VAD modules: {e}")
    sys.exit(1)

# Import RL agent
from rl.vad_sac_agent_v2 import VADSACAgentV2
from rl.vad_sac_config import VADSACConfig


def create_vad_b2d_agent():
    """Create original VAD agent (similar to vad_b2d_agent.py)."""
    config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'
    checkpoint_path = '/home/tmp2/vad_b2d_base.pth'

    cfg = Config.fromfile(config_path)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))

    # Load checkpoint
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu', strict=True)
    model.cuda()
    model.eval()

    # Build inference pipeline
    inference_pipeline = []
    for p in cfg.inference_only_pipeline:
        if p["type"] not in ['LoadMultiViewImageFromFilesInCeph', 'LoadMultiViewImageFromFiles']:
            inference_pipeline.append(p)
    inference_pipeline = Compose(inference_pipeline)

    return model, inference_pipeline, cfg


def create_rl_agent():
    """Create VAD-SAC RL agent."""
    config = VADSACConfig()
    agent = VADSACAgentV2(config)
    return agent


def prepare_input_data():
    """Create synthetic input data for both agents."""
    # Create synthetic 6-camera images
    np.random.seed(42)
    rgb = np.random.randint(0, 255, (6, 128, 224, 3), dtype=np.uint8)

    # Camera order: front, front_left, front_right, back, back_left, back_right
    cam_names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

    # Create can_bus with non-zero values to test rotation
    can_bus = np.zeros(18, dtype=np.float32)
    can_bus[0] = 10.5  # x position
    can_bus[1] = 20.3  # y position
    can_bus[3:7] = [0.707, 0, 0, 0.707]  # quaternion (90 degree rotation)
    can_bus[7] = 5.0  # speed
    can_bus[16] = np.pi / 2  # theta
    can_bus[17] = 90.0  # theta in degrees

    # Create lidar2img matrices (identity for simplicity)
    lidar2img = [np.eye(4, dtype=np.float32) for _ in range(6)]

    return rgb, can_bus, lidar2img, cam_names


def run_vad_b2d_agent(model, pipeline, cfg, rgb, can_bus, lidar2img, cam_names):
    """Run original VAD agent and extract intermediate outputs."""
    print("\n=== Running Original VAD Agent ===")

    # Build results dict
    results = {
        'img': [rgb[i] for i in range(6)],
        'lidar2img': lidar2img,
        'can_bus': can_bus,
        'ego_fut_cmd': np.zeros(6, dtype=np.float32),
        'scene_token': 'test_scene',
        'timestamp': 0.0,
    }

    # Run inference pipeline
    results = pipeline(results)

    # Collate to batch form
    input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)

    # Move to GPU
    for key, data in input_data_batch.items():
        if key != 'img_metas' and torch.is_tensor(data[0]):
            data[0] = data[0].cuda()

    # Extract intermediate outputs
    img = input_data_batch['img'][0].cuda()  # [1, 6, 3, H, W]
    img_metas = input_data_batch['img_metas'][0]

    print(f"Input image shape: {img.shape}")
    print(f"img_metas can_bus: {img_metas[0]['can_bus'][-5:]}")  # Last 5 elements

    with torch.no_grad():
        # Extract image features
        mlvl_feats = model.extract_img_feat(img, img_metas)
        print(f"\nMulti-level features:")
        for i, feat in enumerate(mlvl_feats):
            print(f"  Level {i}: {feat.shape}, mean={feat.mean().item():.6f}, std={feat.std().item():.6f}")

        # Extract BEV features (prev_bev=None)
        prev_bev = None
        new_prev_bev = model.pts_bbox_head(
            mlvl_feats,
            img_metas,
            prev_bev=prev_bev,
            only_bev=True
        )
        print(f"\nBEV features: {new_prev_bev.shape}")
        print(f"  mean={new_prev_bev.mean().item():.6f}, std={new_prev_bev.std().item():.6f}")

        # Run full forward to get VADHead outputs
        outs = model.pts_bbox_head(
            mlvl_feats,
            img_metas,
            prev_bev=prev_bev,
        )

        print(f"\nVADHead outputs:")
        for key in outs:
            if torch.is_tensor(outs[key]):
                print(f"  {key}: {outs[key].shape}, mean={outs[key].mean().item():.6f}")

    return {
        'mlvl_feats': mlvl_feats,
        'new_prev_bev': new_prev_bev,
        'outs': outs,
        'img_metas': img_metas,
    }


def run_rl_agent(agent, rgb, can_bus):
    """Run RL agent and extract intermediate outputs."""
    print("\n=== Running RL VAD-SAC Agent ===")

    # Build observation
    state = np.zeros(21, dtype=np.float32)
    obs = {
        'rgb': rgb,
        'state': state,
        'scene_token': 'test_scene',
        'can_bus': can_bus,
    }

    # Preprocess
    obs_processed = agent.preprocess_observation(obs)
    img = obs_processed['rgb']  # [1, 6, 3, H, W]
    img_metas = [obs_processed['img_metas']]

    print(f"Input image shape: {img.shape}")
    print(f"img_metas can_bus: {img_metas[0]['can_bus'][-5:]}")

    with torch.no_grad():
        # Extract image features
        mlvl_feats, new_prev_bev = agent.backbone(img, img_metas, prev_bev=None)

        print(f"\nMulti-level features:")
        for i, feat in enumerate(mlvl_feats):
            print(f"  Level {i}: {feat.shape}, mean={feat.mean().item():.6f}, std={feat.std().item():.6f}")

        print(f"\nBEV features: {new_prev_bev.shape}")
        print(f"  mean={new_prev_bev.mean().item():.6f}, std={new_prev_bev.std().item():.6f}")

        # Run actor to get VADHead outputs
        traj, log_prob, entropy, info = agent.actor(
            mlvl_feats,
            img_metas,
            prev_bev=None,
            ego_his_trajs=torch.zeros(1, 10, 2).to(agent.device),
            ego_lcf_feat=None,
            deterministic=False,
        )

        print(f"\nActor outputs:")
        print(f"  trajectory: {traj.shape}, mean={traj.mean().item():.6f}")

    return {
        'mlvl_feats': mlvl_feats,
        'new_prev_bev': new_prev_bev,
        'traj': traj,
    }


def compare_outputs(vad_outputs, rl_outputs):
    """Compare outputs from both agents."""
    print("\n=== Comparing Outputs ===")

    all_match = True

    # Compare multi-level features
    print("\n1. Multi-level features comparison:")
    for i in range(len(vad_outputs['mlvl_feats'])):
        vad_feat = vad_outputs['mlvl_feats'][i]
        rl_feat = rl_outputs['mlvl_feats'][i]

        if vad_feat.shape != rl_feat.shape:
            print(f"  Level {i}: SHAPE MISMATCH! VAD={vad_feat.shape}, RL={rl_feat.shape}")
            all_match = False
            continue

        diff = (vad_feat - rl_feat).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        if max_diff < 1e-5:
            print(f"  Level {i}: ✓ MATCH (max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e})")
        else:
            print(f"  Level {i}: ✗ MISMATCH! max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")
            all_match = False

    # Compare BEV features
    print("\n2. BEV features comparison:")
    vad_bev = vad_outputs['new_prev_bev']
    rl_bev = rl_outputs['new_prev_bev']

    if vad_bev.shape != rl_bev.shape:
        print(f"  SHAPE MISMATCH! VAD={vad_bev.shape}, RL={rl_bev.shape}")
        all_match = False
    else:
        diff = (vad_bev - rl_bev).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        if max_diff < 1e-5:
            print(f"  ✓ MATCH (max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e})")
        else:
            print(f"  ✗ MISMATCH! max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")
            all_match = False

    return all_match


def main():
    print("=" * 70)
    print("Verifying Frozen Layer Output Consistency")
    print("=" * 70)

    # Prepare input data
    rgb, can_bus, lidar2img, cam_names = prepare_input_data()
    print(f"\nInput: {rgb.shape}, dtype={rgb.dtype}")
    print(f"can_bus: {can_bus[:5]}... (last element: {can_bus[-1]})")

    # Create agents
    print("\nCreating agents...")
    vad_model, vad_pipeline, vad_cfg = create_vad_b2d_agent()
    rl_agent = create_rl_agent()

    # Run both agents
    vad_outputs = run_vad_b2d_agent(vad_model, vad_pipeline, vad_cfg, rgb, can_bus, lidar2img, cam_names)
    rl_outputs = run_rl_agent(rl_agent, rgb, can_bus)

    # Compare outputs
    all_match = compare_outputs(vad_outputs, rl_outputs)

    # Final result
    print("\n" + "=" * 70)
    if all_match:
        print("✓ ALL TESTS PASSED: Frozen layer outputs are consistent!")
    else:
        print("✗ TESTS FAILED: Frozen layer outputs differ!")
    print("=" * 70)

    return all_match


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
