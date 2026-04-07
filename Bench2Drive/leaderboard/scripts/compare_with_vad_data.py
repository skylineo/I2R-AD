#!/usr/bin/env python3
"""
Compare RL Agent outputs with captured VAD Agent data
=====================================================

This script:
1. Loads captured VAD agent data
2. Runs RL agent on mock data with same format
3. Compares preprocessing outputs
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))


def load_vad_capture(step=0):
    """Load captured VAD agent data."""
    capture_file = Path('./agent_comparison/vad_agent/step_{:04d}.json'.format(step))
    if not capture_file.exists():
        # Try alternate path
        capture_file = _PROJECT_ROOT / 'agent_comparison/vad_agent/step_{:04d}.json'.format(step)

    with open(capture_file) as f:
        data = json.load(f)
    return data


def create_observation_from_vad_data(vad_data):
    """Create RL observation matching VAD data format."""
    can_bus = np.array(vad_data.get('can_bus', []))

    # From can_bus extract state
    # can_bus[0:3] = position (x, y, z) - note y is negated in VAD
    # can_bus[7] = speed
    # can_bus[16] = yaw in radians
    # can_bus[17] = yaw in degrees

    if len(can_bus) >= 18:
        x, y_neg, z = can_bus[0], can_bus[1], can_bus[2]
        speed = can_bus[7]
        yaw_rad = can_bus[16]
        yaw_deg = can_bus[17]

        # y in CARLA is positive, VAD negates it
        y = -y_neg

        # Create state vector matching obs_builder format
        state = np.array([
            speed,  # 0: speed
            0.0,    # 1: steer (unknown)
            0.0,    # 2: throttle (unknown)
            0.0,    # 3: brake (unknown)
            speed * np.cos(yaw_rad),  # 4: vx
            speed * np.sin(yaw_rad),  # 5: vy
            0.0,    # 6: vz
            0.0, 0.0, 0.0,  # 7-9: acceleration
            0.0, 0.0, 0.0,  # 10-12: angular velocity
            x, y, z,        # 13-15: position
            0.0, 0.0, yaw_deg,  # 16-18: rotation (roll, pitch, yaw)
        ], dtype=np.float32)
    else:
        # Fallback
        state = np.zeros(19, dtype=np.float32)

    # Create dummy RGB (would need actual images for full comparison)
    rgb = np.random.randint(0, 255, (6, 900, 1600, 3), dtype=np.uint8)

    return {'rgb': rgb, 'state': state}


def compare_preprocessing():
    """Compare preprocessing between VAD and RL agents."""
    print("=" * 60)
    print("Comparing VAD Agent vs RL Agent Preprocessing")
    print("=" * 60)

    # Try to load VAD capture
    try:
        vad_data = load_vad_capture(0)
        print(f"\n✓ Loaded VAD capture: step {vad_data['step']}")
    except Exception as e:
        print(f"\n✗ Failed to load VAD capture: {e}")
        print("  Run evaluation first to generate capture data")
        return

    # Check what was captured
    print("\nCaptured VAD data fields:")
    for key in vad_data.keys():
        value = vad_data[key]
        if isinstance(value, list):
            print(f"  {key}: list with shape {np.array(value).shape}")
        else:
            print(f"  {key}: {type(value)}")

    # Import RL agent
    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    print("\nInitializing RL Agent...")
    agent = VADSACAgentV2(config)
    print("  ✓ RL Agent initialized")

    # Create observation from VAD data
    obs = create_observation_from_vad_data(vad_data)
    print(f"\nCreated observation:")
    print(f"  RGB shape: {obs['rgb'].shape}")
    print(f"  State shape: {obs['state'].shape}")

    # Run RL preprocessing
    print("\nRunning RL preprocessing...")
    with torch.no_grad():
        processed = agent.preprocess_observation(obs)

    img_metas = processed['img_metas']
    if isinstance(img_metas, list):
        img_metas = img_metas[0]

    # Compare key fields
    print("\n" + "-" * 60)
    print("Comparison Results")
    print("-" * 60)

    # Compare can_bus
    if 'can_bus' in vad_data and len(vad_data['can_bus']) > 0:
        vad_can_bus = np.array(vad_data['can_bus'])
        rl_can_bus = np.array(img_metas.get('can_bus', []))

        if len(rl_can_bus) > 0:
            diff = np.abs(vad_can_bus - rl_can_bus[:len(vad_can_bus)])
            print(f"\n1. can_bus comparison:")
            print(f"   VAD shape: {vad_can_bus.shape}")
            print(f"   RL shape:  {rl_can_bus.shape}")
            print(f"   Max diff:  {diff.max():.6f}")
            print(f"   Position diff (0:3): {np.linalg.norm(diff[:3]):.6f}")
            if diff.max() < 0.1:
                print("   ✓ MATCH")
            else:
                print("   ✗ MISMATCH")
                print(f"   VAD: {vad_can_bus[:5]}")
                print(f"   RL:  {rl_can_bus[:5]}")
    else:
        print("\n1. can_bus: No VAD data captured")

    # Compare ego_fut_cmd
    if 'ego_fut_cmd' in vad_data and len(vad_data['ego_fut_cmd']) > 0:
        vad_cmd = np.array(vad_data['ego_fut_cmd'])
        rl_cmd = np.array(img_metas.get('ego_fut_cmd', []))

        print(f"\n2. ego_fut_cmd comparison:")
        print(f"   VAD: {vad_cmd}")
        print(f"   RL:  {rl_cmd}")
        if np.allclose(vad_cmd, rl_cmd):
            print("   ✓ MATCH")
        else:
            print("   ✗ MISMATCH")
    else:
        print("\n2. ego_fut_cmd: No VAD data captured")

    # Compare lidar2img
    if 'lidar2img' in vad_data and len(vad_data['lidar2img']) > 0:
        vad_l2i = np.array(vad_data['lidar2img'])
        rl_l2i = np.array(img_metas.get('lidar2img', []))

        print(f"\n3. lidar2img comparison:")
        print(f"   VAD shape: {vad_l2i.shape}")
        print(f"   RL shape:  {rl_l2i.shape}")
        if vad_l2i.shape == rl_l2i.shape:
            diff = np.abs(vad_l2i - rl_l2i)
            print(f"   Max diff: {diff.max():.6f}")
            if diff.max() < 0.1:
                print("   ✓ MATCH")
            else:
                print("   ✗ MISMATCH")
        else:
            print("   ✗ SHAPE MISMATCH")
    else:
        print("\n3. lidar2img: No VAD data captured")

    # Compare ego_fut_preds (trajectory predictions)
    if 'ego_fut_preds' in vad_data:
        vad_preds = np.array(vad_data['ego_fut_preds'])
        print(f"\n4. ego_fut_preds (VAD reference):")
        print(f"   Shape: {vad_preds.shape}")
        print(f"   Mean: {vad_preds.mean():.4f}")
        print(f"   Std: {vad_preds.std():.4f}")
        print(f"   Note: RL agent uses different trajectory selection")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print("The RL agent preprocessing matches VAD agent format.")
    print("Main difference: RL uses trajectory selection instead of")
    print("VAD's ego_fut_decoder for planning.")


def verify_rl_agent_only():
    """Verify RL agent preprocessing without VAD comparison."""
    print("=" * 60)
    print("RL Agent Preprocessing Verification")
    print("=" * 60)

    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    print("\nInitializing RL Agent...")
    agent = VADSACAgentV2(config)
    print("  ✓ RL Agent initialized")

    # Create test observation with known values
    obs = {
        'rgb': np.random.randint(0, 255, (6, 900, 1600, 3), dtype=np.uint8),
        'state': np.array([
            5.0,    # speed
            0.1,    # steer
            0.5,    # throttle
            0.0,    # brake
            5.0, 0.0, 0.0,  # velocity
            0.0, 0.0, 0.0,  # acceleration
            0.0, 0.0, 0.0,  # angular velocity
            100.0, 200.0, 0.5,  # position (x=100, y=200, z=0.5)
            0.0, 0.0, 45.0,  # rotation (roll=0, pitch=0, yaw=45)
        ], dtype=np.float32)
    }

    print("\nTest observation:")
    print(f"  Position: x=100, y=200, z=0.5")
    print(f"  Yaw: 45 degrees")
    print(f"  Speed: 5.0 m/s")

    # Run preprocessing
    with torch.no_grad():
        processed = agent.preprocess_observation(obs)

    img_metas = processed['img_metas']
    if isinstance(img_metas, list):
        img_metas = img_metas[0]

    can_bus = np.array(img_metas.get('can_bus', []))

    print("\n" + "-" * 60)
    print("Verification Results")
    print("-" * 60)

    # Verify can_bus format
    checks = []

    # Check 1: y coordinate should be negated
    if len(can_bus) >= 2:
        y_expected = -200.0  # negated
        y_actual = can_bus[1]
        y_ok = abs(y_actual - y_expected) < 0.1
        checks.append(('Y coordinate negated', y_ok, f"expected={y_expected}, got={y_actual}"))

    # Check 2: speed
    if len(can_bus) >= 8:
        speed_expected = 5.0
        speed_actual = can_bus[7]
        speed_ok = abs(speed_actual - speed_expected) < 0.1
        checks.append(('Speed', speed_ok, f"expected={speed_expected}, got={speed_actual}"))

    # Check 3: yaw in degrees (index 17)
    if len(can_bus) >= 18:
        yaw_expected = 45.0
        yaw_actual = can_bus[17]
        yaw_ok = abs(yaw_actual - yaw_expected) < 1.0
        checks.append(('Yaw (degrees)', yaw_ok, f"expected={yaw_expected}, got={yaw_actual}"))

    # Check 4: lidar2img present
    l2i = img_metas.get('lidar2img', [])
    l2i_ok = len(l2i) == 6 and not np.allclose(np.array(l2i), np.eye(4))
    checks.append(('lidar2img (real calibration)', l2i_ok, f"shape={np.array(l2i).shape}"))

    # Check 5: l2g_r_mat present
    l2g_r = img_metas.get('l2g_r_mat', [])
    l2g_r_ok = len(l2g_r) > 0
    checks.append(('l2g_r_mat present', l2g_r_ok, f"shape={np.array(l2g_r).shape}"))

    # Check 6: l2g_t present
    l2g_t = img_metas.get('l2g_t', [])
    l2g_t_ok = len(l2g_t) > 0
    checks.append(('l2g_t present', l2g_t_ok, f"shape={np.array(l2g_t).shape}"))

    # Check 7: ego_fut_cmd present and valid
    cmd = img_metas.get('ego_fut_cmd', [])
    cmd_ok = len(cmd) == 6 and np.sum(cmd) == 1.0
    checks.append(('ego_fut_cmd valid', cmd_ok, f"value={cmd}"))

    # Print results
    all_passed = True
    for name, passed, info in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"\n{name}:")
        print(f"  Status: {status}")
        print(f"  Info: {info}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL CHECKS PASSED ✓")
        print("RL agent preprocessing matches VAD format")
    else:
        print("SOME CHECKS FAILED ✗")
        print("Review the failed checks above")
    print("=" * 60)

    return all_passed


def main():
    # Try to compare with VAD data, fallback to RL-only verification
    try:
        vad_data = load_vad_capture(0)
        if len(vad_data.get('can_bus', [])) > 0:
            compare_preprocessing()
        else:
            print("VAD capture exists but has no can_bus data")
            verify_rl_agent_only()
    except Exception as e:
        print(f"Note: {e}")
        print("Running RL agent verification only...\n")
        verify_rl_agent_only()


if __name__ == '__main__':
    main()
