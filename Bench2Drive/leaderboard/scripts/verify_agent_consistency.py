#!/usr/bin/env python3
"""
Verify RL Agent and VAD Agent Consistency
==========================================

This script loads both agents and compares their preprocessing
and perception outputs using the same input data.

Usage:
    python verify_agent_consistency.py --capture-data
    python verify_agent_consistency.py --compare-captures
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
import numpy as np
import torch

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

# Disable CARLA import for dry-run testing
os.environ['DISABLE_CARLA'] = '1'


def capture_vad_agent_data():
    """Capture VAD agent intermediate outputs during evaluation."""
    print("=" * 60)
    print("Capturing VAD Agent Data")
    print("=" * 60)

    save_dir = Path('./agent_comparison/vad_agent')
    save_dir.mkdir(parents=True, exist_ok=True)

    # Read the VAD agent and add capture hooks
    agent_path = _PROJECT_ROOT / 'leaderboard/team_code/vad_b2d_agent.py'

    with open(agent_path) as f:
        content = f.read()

    # Check if already patched
    if 'CAPTURE_DATA' in content:
        print("VAD agent already patched for data capture")
    else:
        # Add capture code before model inference
        capture_code = '''
        # === DATA CAPTURE ===
        self.capture_step = getattr(self, 'capture_step', 0)
        if self.capture_step < 100:  # Capture first 100 steps
            capture_data = {
                'step': self.step,
                'can_bus': results['can_bus'].tolist(),
                'ego_fut_cmd': results['ego_fut_cmd'].tolist(),
                'lidar2img': results['lidar2img'].tolist(),
                'l2g_r_mat': results['l2g_r_mat'].tolist(),
                'l2g_t': results['l2g_t'].tolist(),
                'img_shape': results.get('img_shape', []),
            }
            import json
            save_path = f'./agent_comparison/vad_agent/step_{self.capture_step:04d}.json'
            with open(save_path, 'w') as f:
                json.dump(capture_data, f)
            self.capture_step += 1
        # === END DATA CAPTURE ===

'''
        # Insert before inference
        content = content.replace(
            'output_data_batch = self.model(input_data_batch',
            capture_code + '        output_data_batch = self.model(input_data_batch'
        )

        # Save patched version
        patched_path = _PROJECT_ROOT / 'leaderboard/team_code/vad_b2d_agent_capturing.py'
        with open(patched_path, 'w') as f:
            f.write(content)

        print(f"Patched VAD agent saved to: {patched_path}")
        print(f"\nTo capture data, run evaluation with:")
        print(f"  export TEAM_AGENT={patched_path}")
        print(f"  bash leaderboard/scripts/run_evaluation_debug.sh")


def create_mock_observation():
    """Create a mock observation matching CARLA output (obs_builder format)."""
    # Match VAD expected input: 6 cameras, 1600x900, RGB
    rgb = np.random.randint(0, 255, (6, 900, 1600, 3), dtype=np.uint8)

    # State format from obs_builder: [speed, steer, throttle, brake, vx, vy, vz,
    #                                  ax, ay, az, wx, wy, wz, x, y, z, roll, pitch, yaw]
    state = np.array([
        5.0,    # 0: speed
        0.1,    # 1: steer
        0.5,    # 2: throttle
        0.0,    # 3: brake
        5.0,    # 4: vx
        0.0,    # 5: vy
        0.0,    # 6: vz
        0.1,    # 7: ax
        0.0,    # 8: ay
        0.0,    # 9: az
        0.0,    # 10: angular_vx (placeholder)
        0.0,    # 11: angular_vy (placeholder)
        0.0,    # 12: angular_vz (placeholder)
        100.0,  # 13: x position
        200.0,  # 14: y position
        0.5,    # 15: z position
        0.0,    # 16: roll
        0.0,    # 17: pitch
        45.0,   # 18: yaw (degrees)
    ], dtype=np.float32)

    return {'rgb': rgb, 'state': state}


def compare_agents_dry_run():
    """Dry run comparison without CARLA."""
    print("=" * 60)
    print("Dry Run: Comparing Agent Preprocessing")
    print("=" * 60)

    # Import RL agent
    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    print("\nInitializing RL Agent...")
    try:
        agent = VADSACAgentV2(config)
        print("  ✓ RL Agent initialized")
    except Exception as e:
        print(f"  ✗ Failed to initialize RL Agent: {e}")
        return

    # Create mock observation
    obs = create_mock_observation()
    print(f"\nMock observation:")
    print(f"  RGB shape: {obs['rgb'].shape}")
    print(f"  State shape: {obs['state'].shape}")

    # Test preprocessing
    print("\nTesting RL Agent preprocessing...")
    try:
        with torch.no_grad():
            processed = agent.preprocess_observation(obs)

        print(f"  ✓ Preprocessing successful")
        print(f"  Processed RGB shape: {processed['rgb'].shape}")
        print(f"  Processed state shape: {processed['state'].shape}")

        # Check img_metas
        img_metas = processed['img_metas']
        if isinstance(img_metas, list):
            img_metas = img_metas[0]

        print(f"\n  img_metas contents:")
        for key in ['can_bus', 'lidar2img', 'l2g_r_mat', 'l2g_t', 'ego_fut_cmd']:
            if key in img_metas:
                val = img_metas[key]
                if isinstance(val, (list, np.ndarray)):
                    print(f"    {key}: {type(val).__name__} with shape {np.array(val).shape}")
                else:
                    print(f"    {key}: {type(val).__name__}")
            else:
                print(f"    {key}: MISSING ✗")

        # Check can_bus specific values
        if 'can_bus' in img_metas:
            can_bus = img_metas['can_bus']
            if isinstance(can_bus, np.ndarray):
                can_bus = can_bus.tolist()
            print(f"\n  can_bus analysis:")
            print(f"    Position (0:3): {can_bus[0]:.4f}, {can_bus[1]:.4f}, {can_bus[2]:.4f}")
            print(f"    Y should be negated: input_y={obs['state'][14]:.4f}, can_bus_y={can_bus[1]:.4f}")
            print(f"    Rotation (3:7): {can_bus[3]:.4f}, {can_bus[4]:.4f}, {can_bus[5]:.4f}, {can_bus[6]:.4f}")
            print(f"    Speed (7): {can_bus[7]:.4f}")
            print(f"    Theta (16,17): {can_bus[16]:.4f} rad, {can_bus[17]:.4f} deg")

    except Exception as e:
        import traceback
        print(f"  ✗ Preprocessing failed: {e}")
        traceback.print_exc()


def compare_with_vad_agent():
    """Direct comparison of RL agent preprocessing with expected VAD format."""
    print("\n" + "=" * 60)
    print("Direct Comparison: RL Agent vs Expected VAD Format")
    print("=" * 60)

    # Import RL agent
    from rl.vad_sac_agent_v2 import VADSACAgentV2
    from rl.vad_sac_config import VADSACConfig

    config = VADSACConfig()
    config.vad_checkpoint_path = '/home/tmp2/vad_b2d_base.pth'
    config.vad_config_path = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    print("\nInitializing RL Agent...")
    agent = VADSACAgentV2(config)
    print("  ✓ RL Agent initialized")

    # Create test observation
    obs = create_mock_observation()

    # Test preprocessing
    print("\nTesting RL Agent preprocessing...")
    with torch.no_grad():
        processed = agent.preprocess_observation(obs)

    img_metas = processed['img_metas']
    if isinstance(img_metas, list):
        img_metas = img_metas[0]

    # Expected values based on mock data
    expected = {
        'position': [100.0, -200.0, 0.5],  # y should be negated
        'speed': 5.0,
        'yaw_deg': 45.0,
        'ego_fut_cmd': [0, 0, 1, 0, 0, 0],  # STRAIGHT
    }

    print("\n" + "-" * 60)
    print("Validation Results")
    print("-" * 60)

    errors = []

    # Validate can_bus
    can_bus = np.array(img_metas['can_bus'])

    # Check position (y should be negated)
    actual_pos = can_bus[:3]
    expected_pos = np.array(expected['position'])
    pos_diff = np.linalg.norm(actual_pos - expected_pos)
    print(f"\n1. Position (can_bus[0:3]):")
    print(f"   Expected: {expected_pos}")
    print(f"   Actual:   {actual_pos}")
    print(f"   Diff:     {pos_diff:.6f} {'✓' if pos_diff < 0.001 else '✗'}")
    if pos_diff > 0.001:
        errors.append(f"Position mismatch: {pos_diff:.6f}")

    # Check speed
    actual_speed = can_bus[7]
    expected_speed = expected['speed']
    speed_diff = abs(actual_speed - expected_speed)
    print(f"\n2. Speed (can_bus[7]):")
    print(f"   Expected: {expected_speed}")
    print(f"   Actual:   {actual_speed}")
    print(f"   Diff:     {speed_diff:.6f} {'✓' if speed_diff < 0.001 else '✗'}")
    if speed_diff > 0.001:
        errors.append(f"Speed mismatch: {speed_diff:.6f}")

    # Check theta
    actual_yaw = can_bus[17]
    expected_yaw = expected['yaw_deg']
    yaw_diff = abs(actual_yaw - expected_yaw)
    print(f"\n3. Yaw (can_bus[17]):")
    print(f"   Expected: {expected_yaw}")
    print(f"   Actual:   {actual_yaw}")
    print(f"   Diff:     {yaw_diff:.6f} {'✓' if yaw_diff < 0.001 else '✗'}")
    if yaw_diff > 0.001:
        errors.append(f"Yaw mismatch: {yaw_diff:.6f}")

    # Check ego_fut_cmd
    actual_cmd = np.array(img_metas.get('ego_fut_cmd', []))
    expected_cmd = np.array(expected['ego_fut_cmd'])
    cmd_diff = np.linalg.norm(actual_cmd - expected_cmd)
    print(f"\n4. ego_fut_cmd:")
    print(f"   Expected: {expected_cmd}")
    print(f"   Actual:   {actual_cmd}")
    print(f"   Diff:     {cmd_diff:.6f} {'✓' if cmd_diff < 0.001 else '✗'}")
    if cmd_diff > 0.001:
        errors.append(f"ego_fut_cmd mismatch: {cmd_diff:.6f}")

    # Check l2g_r_mat is present and valid
    l2g_r = np.array(img_metas.get('l2g_r_mat', []))
    print(f"\n5. l2g_r_mat:")
    print(f"   Shape: {l2g_r.shape}")
    print(f"   Present: {'✓' if l2g_r.size > 0 else '✗'}")
    if l2g_r.size == 0:
        errors.append("l2g_r_mat missing")

    # Check l2g_t is present and valid
    l2g_t = np.array(img_metas.get('l2g_t', []))
    print(f"\n6. l2g_t:")
    print(f"   Shape: {l2g_t.shape}")
    print(f"   Present: {'✓' if l2g_t.size > 0 else '✗'}")
    if l2g_t.size == 0:
        errors.append("l2g_t missing")

    # Check lidar2img uses real calibration (not identity)
    l2i = np.array(img_metas.get('lidar2img', []))
    is_identity = np.allclose(l2i, np.eye(4))
    print(f"\n7. lidar2img:")
    print(f"   Shape: {l2i.shape}")
    print(f"   Uses real calibration: {'✓' if not is_identity else '✗ (using identity)'}")
    if is_identity:
        errors.append("lidar2img using identity matrices")

    # Summary
    print("\n" + "=" * 60)
    if errors:
        print(f"VALIDATION FAILED: {len(errors)} errors")
        for e in errors:
            print(f"  - {e}")
    else:
        print("VALIDATION PASSED: All checks successful!")
    print("=" * 60)

    return len(errors) == 0


def compare_captured_data():
    """Compare captured data from both agents."""
    print("=" * 60)
    print("Comparing Captured Data")
    print("=" * 60)

    # Try to find captured data
    vad_dir = Path('./agent_comparison/vad_agent')
    rl_dir = Path('./agent_comparison/rl_agent')

    if not vad_dir.exists() or not rl_dir.exists():
        print("No captured data found. Run evaluation first to generate comparison data.")
        print(f"Expected directories:")
        print(f"  VAD: {vad_dir}")
        print(f"  RL:  {rl_dir}")
        return compare_with_vad_agent()

    vad_files = sorted(vad_dir.glob('step_*.json'))
    rl_files = sorted(rl_dir.glob('step_*.json'))

    print(f"Found {len(vad_files)} VAD agent captures")
    print(f"Found {len(rl_files)} RL agent captures")

    for vad_file, rl_file in zip(vad_files[:10], rl_files[:10]):  # Compare first 10
        with open(vad_file) as f:
            vad_data = json.load(f)
        with open(rl_file) as f:
            rl_data = json.load(f)

        print(f"\n{'='*60}")
        print(f"Step {vad_data['step']} Comparison")
        print(f"{'='*60}")

        # Compare can_bus
        vad_can_bus = np.array(vad_data['can_bus'])
        rl_can_bus = np.array(rl_data['can_bus'])

        can_bus_diff = np.abs(vad_can_bus - rl_can_bus)
        print(f"\ncan_bus differences:")
        print(f"  Max absolute diff: {can_bus_diff.max():.6f}")
        print(f"  Position diff (0:3): {np.linalg.norm(can_bus_diff[:3]):.6f}")
        print(f"  Rotation diff (3:7): {np.linalg.norm(can_bus_diff[3:7]):.6f}")
        print(f"  Speed diff (7): {can_bus_diff[7]:.6f}")

        # Compare lidar2img
        vad_l2i = np.array(vad_data['lidar2img'])
        rl_l2i = np.array(rl_data['lidar2img'])

        l2i_diff = np.abs(vad_l2i - rl_l2i)
        print(f"\nlidar2img differences:")
        print(f"  Max absolute diff: {l2i_diff.max():.6f}")
        print(f"  Mean absolute diff: {l2i_diff.mean():.6f}")

        # Flag significant differences
        if can_bus_diff.max() > 0.1:
            print(f"\n  ⚠️  WARNING: Large can_bus difference detected!")
            print(f"     Max diff indices: {np.where(can_bus_diff > 0.1)}")

        if l2i_diff.max() > 0.1:
            print(f"\n  ⚠️  WARNING: Large lidar2img difference detected!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture-data', action='store_true', help='Setup data capture in VAD agent')
    parser.add_argument('--compare-captures', action='store_true', help='Compare captured data')
    parser.add_argument('--dry-run', action='store_true', help='Dry run comparison without CARLA')
    args = parser.parse_args()

    if args.capture_data:
        capture_vad_agent_data()
    elif args.compare_captures:
        compare_captured_data()
    elif args.dry_run:
        compare_agents_dry_run()
    else:
        print("Usage:")
        print("  python verify_agent_consistency.py --dry-run")
        print("  python verify_agent_consistency.py --capture-data")
        print("  python verify_agent_consistency.py --compare-captures")


if __name__ == '__main__':
    main()
