"""
Fix Trajectory Candidates Coordinate System
============================================

The original trajectory_candidates_4096.npy was generated using vehicle coordinate
system (x=forward, y=right), but VAD/nuScenes uses lidar coordinate system
(x=right, y=forward).

This script swaps x and y coordinates to match VAD's expected input.
"""

import numpy as np
from pathlib import Path

def fix_trajectory_coordinates(input_path, output_path):
    """Swap x and y coordinates in trajectory candidates."""
    trajectories = np.load(input_path)
    print(f"Loaded trajectories: {trajectories.shape}")
    print(f"  X range: [{trajectories[:, :, 0].min():.2f}, {trajectories[:, :, 0].max():.2f}]")
    print(f"  Y range: [{trajectories[:, :, 1].min():.2f}, {trajectories[:, :, 1].max():.2f}]")

    # Swap x and y: [x, y] -> [y, x]
    # This converts from (forward, right) to (right, forward)
    fixed = trajectories.copy()
    fixed[:, :, 0] = trajectories[:, :, 1]  # new x = old y (right)
    fixed[:, :, 1] = trajectories[:, :, 0]  # new y = old x (forward)

    print(f"\nFixed trajectories:")
    print(f"  X range: [{fixed[:, :, 0].min():.2f}, {fixed[:, :, 0].max():.2f}]")
    print(f"  Y range: [{fixed[:, :, 1].min():.2f}, {fixed[:, :, 1].max():.2f}]")

    # Save
    np.save(output_path, fixed)
    print(f"\nSaved fixed trajectories to: {output_path}")

    return fixed


if __name__ == '__main__':
    input_file = '/home/tmp2/Bench2Drive/leaderboard/rl/trajectory_candidates_4096.npy'
    output_file = '/home/tmp2/Bench2Drive/leaderboard/rl/trajectory_candidates_4096_fixed.npy'

    fix_trajectory_coordinates(input_file, output_file)

    # Also fix the 256 version if it exists
    input_file_256 = '/home/tmp2/Bench2Drive/leaderboard/rl/trajectory_candidates_256.npy'
    if Path(input_file_256).exists():
        output_file_256 = '/home/tmp2/Bench2Drive/leaderboard/rl/trajectory_candidates_256_fixed.npy'
        fix_trajectory_coordinates(input_file_256, output_file_256)
