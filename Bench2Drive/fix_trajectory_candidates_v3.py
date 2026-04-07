"""
Fix Trajectory Candidates Coordinate System v3
===============================================

Based on visualization test:
- Original (x=forward, y=right) -> trajectory goes RIGHT in BEV
- Swap X/Y (x=right, y=forward) -> trajectory goes UP in BEV (CORRECT!)

So we need to swap X/Y to match VAD's expected coordinate system.
"""

import numpy as np
from pathlib import Path

def fix_trajectory_coordinates(input_path, output_path):
    """Swap x and y coordinates in trajectory candidates."""
    trajectories = np.load(input_path)
    print(f"Loaded trajectories: {trajectories.shape}")
    print(f"  X (forward) range: [{trajectories[:, :, 0].min():.2f}, {trajectories[:, :, 0].max():.2f}]")
    print(f"  Y (right) range: [{trajectories[:, :, 1].min():.2f}, {trajectories[:, :, 1].max():.2f}]")

    # Swap x and y: [forward, right] -> [right, forward]
    # This makes trajectory go UP in BEV visualization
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
