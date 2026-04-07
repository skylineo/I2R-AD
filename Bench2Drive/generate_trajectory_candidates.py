"""
Generate Trajectory Candidates for VAD-RL
=========================================

Generates 4096 diverse trajectory candidates covering various driving maneuvers:
- Straight (constant speed, accelerate, decelerate)
- Left/Right turns (various radii)
- Left/Right lane changes
- Left/Right U-turns
- Stop/decelerate to stop
- Combinations

Trajectory format: [4096, 6, 2] where:
- 4096: number of trajectory modes
- 6: timesteps (3s at 0.5s intervals, matching VAD config)
- 2: (x, y) coordinates in meters

Usage:
    python generate_trajectory_candidates.py --output ./trajectory_candidates_4096.npy
"""

import argparse
import numpy as np
from pathlib import Path


def generate_straight_trajectories(num_speeds=20, num_durations=5):
    """
    Generate straight line trajectories with various speeds and accelerations.

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5  # 0, 0.5, 1.0, ..., 2.5 seconds (3s total)

    # Constant speed straight
    speeds = np.linspace(0, 15, num_speeds)  # 0 to 15 m/s
    for speed in speeds:
        x = speed * timesteps
        y = np.zeros_like(x)
        trajectories.append(np.stack([x, y], axis=-1))

    # Accelerating straight
    accs = np.linspace(0.5, 3.0, 10)  # 0.5 to 3.0 m/s^2
    initial_speeds = np.linspace(2, 10, 5)
    for v0 in initial_speeds:
        for acc in accs:
            x = v0 * timesteps + 0.5 * acc * timesteps**2
            y = np.zeros_like(x)
            trajectories.append(np.stack([x, y], axis=-1))

    # Decelerating straight
    decs = np.linspace(-3.0, -0.5, 10)  # -3.0 to -0.5 m/s^2
    initial_speeds = np.linspace(5, 15, 5)
    for v0 in initial_speeds:
        for dec in decs:
            x = v0 * timesteps + 0.5 * dec * timesteps**2
            x = np.maximum(x, 0)  # Don't go backward
            y = np.zeros_like(x)
            trajectories.append(np.stack([x, y], axis=-1))

    # Stop (decelerate to zero)
    for v0 in np.linspace(5, 15, 10):
        # Decelerate to stop
        dec = -v0 / 3.0  # Stop within 3 seconds
        x = v0 * timesteps + 0.5 * dec * timesteps**2
        x = np.maximum.accumulate(np.maximum(x, 0))  # Monotonic, non-negative
        y = np.zeros_like(x)
        trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_turn_trajectories(num_radii=15, num_speeds=8):
    """
    Generate left and right turn trajectories with various radii and speeds.

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    # Turn radii from tight to wide
    radii = np.linspace(5, 50, num_radii)  # 5m to 50m radius

    for radius in radii:
        # Left turns
        for direction in [1, -1]:  # 1 = left, -1 = right
            # Different turn angles (90 degree, 45 degree, etc.)
            for max_angle in [np.pi/4, np.pi/3, np.pi/2, 2*np.pi/3]:
                # Different speeds through turn
                speeds = np.linspace(3, min(12, np.sqrt(radius * 3.0)), num_speeds)
                for speed in speeds:
                    # Angular velocity
                    omega = speed / radius * direction

                    # Generate arc starting from origin
                    angles = omega * timesteps
                    angles = np.clip(angles, -max_angle, max_angle)

                    # Standard arc equations - vehicle starts at origin heading +x
                    x = radius * np.sin(angles)
                    y = radius * (1 - np.cos(angles)) * direction

                    # Ensure first point is exactly [0, 0]
                    x[0] = 0.0
                    y[0] = 0.0

                    trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_lane_change_trajectories():
    """
    Generate lane change trajectories (left and right).

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    lane_width = 3.5  # Standard lane width in meters

    # Different longitudinal distances for lane change
    long_dists = np.linspace(20, 80, 15)  # 20m to 80m

    for long_dist in long_dists:
        for direction in [1, -1]:  # 1 = left, -1 = right
            # Different speeds
            for speed in np.linspace(5, 15, 10):
                # S-curve for smooth lane change
                # Use sinusoidal lateral motion
                progress = timesteps / (long_dist / speed)
                progress = np.clip(progress, 0, 1)

                x = speed * timesteps
                # Smooth S-curve: integrate cosine for smooth velocity
                y = direction * lane_width * 0.5 * (1 - np.cos(np.pi * progress))

                trajectories.append(np.stack([x, y], axis=-1))

    # Faster lane changes (more aggressive)
    for long_dist in np.linspace(15, 40, 10):
        for direction in [1, -1]:
            for speed in np.linspace(8, 18, 8):
                progress = timesteps / (long_dist / speed)
                progress = np.clip(progress, 0, 1)
                x = speed * timesteps
                y = direction * lane_width * 0.5 * (1 - np.cos(np.pi * progress))
                trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_uturn_trajectories():
    """
    Generate U-turn trajectories.

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    # Different U-turn radii
    radii = np.linspace(6, 15, 10)

    for radius in radii:
        for direction in [1, -1]:  # 1 = left U-turn, -1 = right U-turn
            # Different speeds
            max_speed = np.sqrt(radius * 3.5)  # Comfort limit
            speeds = np.linspace(2, max(3, max_speed - 1), 5)

            for speed in speeds:
                omega = speed / radius * direction

                # Full or partial U-turn
                for max_angle in [np.pi * 0.8, np.pi * 0.9, np.pi, np.pi * 1.1]:
                    angles = omega * timesteps
                    angles = np.clip(angles, -max_angle, max_angle)

                    # FIX: Ensure trajectory starts at origin (t=0 -> [0,0])
                    # U-turn starts going in -x direction (forward is +x in ego frame)
                    # At t=0, vehicle is at origin, heading +x
                    # For a U-turn, we need to generate arc starting from origin
                    x = radius * np.sin(angles)
                    y = radius * (1 - np.cos(angles)) * direction

                    # Ensure first point is exactly [0, 0]
                    x[0] = 0.0
                    y[0] = 0.0

                    trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_decelerate_turn_trajectories():
    """
    Generate trajectories that decelerate while turning (approaching intersection).

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5
    dt = 0.5

    radii = np.linspace(8, 30, 10)

    for radius in radii:
        for direction in [1, -1]:
            # Decelerate through turn
            for initial_speed in np.linspace(8, 15, 5):
                for dec in np.linspace(-1.5, -0.5, 5):
                    speeds = initial_speed + dec * timesteps
                    speeds = np.maximum(speeds, 2)  # Minimum speed

                    # Integrate to get positions - FIX: use proper integration starting from 0
                    # delta_angle = speed * dt / radius
                    delta_angles = speeds * dt / radius
                    angles = np.cumsum(delta_angles) * direction
                    # Insert 0 at beginning for first point
                    angles = np.insert(angles[:-1], 0, 0)
                    angles = np.clip(angles, -np.pi/2, np.pi/2)

                    x = radius * np.sin(angles)
                    y = radius * (1 - np.cos(angles)) * direction

                    # Ensure first point is exactly [0, 0]
                    x[0] = 0.0
                    y[0] = 0.0

                    trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_stop_and_go_trajectories():
    """
    Generate stop-and-go trajectories (traffic light, stop sign).

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    # Stop at various distances
    stop_dists = np.linspace(10, 50, 15)

    for stop_dist in stop_dists:
        for initial_speed in np.linspace(5, 15, 8):
            # Decelerate to stop
            dec = -initial_speed**2 / (2 * stop_dist) if stop_dist > 0 else -2.0

            x = initial_speed * timesteps + 0.5 * dec * timesteps**2
            x = np.maximum.accumulate(np.maximum(x, 0))

            # Stay stopped after reaching stop point
            stop_time = -initial_speed / dec if dec < 0 else 3.0
            stopped_mask = timesteps > stop_time
            if np.any(stopped_mask):
                x[stopped_mask] = x[np.argmax(stopped_mask) - 1] if np.argmax(stopped_mask) > 0 else 0

            y = np.zeros_like(x)
            trajectories.append(np.stack([x, y], axis=-1))

    # Stop and then go (traffic light change)
    for stop_dist in np.linspace(15, 40, 10):
        for initial_speed in np.linspace(8, 15, 5):
            dec = -initial_speed**2 / (2 * stop_dist) if stop_dist > 0 else -2.0
            stop_time = -initial_speed / dec if dec < 0 else 2.0

            x = np.zeros_like(timesteps)
            for i, t in enumerate(timesteps):
                if t < stop_time:
                    x[i] = initial_speed * t + 0.5 * dec * t**2
                else:
                    # Accelerate from stop
                    t_after = t - stop_time - 1.0  # Wait 1 second
                    if t_after > 0:
                        x[i] = stop_dist + 0.5 * 2.0 * t_after**2
                    else:
                        x[i] = stop_dist

            x = np.maximum.accumulate(np.maximum(x, 0))
            y = np.zeros_like(x)
            trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_curved_trajectories():
    """
    Generate various curved trajectories (slight curves, S-curves).

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    # Slight curves (highway curves)
    for curvature in np.linspace(0.001, 0.05, 15):  # Curvature (1/radius)
        for speed in np.linspace(10, 20, 10):
            for direction in [1, -1]:
                x = speed * timesteps
                y = direction * curvature * (speed * timesteps)**2 / 2
                trajectories.append(np.stack([x, y], axis=-1))

    # S-curves
    for amplitude in np.linspace(1, 4, 8):
        for frequency in np.linspace(0.1, 0.4, 8):
            for speed in np.linspace(8, 15, 8):
                x = speed * timesteps
                y = amplitude * np.sin(frequency * x)
                trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_emergency_trajectories():
    """
    Generate emergency maneuvers (hard brake, evasive steering).

    Returns:
        trajectories: [N, 6, 2] array of (x, y) positions
    """
    trajectories = []
    timesteps = np.arange(6) * 0.5

    # Hard braking
    for initial_speed in np.linspace(10, 25, 15):
        for dec in np.linspace(-8, -4, 10):
            x = initial_speed * timesteps + 0.5 * dec * timesteps**2
            x = np.maximum.accumulate(np.maximum(x, 0))
            y = np.zeros_like(x)
            trajectories.append(np.stack([x, y], axis=-1))

    # Evasive steering (sudden lane change)
    lane_width = 3.5
    for initial_speed in np.linspace(10, 20, 10):
        for direction in [1, -1]:
            # Rapid lateral movement
            progress = timesteps / 2.0  # Complete in 2 seconds
            progress = np.clip(progress, 0, 1)
            x = initial_speed * timesteps
            # Faster transition than normal lane change
            y = direction * lane_width * (3*progress**2 - 2*progress**3)
            trajectories.append(np.stack([x, y], axis=-1))

    return np.array(trajectories)


def generate_all_trajectories(target_count=4096):
    """
    Generate all trajectory candidates and sample to target count.

    Args:
        target_count: Desired number of trajectories (4096)

    Returns:
        trajectories: [target_count, 6, 2] array
    """
    all_trajectories = []

    print("Generating straight trajectories...")
    all_trajectories.extend(generate_straight_trajectories())

    print("Generating turn trajectories...")
    all_trajectories.extend(generate_turn_trajectories())

    print("Generating lane change trajectories...")
    all_trajectories.extend(generate_lane_change_trajectories())

    print("Generating U-turn trajectories...")
    all_trajectories.extend(generate_uturn_trajectories())

    print("Generating decelerate-turn trajectories...")
    all_trajectories.extend(generate_decelerate_turn_trajectories())

    print("Generating stop-and-go trajectories...")
    all_trajectories.extend(generate_stop_and_go_trajectories())

    print("Generating curved trajectories...")
    all_trajectories.extend(generate_curved_trajectories())

    print("Generating emergency trajectories...")
    all_trajectories.extend(generate_emergency_trajectories())

    # Convert to numpy array
    all_trajectories = np.array(all_trajectories)
    print(f"Generated {len(all_trajectories)} total trajectories")

    # Ensure all trajectories start at [0, 0]
    all_trajectories[:, 0, :] = 0.0

    # Sample or pad to target count
    if len(all_trajectories) >= target_count:
        # Randomly sample
        indices = np.random.choice(len(all_trajectories), target_count, replace=False)
        trajectories = all_trajectories[indices]
    else:
        # Pad with random variations
        trajectories = all_trajectories
        while len(trajectories) < target_count:
            # Add noise to existing trajectories
            idx = np.random.choice(len(all_trajectories))
            noisy = all_trajectories[idx].copy()
            # Add noise to all points EXCEPT the first one
            noisy[1:] += np.random.randn(5, 2) * 0.5
            trajectories = np.vstack([trajectories, noisy[np.newaxis]])
        trajectories = trajectories[:target_count]

    # Final verification: force all first points to [0, 0]
    trajectories[:, 0, :] = 0.0

    return trajectories


def visualize_trajectories(trajectories, num_samples=100):
    """
    Visualize a sample of trajectories.

    Args:
        trajectories: [N, 12, 2] array
        num_samples: Number of trajectories to plot
    """
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # Sample trajectories
        indices = np.random.choice(len(trajectories), min(num_samples, len(trajectories)), replace=False)

        # Plot 1: X-Y trajectory
        ax = axes[0, 0]
        for idx in indices[:50]:
            traj = trajectories[idx]
            ax.plot(traj[:, 0], traj[:, 1], alpha=0.3, linewidth=0.5)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Trajectory Sample (X-Y)')
        ax.grid(True)
        ax.axis('equal')

        # Plot 2: X position over time
        ax = axes[0, 1]
        timesteps = np.arange(6) * 0.5
        for idx in indices[:30]:
            traj = trajectories[idx]
            ax.plot(timesteps, traj[:, 0], alpha=0.3)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('X position (m)')
        ax.set_title('X Position vs Time')
        ax.grid(True)

        # Plot 3: Y position over time
        ax = axes[1, 0]
        for idx in indices[:30]:
            traj = trajectories[idx]
            ax.plot(timesteps, traj[:, 1], alpha=0.3)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Y position (m)')
        ax.set_title('Y Position vs Time')
        ax.grid(True)

        # Plot 4: Distribution of final positions
        ax = axes[1, 1]
        final_positions = trajectories[:, -1, :]
        ax.scatter(final_positions[:, 0], final_positions[:, 1], alpha=0.3, s=1)
        ax.set_xlabel('Final X (m)')
        ax.set_ylabel('Final Y (m)')
        ax.set_title('Distribution of Final Positions')
        ax.grid(True)
        ax.axis('equal')

        plt.tight_layout()
        plt.savefig('trajectory_candidates_visualization.png', dpi=150)
        print("Visualization saved to trajectory_candidates_visualization.png")
        plt.close()

    except ImportError:
        print("matplotlib not available, skipping visualization")


def analyze_trajectories(trajectories):
    """Print statistics about generated trajectories."""
    print("\nTrajectory Statistics:")
    print(f"  Count: {len(trajectories)}")
    print(f"  Shape: {trajectories.shape}")
    print(f"  X range: [{trajectories[:, :, 0].min():.2f}, {trajectories[:, :, 0].max():.2f}]")
    print(f"  Y range: [{trajectories[:, :, 1].min():.2f}, {trajectories[:, :, 1].max():.2f}]")

    # Final positions
    final_pos = trajectories[:, -1, :]
    print(f"\nFinal Position Statistics:")
    print(f"  X: mean={final_pos[:, 0].mean():.2f}, std={final_pos[:, 0].std():.2f}")
    print(f"  Y: mean={final_pos[:, 1].mean():.2f}, std={final_pos[:, 1].std():.2f}")

    # Compute velocities
    dt = 0.5
    velocities = np.diff(trajectories, axis=1) / dt
    speeds = np.sqrt(velocities[:, :, 0]**2 + velocities[:, :, 1]**2)
    print(f"\nSpeed Statistics:")
    print(f"  Min: {speeds.min():.2f} m/s")
    print(f"  Max: {speeds.max():.2f} m/s")
    print(f"  Mean: {speeds.mean():.2f} m/s")


def main():
    parser = argparse.ArgumentParser(description='Generate trajectory candidates')
    parser.add_argument('--output', default='./trajectory_candidates_4096.npy',
                        help='Output file path')
    parser.add_argument('--num-trajectories', type=int, default=4096,
                        help='Number of trajectories to generate')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    np.random.seed(args.seed)

    print(f"Generating {args.num_trajectories} trajectory candidates...")
    print(f"Trajectory format: [{args.num_trajectories}, 6, 2] (3s at 0.5s intervals)")
    print()

    trajectories = generate_all_trajectories(target_count=args.num_trajectories)

    analyze_trajectories(trajectories)

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, trajectories)
    print(f"\nSaved to: {output_path}")

    # Also save a smaller training set (256)
    train_indices = np.random.choice(len(trajectories), 256, replace=False)
    train_trajectories = trajectories[train_indices]
    train_path = output_path.parent / 'trajectory_candidates_256.npy'
    np.save(train_path, train_trajectories)
    print(f"Saved training set (256) to: {train_path}")

    if args.visualize:
        print("\nGenerating visualization...")
        visualize_trajectories(trajectories)

    print("\nDone!")


if __name__ == '__main__':
    main()
