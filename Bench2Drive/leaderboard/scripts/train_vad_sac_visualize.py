#!/usr/bin/env python3
"""
VAD-SAC Training Script with Visualization for First 100 Steps
===============================================================

Train SAC agent with VAD-based perception and save visualization for first 100 steps.

Usage:
    python train_vad_sac_visualize.py --save-vis-path /tmp/vad_sac_vis
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image
from scipy.interpolate import splprep, splev

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'leaderboard'))
sys.path.insert(0, str(_PROJECT_ROOT / 'scenario_runner'))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

# Add CARLA paths
_CARLA_ROOT = Path('/home/tmp2/carla')
_CARLA_EGG = _CARLA_ROOT / 'PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg'
if _CARLA_EGG.exists():
    sys.path.insert(0, str(_CARLA_EGG))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI/carla'))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI'))

from rl.env import Bench2DriveSACEnv, RLEnvConfig
from rl.replay import ReplayBuffer
from rl.vad_sac_agent_v2 import VADSACAgentV2 as VADSACAgent
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo' / 'team_code'))
from pid_controller import PIDController

from rl.vad_sac_config import VADSACConfig, VADEnvConfig
from rl.obs_builder import ObservationConfig
from rl.reward import RewardConfig
from rl.sim_backend import SimulationConfig
from rl.step_manager import StepManagerConfig


class Visualizer:
    """Visualization helper for training."""

    def __init__(self, save_path: str, max_steps: int = 100):
        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (self.save_path / 'rgb_front').mkdir(exist_ok=True)
        (self.save_path / 'bev').mkdir(exist_ok=True)
        (self.save_path / 'meta').mkdir(exist_ok=True)

        self.max_steps = max_steps
        self.step_count = 0

        # BEV transformation matrix (from vad_b2d_agent_visualize.py)
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0],
                                       [0.0, 548.993771650447, 256.0, 0],
                                       [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 50.0],
            [0.0, 0.0, 0.0, 1.0]
        ])

        # Camera front lidar2img (simplified)
        self.lidar2img_front = np.array([
            [1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -9.52000000e+02],
            [0.00000000e+00, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
            [0.00000000e+00, 1.00000000e+00, 0.00000000e+00, -1.19000000e+00],
            [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
        ])

    def should_save(self, step: int) -> bool:
        """Check if we should save visualization for this step."""
        return step <= self.max_steps

    def draw_traj_on_image(self, img: np.ndarray, trajectory: np.ndarray,
                           lidar2img: np.ndarray, canvas_size: tuple = (900, 1600),
                           thickness: int = 3, hue_start: int = 120, hue_end: int = 80) -> np.ndarray:
        """Draw trajectory on image with color gradient."""
        img = img.copy()

        # Trajectory points: add height offset
        pts_4d = np.stack([
            trajectory[:, 0],
            trajectory[:, 1],
            np.ones((trajectory.shape[0])) * (-1.84),  # vehicle height offset
            np.ones((trajectory.shape[0]))
        ])

        # Project to 2D
        pts_2d = ((lidar2img @ pts_4d).T)
        pts_2d[:, 0] /= pts_2d[:, 2]
        pts_2d[:, 1] /= pts_2d[:, 2]

        # Check bounds
        mask = ((pts_2d[:, 0] > 0) & (pts_2d[:, 0] < canvas_size[1]) &
                (pts_2d[:, 1] > 0) & (pts_2d[:, 1] < canvas_size[0]))
        if not mask.any():
            return img

        pts_2d = pts_2d[mask, 0:2]

        # Add ego position at start
        pts_2d = np.concatenate([np.array([[800, 900]]), pts_2d], axis=0)

        # Smooth trajectory
        try:
            tck, u = splprep([pts_2d[:, 0], pts_2d[:, 1]], s=0)
        except:
            return img

        unew = np.linspace(0, 1, 100)
        smoothed_pts = np.stack(splev(unew, tck)).astype(int).T

        # Draw with color gradient
        num_points = len(smoothed_pts)
        for i in range(num_points - 1):
            hue = hue_start + (hue_end - hue_start) * (i / num_points)
            hsv_color = np.array([hue, 255, 255], dtype=np.uint8)
            rgb_color = cv2.cvtColor(hsv_color[np.newaxis, np.newaxis, :],
                                     cv2.COLOR_HSV2RGB).reshape(-1)
            rgb_color_tuple = (int(rgb_color[0]), int(rgb_color[1]), int(rgb_color[2]))
            cv2.line(img,
                     (smoothed_pts[i, 0], smoothed_pts[i, 1]),
                     (smoothed_pts[i + 1, 0], smoothed_pts[i + 1, 1]),
                     color=rgb_color_tuple, thickness=thickness)

        return img

    def draw_traj_bev(self, img: np.ndarray, trajectory: np.ndarray,
                      canvas_size: tuple = (512, 512), thickness: int = 3,
                      hue_start: int = 120, hue_end: int = 80) -> np.ndarray:
        """Draw trajectory on BEV image."""
        img = img.copy()

        # Add ego position at origin
        line = np.concatenate([np.zeros((1, 2)), trajectory], axis=0)

        # Transform to BEV coordinates
        # Note: CARLA X=forward, Y=left. BEV image needs rotation.
        # Swap X and Y, and negate Y to match BEV camera orientation
        pts_4d = np.stack([
            -line[:, 1],  # CARLA Y (left) -> Image X (with negation for orientation)
            line[:, 0],   # CARLA X (forward) -> Image Y
            np.zeros((line.shape[0])),
            np.ones((line.shape[0]))
        ])
        pts_2d = (self.coor2topdown @ pts_4d).T
        pts_2d[:, 0] /= pts_2d[:, 2]
        pts_2d[:, 1] /= pts_2d[:, 2]

        # Check bounds
        mask = ((pts_2d[:, 0] > 0) & (pts_2d[:, 0] < canvas_size[1]) &
                (pts_2d[:, 1] > 0) & (pts_2d[:, 1] < canvas_size[0]))
        if not mask.any():
            return img

        pts_2d = pts_2d[mask, 0:2]

        # Smooth trajectory
        try:
            tck, u = splprep([pts_2d[:, 0], pts_2d[:, 1]], s=0)
        except:
            return img

        unew = np.linspace(0, 1, 100)
        smoothed_pts = np.stack(splev(unew, tck)).astype(int).T

        # Draw with color gradient
        num_points = len(smoothed_pts)
        for i in range(num_points - 1):
            hue = hue_start + (hue_end - hue_start) * (i / num_points)
            hsv_color = np.array([hue, 255, 255], dtype=np.uint8)
            rgb_color = cv2.cvtColor(hsv_color[np.newaxis, np.newaxis, :],
                                     cv2.COLOR_HSV2RGB).reshape(-1)
            rgb_color_tuple = (int(rgb_color[0]), int(rgb_color[1]), int(rgb_color[2]))
            if (0 < smoothed_pts[i, 0] < canvas_size[1] and
                0 < smoothed_pts[i, 1] < canvas_size[0]):
                cv2.line(img,
                         (smoothed_pts[i, 0], smoothed_pts[i, 1]),
                         (smoothed_pts[i + 1, 0], smoothed_pts[i + 1, 1]),
                         color=rgb_color_tuple, thickness=thickness)

        return img

    def save_step(self, step: int, observation: dict, trajectory: np.ndarray,
                  action: np.ndarray, reward: float, info: dict):
        """Save visualization for a training step."""
        if not self.should_save(step):
            return

        # Get front camera image from 'rgb' observation [6, H, W, 3]
        # Camera order: front, front_right, front_left, rear, rear_right, rear_left
        if 'rgb' in observation:
            rgb = observation['rgb']
            if rgb is not None and len(rgb.shape) == 4:
                # Extract front camera (index 0)
                front_img = rgb[0]  # [H, W, 3]
                if front_img.shape[2] == 3:
                    # Ensure uint8
                    if front_img.dtype != np.uint8:
                        front_img = (front_img * 255).astype(np.uint8) if front_img.max() <= 1.0 else front_img.astype(np.uint8)

                    # Draw trajectory
                    front_with_traj = self.draw_traj_on_image(
                        front_img, trajectory, self.lidar2img_front
                    )
                    Image.fromarray(front_with_traj).save(
                        self.save_path / 'rgb_front' / f'{step:04d}.png'
                    )

        # Get BEV camera image
        if 'bev' in observation:
            bev_img = observation['bev']
            if bev_img is not None:
                # Ensure RGB format
                if len(bev_img.shape) == 3 and bev_img.shape[2] == 3:
                    if bev_img.dtype != np.uint8:
                        bev_img = (bev_img * 255).astype(np.uint8) if bev_img.max() <= 1.0 else bev_img.astype(np.uint8)

                    # Draw trajectory on real BEV image
                    bev_with_traj = self.draw_traj_bev(bev_img, trajectory)
                    Image.fromarray(bev_with_traj).save(
                        self.save_path / 'bev' / f'{step:04d}.png'
                    )
        else:
            # Fallback: Create BEV visualization from trajectory only
            bev_canvas = np.ones((512, 512, 3), dtype=np.uint8) * 255
            for i in range(0, 512, 50):
                cv2.line(bev_canvas, (i, 0), (i, 512), (200, 200, 200), 1)
                cv2.line(bev_canvas, (0, i), (512, i), (200, 200, 200), 1)
            cv2.circle(bev_canvas, (256, 256), 8, (0, 0, 255), -1)
            bev_with_traj = self.draw_traj_bev(bev_canvas, trajectory)
            Image.fromarray(bev_with_traj).save(
                self.save_path / 'bev' / f'{step:04d}.png'
            )

        # Save metadata
        metadata = {
            'step': step,
            'trajectory': trajectory.tolist(),
            'action': action.tolist(),
            'steer': float(action[0]),
            'throttle': float(action[1]),
            'reward': float(reward),
            'speed': float(info.get('speed', 0)),
            'route_name': info.get('route_name', 'unknown'),
        }
        with open(self.save_path / 'meta' / f'{step:04d}.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        self.step_count += 1


def parse_args():
    parser = argparse.ArgumentParser(description='Train VAD-SAC with visualization')

    # Mode
    parser.add_argument('--quick', action='store_true', help='Quick test mode')
    parser.add_argument('--resume-from', default='', help='Resume from checkpoint')

    # Environment
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', default=30000, type=int)
    parser.add_argument('--traffic-manager-port', default=50000, type=int)

    # Training
    parser.add_argument('--max-train-steps', default=100, type=int)
    parser.add_argument('--batch-size', default=16, type=int)

    # VAD-specific
    parser.add_argument('--num-modes', default=4096, type=int)
    parser.add_argument('--vad-checkpoint', default='/home/tmp2/vad_b2d_base.pth')

    # Visualization
    parser.add_argument('--save-vis-path', default='/tmp/vad_sac_vis',
                        help='Path to save visualization')
    parser.add_argument('--vis-steps', default=100, type=int,
                        help='Number of steps to visualize')

    return parser.parse_args()


def make_env_config(args) -> RLEnvConfig:
    """Create environment configuration."""
    simulation = SimulationConfig(
        host=args.host,
        port=args.port,
        traffic_manager_port=args.traffic_manager_port,
        timeout=600.0,
        launch_server=False,
        carla_root=os.environ.get('CARLA_ROOT', ''),
    )

    observation = ObservationConfig(
        image_width=1600,
        image_height=900,
    )

    reward = RewardConfig()

    step_manager = StepManagerConfig(
        timeout=600.0,
        max_tick_count=4000,
    )

    return RLEnvConfig(
        routes=os.path.join(os.path.dirname(__file__), '..', 'data', 'bench2drive220.xml'),
        simulation=simulation,
        observation=observation,
        reward=reward,
        step_manager=step_manager,
        max_episode_steps=4000,
        random_routes=True,
    )


def make_vad_config(args) -> VADSACConfig:
    """Create VAD-SAC configuration."""
    config = VADSACConfig()
    config.max_train_steps = args.max_train_steps
    config.batch_size = args.batch_size
    config.num_modes = args.num_modes
    config.vad_checkpoint_path = args.vad_checkpoint
    config.learning_starts = 1000
    config.exploration_steps = 10000
    config.train_every_n_steps = 1000
    config.gradient_steps = 20
    return config


def train():
    args = parse_args()

    # Create configurations
    env_config = make_env_config(args)
    vad_config = make_vad_config(args)

    print('=' * 60)
    print('VAD-SAC Training with Visualization')
    print('=' * 60)
    print(f'Saving visualization to: {args.save_vis_path}')
    print(f'Will visualize first {args.vis_steps} steps')

    # Create visualizer
    visualizer = Visualizer(args.save_vis_path, max_steps=args.vis_steps)

    # Create environment
    print('Creating environment...')
    env = Bench2DriveSACEnv(env_config)

    # Create agent
    print('Creating VAD-SAC agent...')
    agent = VADSACAgent(vad_config)

    # Initialize environment
    observation, info = env.reset()

    # Initialize PID controller
    pid_controller = PIDController()

    # Load trajectory candidates for exploration
    traj_candidates_path = '/home/tmp2/Bench2Drive/leaderboard/rl/fps_sampled_4096_last_point_trajectories.npy'
    if os.path.exists(traj_candidates_path):
        traj_candidates = np.load(traj_candidates_path).astype(np.float32)
        print(f'Loaded {len(traj_candidates)} trajectory candidates')
    else:
        traj_candidates = None
        print('Warning: Trajectory candidates not found')

    # Training metrics
    episode_reward = 0.0
    episode_length = 0
    current_prev_bev = None

    print(f'Starting training for {args.max_train_steps} steps...')

    try:
        for step in range(1, args.max_train_steps + 1):
            # Select trajectory
            exploration_steps = vad_config.exploration_steps
            if step <= exploration_steps:
                epsilon = 1.0
            else:
                progress = min(1.0, (step - exploration_steps) /
                              (vad_config.max_train_steps - exploration_steps))
                epsilon = 0.2 - 0.15 * progress

            if np.random.random() < epsilon:
                # Random trajectory
                if traj_candidates is not None:
                    traj_idx = np.random.randint(0, len(traj_candidates))
                    trajectory = traj_candidates[traj_idx].astype(np.float32)
                else:
                    trajectory = np.zeros((vad_config.fut_ts, 2), dtype=np.float32)
                    trajectory[:, 0] = np.linspace(0, 5.0, vad_config.fut_ts)
                    trajectory += np.random.randn(vad_config.fut_ts, 2) * 0.5
                observation['scene_token'] = observation.get(
                    'scene_token',
                    info.get('scene_token', info.get('route_name', 'scene_0'))
                )
                new_prev_bev = agent.update_temporal_bev(observation)
            else:
                observation['scene_token'] = observation.get(
                    'scene_token',
                    info.get('scene_token', info.get('route_name', 'scene_0'))
                )
                trajectory, new_prev_bev = agent.act(observation, deterministic=False)

            # Clip trajectory
            trajectory = np.clip(trajectory, -30.0, 30.0)
            target = trajectory[1] if len(trajectory) > 1 else trajectory[0]
            target = np.clip(target, -30.0, 30.0)

            # Get speed
            speed = info.get('speed', 0.0)

            # Convert to control
            steer, throttle, brake, pid_metadata = pid_controller.control_pid(
                trajectory, np.array(speed), target
            )
            action = np.array([steer, -float(brake) if brake else throttle], dtype=np.float32)

            # Environment step
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Save visualization
            visualizer.save_step(step, observation, trajectory, action, reward, info)

            # Update state
            observation = next_observation
            current_prev_bev = new_prev_bev
            episode_reward += reward
            episode_length += 1

            # Episode end
            if done:
                print(f'[Episode] Step {step}: reward={episode_reward:.3f} '
                      f'length={episode_length} route={info.get("route_name")}')
                observation, info = env.reset()
                current_prev_bev = None
                agent.reset_temporal_state()
                episode_reward = 0.0
                episode_length = 0

            # Progress print
            if step % 10 == 0:
                print(f'Step {step}/{args.max_train_steps}')

        print('Training complete!')
        print(f'Visualization saved to: {args.save_vis_path}')

    except KeyboardInterrupt:
        print('Training interrupted')
    finally:
        env.close()


if __name__ == '__main__':
    train()
