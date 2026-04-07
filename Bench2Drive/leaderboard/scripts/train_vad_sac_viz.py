#!/usr/bin/env python3
"""
VAD-SAC Training with Visualization (using vad_b2d_agent_visualize.py approach)
==============================================================================

Usage:
    python train_vad_sac_viz.py --save-path /home/tmp2/Bench2Drive/vad_sac_viz
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import carla
from PIL import Image

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'leaderboard'))
sys.path.insert(0, str(_PROJECT_ROOT / 'scenario_runner'))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

_CARLA_ROOT = Path('/home/tmp2/carla')
_CARLA_EGG = _CARLA_ROOT / 'PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg'
if _CARLA_EGG.exists():
    sys.path.insert(0, str(_CARLA_EGG))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI/carla'))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI'))

# Import from vad_b2d_agent_visualize
sys.path.insert(0, str(_PROJECT_ROOT / 'leaderboard' / 'team_code'))
from vad_b2d_agent_visualize import VadAgent, float_to_uint8_color, COLORS, COLORMAP

from rl.env import Bench2DriveSACEnv, RLEnvConfig
from rl.vad_sac_agent_v2 import VADSACAgentV2 as VADSACAgent
from Bench2DriveZoo.team_code.pid_controller import PIDController

from rl.vad_sac_config import VADSACConfig
from rl.obs_builder import ObservationConfig
from rl.reward import RewardConfig
from rl.sim_backend import SimulationConfig
from rl.step_manager import StepManagerConfig


class VisualizedVadAgent(VadAgent):
    """Extended VadAgent for training visualization."""

    def __init__(self, save_path, max_viz_steps=100):
        self.viz_save_path = Path(save_path)
        self.max_viz_steps = max_viz_steps
        self.viz_step_count = 0
        # Don't call parent __init__ yet

    def setup_viz_paths(self):
        """Setup visualization directories."""
        self.viz_save_path.mkdir(parents=True, exist_ok=True)
        (self.viz_save_path / 'rgb_front').mkdir(exist_ok=True)
        (self.viz_save_path / 'bev').mkdir(exist_ok=True)
        (self.viz_save_path / 'meta').mkdir(exist_ok=True)

    def save_viz_step(self, step, tick_data, ego_traj, action, reward):
        """Save visualization for a training step."""
        if step > self.max_viz_steps:
            return

        frame = step
        imgs_with_box = {}

        # Draw trajectory on front camera
        if 'CAM_FRONT' in tick_data.get('imgs', {}):
            imgs_with_box['CAM_FRONT'] = self.draw_traj(
                ego_traj, tick_data['imgs']['CAM_FRONT'].copy()
            )
            Image.fromarray(imgs_with_box['CAM_FRONT']).save(
                self.viz_save_path / 'rgb_front' / f'{frame:04d}.png'
            )

        # Draw trajectory on BEV
        if 'bev' in tick_data:
            # Use same approach as vad_b2d_agent_visualize.py
            bev_img = tick_data['bev'].copy()
            # Create dummy boxes_3d for draw_lidar_bbox3d_on_img (not needed for ego traj)
            bev_with_traj = self.draw_traj_bev(ego_traj, bev_img, is_ego=True)
            Image.fromarray(bev_with_traj).save(
                self.viz_save_path / 'bev' / f'{frame:04d}.png'
            )

        # Save metadata
        metadata = {
            'step': step,
            'trajectory': ego_traj.tolist(),
            'action': action.tolist(),
            'steer': float(action[0]),
            'throttle': float(action[1]),
            'reward': float(reward),
            'speed': float(tick_data.get('speed', 0)),
        }
        with open(self.viz_save_path / 'meta' / f'{frame:04d}.json', 'w') as f:
            json.dump(metadata, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-path', default='/home/tmp2/Bench2Drive/vad_sac_viz')
    parser.add_argument('--max-steps', default=100, type=int)
    parser.add_argument('--batch-size', default=16, type=int)
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', default=30000, type=int)
    return parser.parse_args()


def make_env_config(args):
    simulation = SimulationConfig(
        host=args.host, port=args.port, traffic_manager_port=50000,
        timeout=600.0, launch_server=False,
        carla_root=os.environ.get('CARLA_ROOT', ''),
    )
    observation = ObservationConfig(image_width=1600, image_height=900)
    reward = RewardConfig()
    step_manager = StepManagerConfig(timeout=600.0, max_tick_count=4000)
    return RLEnvConfig(
        routes=os.path.join(os.path.dirname(__file__), '..', 'data', 'bench2drive220.xml'),
        simulation=simulation, observation=observation, reward=reward,
        step_manager=step_manager, max_episode_steps=4000, random_routes=True,
    )


def train():
    args = parse_args()

    # Create visualizer agent to use its visualization methods
    viz_agent = VisualizedVadAgent(args.save_path, max_viz_steps=args.max_steps)
    viz_agent.setup_viz_paths()

    # Initialize coor2topdown and other matrices from parent class
    # (copy from vad_b2d_agent_visualize.py setup)
    import numpy as np
    topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0],
                                   [0.0, 548.993771650447, 256.0, 0],
                                   [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
    viz_agent.coor2topdown = topdown_intrinsics @ np.array([
        [1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 50.0], [0.0, 0.0, 0.0, 1.0]
    ])
    viz_agent.lidar2img = {
        'CAM_FRONT': np.array([[1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -9.52000000e+02],
                               [0.00000000e+00, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                               [0.00000000e+00, 1.00000000e+00, 0.00000000e+00, -1.19000000e+00],
                               [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
    }

    # Load trajectory candidates
    traj_candidates_path = '/home/tmp2/Bench2Drive/leaderboard/rl/fps_sampled_4096_last_point_trajectories.npy'
    traj_candidates = np.load(traj_candidates_path).astype(np.float32) if os.path.exists(traj_candidates_path) else None

    print(f"Saving visualization to: {args.save_path}")
    print(f"Visualizing first {args.max_steps} steps")

    # Create environment
    env_config = make_env_config(args)
    env = Bench2DriveSACEnv(env_config)

    # Create agent
    vad_config = VADSACConfig()
    vad_config.batch_size = args.batch_size
    agent = VADSACAgent(vad_config)

    # Initialize
    observation, info = env.reset()
    pid_controller = PIDController()

    episode_reward = 0.0
    current_prev_bev = None

    print(f"Starting training for {args.max_steps} steps...")

    try:
        for step in range(1, args.max_steps + 1):
            # Select trajectory (random exploration for viz)
            if traj_candidates is not None:
                traj_idx = np.random.randint(0, len(traj_candidates))
                trajectory = traj_candidates[traj_idx].astype(np.float32)
            else:
                trajectory = np.zeros((6, 2), dtype=np.float32)
                trajectory[:, 0] = np.linspace(0, 5.0, 6)
                trajectory += np.random.randn(6, 2) * 0.5
            observation['scene_token'] = observation.get(
                'scene_token',
                info.get('scene_token', info.get('route_name', 'scene_0'))
            )
            new_prev_bev = agent.update_temporal_bev(observation)

            trajectory = np.clip(trajectory, -30.0, 30.0)
            target = trajectory[1] if len(trajectory) > 1 else trajectory[0]
            speed = info.get('speed', 0.0)

            steer, throttle, brake, _ = pid_controller.control_pid(
                trajectory, np.array(speed), np.clip(target, -30.0, 30.0)
            )
            action = np.array([steer, -float(brake) if brake else throttle], dtype=np.float32)

            # Environment step
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Create tick_data for visualization
            tick_data = {
                'imgs': {},
                'speed': speed,
            }
            if 'rgb' in observation:
                rgb = observation['rgb']
                tick_data['imgs']['CAM_FRONT'] = rgb[0] if len(rgb.shape) == 4 else rgb
            if 'bev' in observation:
                tick_data['bev'] = observation['bev']

            # Save visualization
            viz_agent.save_viz_step(step, tick_data, trajectory, action, reward)

            observation = next_observation
            current_prev_bev = new_prev_bev
            episode_reward += reward

            if done:
                print(f"[Episode] Step {step}: reward={episode_reward:.3f}")
                observation, info = env.reset()
                current_prev_bev = None
                agent.reset_temporal_state()
                episode_reward = 0.0

            if step % 10 == 0:
                print(f"Step {step}/{args.max_steps}")

        print("Visualization complete!")

    finally:
        env.close()


if __name__ == '__main__':
    train()
