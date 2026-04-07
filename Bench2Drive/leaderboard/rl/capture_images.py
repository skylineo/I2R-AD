"""
Capture and save images from CARLA for analysis
"""
import os
import sys
from pathlib import Path
import numpy as np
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

from rl.env import Bench2DriveSACEnv, RLEnvConfig
from rl.obs_builder import ObservationConfig
from rl.reward import RewardConfig
from rl.sim_backend import SimulationConfig
from rl.step_manager import StepManagerConfig

def main():
    # Create output directory
    output_dir = Path('/tmp/carla_images')
    output_dir.mkdir(exist_ok=True)

    # Create env config
    simulation = SimulationConfig(
        host='localhost',
        port=30000,
        traffic_manager_port=50000,
        timeout=60.0,
        launch_server=False,
        carla_root='',
    )

    observation = ObservationConfig(
        image_width=1600,
        image_height=900,
    )

    reward = RewardConfig()

    step_manager = StepManagerConfig(
        timeout=60.0,
        max_tick_count=4000,
    )

    env_config = RLEnvConfig(
        routes=str(_PROJECT_ROOT / 'leaderboard' / 'data' / 'bench2drive220.xml'),
        simulation=simulation,
        observation=observation,
        reward=reward,
        step_manager=step_manager,
        max_episode_steps=4000,
        random_routes=True,
    )

    print("Creating environment...")
    env = Bench2DriveSACEnv(env_config)

    print("Running 3 episodes and saving images...")

    for ep in range(3):
        obs, info = env.reset()
        print(f"\n=== Episode {ep+1} ===")
        print(f"Route: {info.get('route_name')}")

        # Save initial observation images
        rgb = obs['rgb']  # [6, H, W, 3]
        print(f"RGB shape: {rgb.shape}")

        camera_names = ['front', 'front_right', 'front_left', 'rear', 'rear_right', 'rear_left']

        for i, name in enumerate(camera_names):
            img_array = rgb[i]  # [H, W, 3]
            img = Image.fromarray(img_array)
            img_path = output_dir / f'ep{ep+1}_step0_{name}.png'
            img.save(img_path)
            print(f"  Saved {name}: {img_path}")

        # Run a few steps and save images
        for step in range(1, 6):
            action = np.array([0.0, 0.5])  # straight, moderate throttle
            obs, reward_val, terminated, truncated, info = env.step(action)

            if step % 2 == 0:  # Save every 2 steps
                rgb = obs['rgb']
                for i, name in enumerate(camera_names):
                    img_array = rgb[i]
                    img = Image.fromarray(img_array)
                    img_path = output_dir / f'ep{ep+1}_step{step}_{name}.png'
                    img.save(img_path)
                print(f"  Step {step}: saved images, reward={reward_val:.2f}")

            if terminated or truncated:
                print(f"  Episode ended at step {step}: {info.get('termination', 'unknown')}")
                break

    env.close()
    print(f"\n=== Done! Images saved to {output_dir} ===")

if __name__ == '__main__':
    main()
