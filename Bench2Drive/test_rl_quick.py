#!/usr/bin/env python
"""Quick RL smoke test for the current Bench2Drive VAD-SAC environment."""

import os
import sys

CARLA_ROOT = "/home/tmp2/carla"
BENCH2DRIVE_ROOT = "/home/tmp2/Bench2Drive"
BENCH2DRIVEZOO_ROOT = "/home/tmp2/Bench2DriveZoo"

sys.path.insert(0, os.path.join(BENCH2DRIVEZOO_ROOT, "team_code"))
sys.path.insert(0, os.path.join(BENCH2DRIVE_ROOT, "scenario_runner"))
sys.path.insert(0, os.path.join(CARLA_ROOT, "PythonAPI", "carla"))
sys.path.insert(0, BENCH2DRIVE_ROOT)
sys.path.insert(0, os.path.join(BENCH2DRIVE_ROOT, "leaderboard"))

from rl.env import Bench2DriveSACEnv, RLEnvConfig
from rl.obs_builder import ObservationConfig
from rl.reward import RewardConfig
from rl.sim_backend import SimulationConfig
from rl.step_manager import StepManagerConfig

print("Creating environment config...")
simulation = SimulationConfig(
    host="localhost",
    port=2010,
    traffic_manager_port=8010,
    traffic_manager_seed=0,
    timeout=60.0,
    gpu_rank=0,
    launch_server=False,
    carla_root=CARLA_ROOT,
    save_path=".",
    runtime_dir=os.environ.get("XDG_RUNTIME_DIR", ""),
    vk_icd_filenames=os.environ.get("VK_ICD_FILENAMES", ""),
)
observation = ObservationConfig(image_width=224, image_height=128)
reward = RewardConfig()
step_manager = StepManagerConfig(timeout=60.0, max_tick_count=100, tick_interval=0.05)

env_config = RLEnvConfig(
    routes=os.path.join(BENCH2DRIVE_ROOT, "leaderboard", "data", "bench2drive220.xml"),
    simulation=simulation,
    observation=observation,
    reward=reward,
    step_manager=step_manager,
    max_episode_steps=10,
    random_routes=False,
)

print("Creating environment...")
env = Bench2DriveSACEnv(env_config)

print("Resetting environment...")
try:
    observation, info = env.reset()
    print(f"SUCCESS! Observation: rgb={observation['rgb'].shape}, state={observation['state'].shape}")
    print(f"Route: {info.get('route_name')}, Town: {info.get('town')}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
finally:
    print("Closing environment...")
    env.close()
    print("Done!")
