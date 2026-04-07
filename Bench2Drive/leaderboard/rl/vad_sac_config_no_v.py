"""
VAD-SAC Configuration
=====================

Configuration for VAD-based SAC training on Bench2Drive.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class VADSACNoVConfig:
    """Configuration for the no-V discrete SAC variant."""

    # VAD Model paths
    vad_checkpoint_path: str = '/home/tmp2/vad_b2d_base.pth'
    vad_config_path: str = '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py'

    # VAD Architecture
    bev_h: int = 200  # BEV height
    bev_w: int = 200  # BEV width
    bev_dim: int = 256  # BEV feature dimension
    _dim_: int = 256  # Hidden dimension (matches VAD config)
    _pos_dim_: int = 128  # Position encoding dimension
    _ffn_dim_: int = 512  # FFN dimension
    _num_levels_: int = 4  # FPN levels

    # Trajectory Selection (VADV2-style)
    num_modes: int = 4096  # Number of trajectory candidates for training
    num_modes_eval: int = 4096  # Number of trajectory candidates for evaluation
    fut_ts: int = 6  # Future timesteps (matches VAD)

    # Camera configuration
    num_cameras: int = 6
    img_height: int = 900
    img_width: int = 1600
    img_norm_mean: List[float] = field(default_factory=lambda: [123.675, 116.28, 103.53])
    img_norm_std: List[float] = field(default_factory=lambda: [58.395, 57.12, 57.375])

    # State dimensions
    state_dim: int = 21
    action_dim: int = 2

    # SAC Hyperparameters
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    learnable_temperature: bool = True
    target_entropy: float = 0.0  # <=0 means auto discrete target entropy (~0.98 * log(num_modes))

    # Learning rates (only for trainable parts)
    actor_lr: float = 3e-4  # Trajectory selector learning rate
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4

    # Training settings
    max_train_steps: int = 1000000  # Total training steps
    batch_size: int = 64  # Larger batches are now affordable with feature replay
    replay_capacity: int = 200000  # Much larger replay is feasible once raw images are removed
    replay_max_storage_gb: float = 2000.0  # Hard cap for on-disk replay footprint (2 TB)
    replay_mmap_dir: str = '/home/parking_bev_3d/zjy/coding/20260402111111_no_v'
    learning_starts: int = 10000  # Collect a broader seed set before the first updates

    # "间隔批量更新"策略 (参考 carla-roach)
    # 每隔 train_every_n_steps 步，执行 gradient_steps 次更新
    # 例如: 每隔100步，更新50次 -> 平均每step更新0.5次，但计算更高效
    exploration_steps: int = 10000  # Reserved exploration warmup budget for future schedules
    train_every_n_steps: int = 200  # Keep the current update cadence for formal runs
    gradient_steps: int = 50  # More updates per window are now affordable with feature replay

    # Freezing settings
    freeze_backbone: bool = True
    freeze_perception: bool = True
    freeze_prediction: bool = True

    # Evaluation
    eval_episodes: int = 10
    eval_every: int = 5000

    # Checkpointing
    checkpoint_dir: str = './vad_sac_no_v_checkpoints'
    checkpoint_every: int = 1000  # Save more frequently for resume capability

    # Logging
    log_dir: str = './vad_sac_no_v_logs'
    log_every: int = 100

    # Environment
    max_episode_steps: int = 4000


@dataclass
class VADEnvConfig:
    """Environment configuration for VAD-based training."""

    # Routes
    routes: str = '/home/tmp2/Bench2Drive/leaderboard/data/bench2drive220.xml'
    routes_subset: str = ''
    repetitions: int = 1

    # CARLA connection
    host: str = 'localhost'
    port: int = 2000
    traffic_manager_port: int = 8000
    timeout: float = 600.0

    # VAD-specific sensor configuration
    # VAD uses 6 cameras with specific augmentations
    use_vad_augmentation: bool = True

    # Image processing
    img_scale: tuple = (0.8, )  # Random scale factor
    pad_size_divisor: int = 32

    # Random routes
    random_routes: bool = True


# VAD class mapping (from VAD config)
VAD_CLASS_NAMES = [
    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
    'traffic_cone', 'traffic_light', 'pedestrian', 'others'
]

VAD_MAP_CLASSES = ['Broken', 'Solid', 'SolidSolid', 'Center', 'TrafficLight', 'StopSign']

# Point cloud range (from VAD config)
POINT_CLOUD_RANGE = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
VOXEL_SIZE = [0.15, 0.15, 4]
