"""
Teacher-distillation experiment config for VAD-SAC.
"""

from dataclasses import dataclass

from rl.paired_traj_bank_experiment import DEFAULT_PAIRED_BANK_PATH
from rl.vad_sac_config import VADSACConfig


@dataclass
class TeacherExperimentVADSACConfig(VADSACConfig):
    paired_traj_bank_path: str = DEFAULT_PAIRED_BANK_PATH
    replay_mmap_dir: str = '/home/parking_bev_3d/zjy/coding/20260402111111_teacher_experiment'
    checkpoint_dir: str = './vad_sac_teacher_experiment_checkpoints'
    log_dir: str = './vad_sac_teacher_experiment_logs'

    # Teacher rollout warmup should last longer than the first critic/actor updates.
    learning_starts: int = 5000
    exploration_steps: int = 10000

    teacher_enabled: bool = True
    teacher_project_root: str = '/home/tmp2/HiP-AD'
    teacher_config_path: str = '/home/tmp2/HiP-AD/projects/configs/hipad_b2d_stage2.py'
    teacher_checkpoint_path: str = '/home/tmp2/HiP-AD/hipad_stage2.pth'

    teacher_topk: int = 8
    teacher_temperature: float = 0.35
    teacher_distill_weight: float = 1.0
    teacher_distill_decay_steps: int = 250000
    teacher_rollout_mix_init: float = 0.20
    teacher_rollout_mix_final: float = 0.00
    teacher_rollout_mix_decay_steps: int = 150000
    teacher_match_abs_threshold: float = 8.0
    teacher_match_w_temp: float = 1.0
    teacher_match_w_spat: float = 1.0
    teacher_match_w_end: float = 0.5
    teacher_temp_abs_threshold: float = 4.0
    teacher_spat_abs_threshold: float = 8.0
    teacher_temp_confidence_tau: float = 2.0
    teacher_spat_confidence_tau: float = 4.0
    teacher_distill_temp_weight: float = 1.0
    teacher_distill_spat_weight: float = 1.0
    teacher_spat_to_temp_alpha: float = 0.20
    teacher_spat_reg_weight: float = 0.50
    teacher_spat_reg_end_weight: float = 1.0
    teacher_spat_reg_shape_weight: float = 0.50

    aux_group_weight: float = 0.20
    aux_speed_weight: float = 0.10
    aux_progress_weight: float = 0.10

    dual_control_enabled: bool = True
    dual_critic_enabled: bool = False
    residual_refine_enabled: bool = False
