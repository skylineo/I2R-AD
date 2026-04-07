"""
Teacher-distillation experiment agent built on top of VAD-SAC V2.
"""

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from rl.hipad_teacher_wrapper_experiment import HiPADTeacherWrapper, TeacherPrediction
from rl.paired_traj_bank_experiment import PairedTrajectoryBank, TeacherMatchResult
from rl.vad_sac_agent_v2 import VADSACAgentV2


class TeacherDistillVADSACAgent(VADSACAgentV2):
    """Experimental VAD-SAC agent with rollout-time teacher annotations."""

    _current_instance: Optional['TeacherDistillVADSACAgent'] = None

    def __init__(self, config, device: Optional[torch.device] = None):
        super().__init__(config, device=device)
        self.config = config
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for param in self.critic_target.parameters():
            param.requires_grad = False

        self.paired_bank = PairedTrajectoryBank.load(config.paired_traj_bank_path, fut_ts=config.fut_ts)
        self._install_paired_bank()
        self._paired_bank_temp_t = torch.from_numpy(self.paired_bank.traj_temp).float().to(self.device)
        self._paired_bank_spat_t = torch.from_numpy(self.paired_bank.traj_spat).float().to(self.device)
        self._mode_group_index_t = torch.from_numpy(self.paired_bank.group_id.astype(np.int64)).to(self.device)
        self.spat_mode_score_net = copy.deepcopy(self.actor.mode_score_net).to(self.device)

        self.teacher = HiPADTeacherWrapper(
            project_root=config.teacher_project_root,
            config_path=config.teacher_config_path,
            checkpoint_path=config.teacher_checkpoint_path,
            device=self.device,
            enabled=config.teacher_enabled,
        )

        encoded_dim = config._dim_
        self.shared_head_proj = nn.Sequential(
            nn.Linear(encoded_dim, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.ReLU(inplace=True),
        ).to(self.device)
        self.temp_adapter = nn.Sequential(
            nn.Linear(encoded_dim, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoded_dim, encoded_dim),
        ).to(self.device)
        self.spat_adapter = nn.Sequential(
            nn.Linear(encoded_dim, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoded_dim, encoded_dim),
        ).to(self.device)
        self.spat_reg_head = nn.Sequential(
            nn.Linear(encoded_dim, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoded_dim, int(config.fut_ts) * 2),
        ).to(self.device)
        self.spat_to_temp_proj = nn.Linear(encoded_dim, encoded_dim).to(self.device)
        self.spat_to_temp_gate = nn.Sequential(
            nn.Linear(encoded_dim * 2, encoded_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoded_dim, encoded_dim),
            nn.Sigmoid(),
        ).to(self.device)
        nn.init.zeros_(self.temp_adapter[-1].weight)
        nn.init.zeros_(self.temp_adapter[-1].bias)
        nn.init.zeros_(self.spat_adapter[-1].weight)
        nn.init.zeros_(self.spat_adapter[-1].bias)
        nn.init.zeros_(self.spat_reg_head[-1].weight)
        nn.init.zeros_(self.spat_reg_head[-1].bias)
        nn.init.zeros_(self.spat_to_temp_gate[-2].weight)
        nn.init.constant_(self.spat_to_temp_gate[-2].bias, -2.0)

        num_speed_bin = max(4, int(self.paired_bank.speed_bin.max()) + 1)
        num_progress_bin = max(4, int(self.paired_bank.progress_bin.max()) + 1)
        self.teacher_aux_heads = nn.ModuleDict({
            'speed': nn.Linear(encoded_dim, num_speed_bin),
            'progress': nn.Linear(encoded_dim, num_progress_bin),
        }).to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            list(self.actor.parameters()) +
            list(self.shared_head_proj.parameters()) +
            list(self.temp_adapter.parameters()) +
            list(self.spat_adapter.parameters()) +
            list(self.spat_reg_head.parameters()) +
            list(self.spat_to_temp_proj.parameters()) +
            list(self.spat_to_temp_gate.parameters()) +
            list(self.spat_mode_score_net.parameters()) +
            list(self.teacher_aux_heads.parameters()),
            lr=config.actor_lr,
        )

        self.rollout_step = 0
        self.update_step = 0
        self._teacher_phase: str = 'teacher_guided'
        self._teacher_rollout_mix_force: Optional[float] = None
        self._teacher_distill_temp_multiplier: float = 1.0
        self._teacher_distill_spat_multiplier: float = 1.0
        self._enable_q_teacher_advantage: bool = False
        self._pending_teacher_annotation: Optional[Dict[str, np.ndarray]] = None
        self._episode_rollout_source: str = 'policy'
        self._episode_rollout_source_label: str = 'policy'
        self._episode_cluster_id: int = -1
        self._episode_cluster_indices = np.zeros((0,), dtype=np.int32)
        TeacherDistillVADSACAgent._current_instance = self
        self._set_eval_mode()

    @staticmethod
    def _active_groups_from_command_value(command_value: int) -> Tuple[int, ...]:
        command_value = int(command_value)
        if command_value in (1, 5):  # LEFT / CHANGELANELEFT
            return (0, 1)
        if command_value in (2, 6):  # RIGHT / CHANGELANERIGHT
            return (1, 2)
        if command_value in (3, 4):  # STRAIGHT / LANEFOLLOW
            return (1,)
        return (0, 1, 2)

    def _active_mode_mask_from_command(
        self,
        command: Optional[torch.Tensor],
        num_modes: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if command is None:
            return None

        command = command.view(-1).long()
        mode_groups = self._mode_group_index_t[:num_modes]
        mask = torch.zeros((command.shape[0], num_modes), dtype=torch.bool, device=device)
        for row, cmd_value in enumerate(command.tolist()):
            active_groups = self._active_groups_from_command_value(cmd_value)
            active_groups_t = torch.tensor(active_groups, dtype=mode_groups.dtype, device=device)
            mask[row] = (mode_groups.unsqueeze(0) == active_groups_t.unsqueeze(1)).any(dim=0)
        return mask

    @classmethod
    def current_instance(cls) -> Optional['TeacherDistillVADSACAgent']:
        return cls._current_instance

    def _install_paired_bank(self) -> None:
        spat = self.paired_bank.traj_spat.astype(np.float32)
        self.actor._traj_candidates_numpy = spat
        self.actor._buffers['_traj_candidates'] = torch.from_numpy(spat).float()
        self.actor.num_traj_modes = min(int(self.config.num_modes), spat.shape[0])
        self.actor.num_traj_modes_eval = min(int(self.config.num_modes_eval), spat.shape[0])

    def _set_eval_mode(self) -> None:
        super()._set_eval_mode()
        if hasattr(self, 'critic_target'):
            self.critic_target.eval()
        if hasattr(self, 'teacher_aux_heads'):
            self.teacher_aux_heads.eval()

    def _set_train_mode(self) -> None:
        super()._set_train_mode()
        if hasattr(self, 'critic_target'):
            self.critic_target.eval()
        if hasattr(self, 'teacher_aux_heads'):
            self.teacher_aux_heads.train()

    def _soft_update_target(self):
        """Soft update the target Q network for discrete SAC."""
        tau = self.config.tau
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def _teacher_rollout_mix_prob(self) -> float:
        if self._teacher_rollout_mix_force is not None:
            return float(np.clip(self._teacher_rollout_mix_force, 0.0, 1.0))
        decay_steps = max(1, int(self.config.teacher_rollout_mix_decay_steps))
        ratio = min(1.0, float(self.rollout_step) / float(decay_steps))
        return float(
            self.config.teacher_rollout_mix_init +
            ratio * (self.config.teacher_rollout_mix_final - self.config.teacher_rollout_mix_init)
        )

    def set_teacher_phase_overrides(
        self,
        phase: str,
        rollout_teacher_mix_force: Optional[float],
        distill_temp_multiplier: float,
        distill_spat_multiplier: float,
        enable_q_teacher_advantage: bool,
    ) -> None:
        self._teacher_phase = str(phase)
        self._teacher_rollout_mix_force = (
            None if rollout_teacher_mix_force is None else float(rollout_teacher_mix_force)
        )
        self._teacher_distill_temp_multiplier = float(distill_temp_multiplier)
        self._teacher_distill_spat_multiplier = float(distill_spat_multiplier)
        self._enable_q_teacher_advantage = bool(enable_q_teacher_advantage)

    def _teacher_available(self) -> bool:
        return bool(self.config.teacher_enabled and getattr(self.teacher, 'enabled', False))

    def _candidate_cluster_groups(self, observation: Dict) -> np.ndarray:
        groups = np.unique(self.paired_bank.group_id).astype(np.int32)
        if groups.size == 0:
            return groups

        command = observation.get('command')
        if command is not None:
            active_groups = np.asarray(self._active_groups_from_command_value(int(command)), dtype=np.int32)
            filtered = np.asarray([group for group in active_groups if group in groups], dtype=np.int32)
            if filtered.size > 0:
                return filtered

        target_point = observation.get('target_point')
        if target_point is None:
            return groups

        target_point = np.asarray(target_point, dtype=np.float32).reshape(-1)
        if target_point.size == 0:
            return groups

        lateral_target = float(target_point[0])
        if lateral_target < -0.5:
            preferred = [0, 1]
        elif lateral_target > 0.5:
            preferred = [1, 2]
        else:
            preferred = [1]

        filtered = np.asarray([group for group in preferred if group in groups], dtype=np.int32)
        return filtered if filtered.size > 0 else groups

    def _begin_cluster_random_episode(self, observation: Dict) -> str:
        candidate_groups = self._candidate_cluster_groups(observation)
        if candidate_groups.size == 0:
            self._episode_rollout_source = 'policy'
            self._episode_rollout_source_label = 'policy'
            self._episode_cluster_id = -1
            self._episode_cluster_indices = np.zeros((0,), dtype=np.int32)
            return self._episode_rollout_source

        self._episode_cluster_id = int(np.random.choice(candidate_groups))
        self._episode_cluster_indices = np.flatnonzero(self.paired_bank.group_id == self._episode_cluster_id).astype(np.int32)
        if self._episode_cluster_indices.size == 0:
            self._episode_rollout_source = 'policy'
            self._episode_rollout_source_label = 'policy'
            self._episode_cluster_id = -1
            return self._episode_rollout_source

        self._episode_rollout_source = 'cluster_random'
        self._episode_rollout_source_label = (
            f'cluster_random(group={self._episode_cluster_id}, modes={int(self._episode_cluster_indices.size)})'
        )
        return self._episode_rollout_source

    def begin_rollout_episode(self, observation: Dict, total_step: int, episode_index: int) -> str:
        """Choose one rollout source for the whole episode."""
        self._pending_teacher_annotation = None
        self._episode_cluster_id = -1
        self._episode_cluster_indices = np.zeros((0,), dtype=np.int32)

        if int(total_step) < int(self.config.exploration_steps):
            if self._teacher_available():
                warmup_slot = (int(episode_index) - 1) % 10
                if warmup_slot < 8:
                    self._episode_rollout_source = 'teacher'
                    self._episode_rollout_source_label = f'teacher(warmup_slot={warmup_slot + 1}/10)'
                else:
                    self._begin_cluster_random_episode(observation)
            else:
                self._episode_rollout_source = 'policy'
                self._episode_rollout_source_label = 'policy'
            return self._episode_rollout_source

        teacher_prob = self._teacher_rollout_mix_prob()
        if self._teacher_available() and np.random.rand() < teacher_prob:
            self._episode_rollout_source = 'teacher'
            self._episode_rollout_source_label = f'teacher(p={teacher_prob:.3f})'
        else:
            self._episode_rollout_source = 'policy'
            self._episode_rollout_source_label = f'policy(p_teacher={teacher_prob:.3f})'
        return self._episode_rollout_source

    def current_rollout_source_label(self) -> str:
        return self._episode_rollout_source_label

    def _teacher_distill_scale(self) -> float:
        decay_steps = max(1, int(self.config.teacher_distill_decay_steps))
        ratio = min(1.0, float(self.update_step) / float(decay_steps))
        return float(self.config.teacher_distill_weight * (1.0 - ratio))

    def _branch_latents_from_base_features(
        self,
        actor_base_features: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if actor_base_features.dim() == 2:
            actor_base_features = actor_base_features.unsqueeze(1)

        ego_feats = self.actor._fuse_navigation_features(
            actor_base_features,
            target_point,
            command,
            prev_pid_summary,
            prev_pid_mask,
        )
        encoded_base = self.actor.mode_feature_encoder(ego_feats.squeeze(1))
        shared = self.shared_head_proj(encoded_base)
        spat = shared + self.spat_adapter(shared)
        temp_base = shared + self.temp_adapter(shared)

        spat_hint = self.spat_to_temp_proj(spat.detach())
        spat_to_temp_gate = self.spat_to_temp_gate(torch.cat([shared, spat_hint], dim=-1))
        temp = temp_base + float(self.config.teacher_spat_to_temp_alpha) * spat_to_temp_gate * spat_hint
        return {
            'shared': shared,
            'temp': temp,
            'spat': spat,
            'spat_to_temp_gate': spat_to_temp_gate,
        }

    def _policy_from_latent_with_head(
        self,
        encoded: torch.Tensor,
        head: nn.Module,
        candidates_bank: torch.Tensor,
        command: Optional[torch.Tensor] = None,
        candidate_key: str = 'candidates_temp',
        aux_candidate_key: Optional[str] = None,
        extra_outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        num_modes = min(
            int(self.config.num_modes if self.actor.training else self.config.num_modes_eval),
            int(candidates_bank.shape[0]),
        )
        candidates = candidates_bank[:num_modes]
        candidates_flat = candidates.view(num_modes, -1)
        batch_size = encoded.shape[0]
        encoded_exp = encoded.unsqueeze(1).expand(-1, num_modes, -1)
        candidates_exp = candidates_flat.unsqueeze(0).expand(batch_size, -1, -1)
        score_input = torch.cat([encoded_exp, candidates_exp], dim=-1)
        raw_scores = head(score_input).squeeze(-1)
        scores = raw_scores
        active_mode_mask = self._active_mode_mask_from_command(command, num_modes=num_modes, device=encoded.device)
        if active_mode_mask is not None:
            scores = scores.masked_fill(~active_mode_mask, -1e9)
        log_probs = F.log_softmax(scores, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        outputs = {
            'encoded': encoded,
            'scores': scores,
            'raw_scores': raw_scores,
            'log_probs': log_probs,
            'probs': probs,
            'entropy': entropy,
            candidate_key: candidates,
        }
        if active_mode_mask is not None:
            outputs['active_mode_mask'] = active_mode_mask
        if aux_candidate_key is not None:
            aux_bank = self._paired_bank_spat_t if aux_candidate_key == 'candidates_spat' else self._paired_bank_temp_t
            outputs[aux_candidate_key] = aux_bank[:num_modes]
        if extra_outputs is not None:
            outputs.update(extra_outputs)
        return outputs

    def _policy_from_base_features(
        self,
        actor_base_features: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        branch_latents = self._branch_latents_from_base_features(
            actor_base_features,
            target_point=target_point,
            command=command,
            prev_pid_summary=prev_pid_summary,
            prev_pid_mask=prev_pid_mask,
        )
        return self._policy_from_latent_with_head(
            branch_latents['temp'],
            head=self.actor.mode_score_net,
            candidates_bank=self._paired_bank_temp_t,
            command=command,
            candidate_key='candidates_temp',
            aux_candidate_key='candidates_spat',
            extra_outputs={
                'shared_encoded': branch_latents['shared'],
                'spat_to_temp_gate': branch_latents['spat_to_temp_gate'],
            },
        )

    def _spat_policy_from_base_features(
        self,
        actor_base_features: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        branch_latents = self._branch_latents_from_base_features(
            actor_base_features,
            target_point,
            command,
            prev_pid_summary,
            prev_pid_mask,
        )
        return self._policy_from_latent_with_head(
            branch_latents['spat'],
            head=self.spat_mode_score_net,
            candidates_bank=self._paired_bank_spat_t,
            command=command,
            candidate_key='candidates_spat',
            aux_candidate_key='candidates_temp',
            extra_outputs={'shared_encoded': branch_latents['shared']},
        )

    def _match_teacher(self, prediction: TeacherPrediction) -> TeacherMatchResult:
        if not prediction.valid:
            return self.paired_bank.match_teacher(
                plan_temp=None,
                plan_spat=None,
                topk=self.config.teacher_topk,
                temperature=self.config.teacher_temperature,
                abs_threshold=self.config.teacher_match_abs_threshold,
                w_temp=self.config.teacher_match_w_temp,
                w_spat=self.config.teacher_match_w_spat,
                w_end=self.config.teacher_match_w_end,
            )
        return self.paired_bank.match_teacher(
            plan_temp=prediction.plan_temp,
            plan_spat=prediction.plan_spat,
            topk=self.config.teacher_topk,
            temperature=self.config.teacher_temperature,
            abs_threshold=self.config.teacher_match_abs_threshold,
            w_temp=self.config.teacher_match_w_temp,
            w_spat=self.config.teacher_match_w_spat,
            w_end=self.config.teacher_match_w_end,
        )

    def pop_pending_teacher_annotation(self) -> Dict[str, np.ndarray]:
        annotation = self._pending_teacher_annotation
        self._pending_teacher_annotation = None
        if annotation is None:
            topk = int(self.config.teacher_topk)
            return {
                'trajectory_temp': None,
                'trajectory_spat': None,
                'mode_idx': -1,
                'teacher_topk_idx': np.full((topk,), -1, dtype=np.int32),
                'teacher_topk_weight': np.zeros((topk,), dtype=np.float32),
                'teacher_valid_mask': 0.0,
                'temp_valid_mask': 0.0,
                'spat_valid_mask': 0.0,
                'teacher_speed_bin': -1,
                'teacher_progress_bin': -1,
            }
        return annotation

    def peek_pending_teacher_annotation(self) -> Dict[str, np.ndarray]:
        annotation = self._pending_teacher_annotation
        if annotation is None:
            return {}
        snapshot = {}
        for key, value in annotation.items():
            if isinstance(value, np.ndarray):
                snapshot[key] = value.copy()
            else:
                snapshot[key] = value
        return snapshot

    def _build_rollout_annotation(
        self,
        mode_idx: int,
        teacher_match: Optional[TeacherMatchResult] = None,
        rollout_source: str = 'policy',
        trajectory_temp: Optional[np.ndarray] = None,
        trajectory_spat: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        topk = int(self.config.teacher_topk)
        temp_valid = bool(
            rollout_source == 'teacher' and
            trajectory_temp is not None
        )
        spat_valid = bool(
            rollout_source == 'teacher' and
            trajectory_spat is not None
        )
        teacher_valid = temp_valid and spat_valid
        if teacher_match is not None:
            topk_idx = teacher_match.topk_idx
            topk_weight = teacher_match.topk_weight
            teacher_speed_bin = int(self.paired_bank.speed_bin[mode_idx])
            teacher_progress_bin = int(self.paired_bank.progress_bin[mode_idx])
        else:
            topk_idx = np.full((topk,), -1, dtype=np.int32)
            topk_weight = np.zeros((topk,), dtype=np.float32)
            teacher_speed_bin = int(self.paired_bank.speed_bin[mode_idx])
            teacher_progress_bin = int(self.paired_bank.progress_bin[mode_idx])

        if trajectory_temp is None:
            trajectory_temp = self.paired_bank.get_temp(mode_idx)
        if trajectory_spat is None:
            trajectory_spat = self.paired_bank.get_spat(mode_idx)

        return {
            'trajectory_temp': np.asarray(trajectory_temp, dtype=np.float32),
            'trajectory_spat': np.asarray(trajectory_spat, dtype=np.float32),
            'mode_idx': int(mode_idx),
            'teacher_topk_idx': np.asarray(topk_idx, dtype=np.int32),
            'teacher_topk_weight': np.asarray(topk_weight, dtype=np.float32),
            'teacher_valid_mask': 1.0 if teacher_valid else 0.0,
            'temp_valid_mask': 1.0 if temp_valid else 0.0,
            'spat_valid_mask': 1.0 if spat_valid else 0.0,
            'teacher_speed_bin': int(teacher_speed_bin),
            'teacher_progress_bin': int(teacher_progress_bin),
            'rollout_source': rollout_source,
        }

    @torch.no_grad()
    def act_from_feature_cache(
        self,
        observation: Dict,
        feature_cache: Dict[str, np.ndarray],
        deterministic: bool = False,
        prev_pid_summary: Optional[np.ndarray] = None,
        prev_pid_mask: float = 0.0,
    ) -> np.ndarray:
        self._set_eval_mode()
        target_point_t = None
        command_t = None
        if observation.get('target_point') is not None:
            target_point_t = torch.from_numpy(np.asarray(observation['target_point'], dtype=np.float32)).unsqueeze(0).to(self.device)
        if observation.get('command') is not None:
            command_t = torch.tensor([int(observation['command'])], dtype=torch.long, device=self.device)
        prev_pid_t = None
        if prev_pid_summary is not None:
            prev_pid_t = torch.from_numpy(np.asarray(prev_pid_summary, dtype=np.float32)).unsqueeze(0).to(self.device)
        prev_pid_mask_t = torch.tensor([prev_pid_mask], dtype=torch.float32, device=self.device)
        actor_base_t = torch.from_numpy(np.asarray(feature_cache['actor_base_features'], dtype=np.float32)).unsqueeze(0).to(self.device)

        policy = self._policy_from_base_features(
            actor_base_t,
            target_point=target_point_t,
            command=command_t,
            prev_pid_summary=prev_pid_t,
            prev_pid_mask=prev_pid_mask_t,
        )
        probs = policy['probs']
        output_trajectory = None
        if deterministic:
            mode_idx = int(probs.argmax(dim=-1).item())
            output_trajectory = self.paired_bank.get_temp(mode_idx)
        else:
            rollout_source = getattr(self, '_episode_rollout_source', 'policy')
            if rollout_source == 'teacher':
                teacher_prediction = (
                    self.teacher.predict(observation)
                    if self._teacher_available()
                    else TeacherPrediction(False, None, None, 'teacher_disabled')
                )
                if teacher_prediction.valid:
                    teacher_match = self._match_teacher(teacher_prediction)
                    if teacher_match.topk_idx.size > 0:
                        mode_idx = int(teacher_match.topk_idx[0])
                    else:
                        mode_idx = int(Categorical(probs).sample().item())
                    control_trajectory = (
                        teacher_prediction.plan_temp
                        if teacher_prediction.plan_temp is not None
                        else teacher_prediction.plan_spat
                    )
                    output_trajectory = np.asarray(control_trajectory, dtype=np.float32)
                    self._pending_teacher_annotation = self._build_rollout_annotation(
                        mode_idx,
                        teacher_match=teacher_match,
                        rollout_source='teacher',
                        trajectory_temp=teacher_prediction.plan_temp,
                        trajectory_spat=teacher_prediction.plan_spat,
                    )
                else:
                    mode_idx = int(Categorical(probs).sample().item())
                    output_trajectory = self.paired_bank.get_spat(mode_idx)
                    self._pending_teacher_annotation = self._build_rollout_annotation(
                        mode_idx,
                        teacher_match=None,
                        rollout_source='policy_fallback',
                    )
            elif rollout_source == 'cluster_random' and self._episode_cluster_indices.size > 0:
                mode_idx = int(np.random.choice(self._episode_cluster_indices))
                output_trajectory = self.paired_bank.get_spat(mode_idx)
                self._pending_teacher_annotation = self._build_rollout_annotation(
                    mode_idx,
                    teacher_match=None,
                    rollout_source='cluster_random',
                )
            else:
                mode_idx = int(Categorical(probs).sample().item())
                output_trajectory = self.paired_bank.get_temp(mode_idx)
                self._pending_teacher_annotation = self._build_rollout_annotation(
                    mode_idx,
                    teacher_match=None,
                    rollout_source='policy',
                )

        if deterministic and self._pending_teacher_annotation is None:
            self._pending_teacher_annotation = self._build_rollout_annotation(
                mode_idx,
                teacher_match=None,
                rollout_source='deterministic',
            )

        self.rollout_step += 1
        if output_trajectory is None:
            output_trajectory = self.paired_bank.get_temp(mode_idx)
        return np.asarray(output_trajectory, dtype=np.float32)

    def _topk_from_distance(self, distance: torch.Tensor) -> Dict[str, torch.Tensor]:
        topk = max(1, min(int(self.config.teacher_topk), int(distance.shape[1])))
        topk_distance, topk_idx = torch.topk(distance, k=topk, dim=1, largest=False)
        temperature = max(float(self.config.teacher_temperature), 1e-4)
        logits = -topk_distance / temperature
        topk_weight = torch.softmax(logits, dim=1)
        return {
            'topk_idx': topk_idx,
            'topk_weight': topk_weight,
            'topk_distance': topk_distance,
        }

    def _masked_topk_from_distance(
        self,
        distance: torch.Tensor,
        active_mode_mask: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if active_mode_mask is None:
            return self._topk_from_distance(distance)
        masked_distance = distance.masked_fill(~active_mode_mask, float("inf"))
        return self._topk_from_distance(masked_distance)

    def _confidence_from_distance(self, top1_distance: torch.Tensor, abs_threshold: float, tau: float) -> torch.Tensor:
        abs_threshold = max(float(abs_threshold), 1e-6)
        tau = max(float(tau), 1e-6)
        valid = (top1_distance <= abs_threshold).float()
        confidence = torch.exp(-top1_distance / tau)
        return confidence * valid

    def _teacher_temp_distance_batch(self, trajectories_temp: torch.Tensor) -> torch.Tensor:
        bank = self._paired_bank_temp_t[: int(self.config.num_modes)]
        weights = torch.linspace(1.0, 0.35, bank.shape[1], device=self.device, dtype=bank.dtype)
        weights[: min(2, bank.shape[1])] *= 2.5
        weights[min(2, bank.shape[1]): min(4, bank.shape[1])] *= 1.5
        weights = weights / weights.sum().clamp(min=1e-8)
        diff = (bank.unsqueeze(0) - trajectories_temp.unsqueeze(1)) ** 2
        return (diff * weights.view(1, 1, -1, 1)).sum(dim=(2, 3))

    def _teacher_spat_distance_batch(self, trajectories_spat: torch.Tensor) -> torch.Tensor:
        bank = self._paired_bank_spat_t[: int(self.config.num_modes)]
        query = trajectories_spat.unsqueeze(1)
        path_dist = ((bank.unsqueeze(0) - query) ** 2).mean(dim=(2, 3))

        mid_idx = max(0, min(bank.shape[1] - 1, bank.shape[1] // 2))
        mid_dist = ((bank[None, :, mid_idx] - trajectories_spat[:, None, mid_idx]) ** 2).sum(dim=-1)
        end_dist = ((bank[None, :, -1] - trajectories_spat[:, None, -1]) ** 2).sum(dim=-1)

        bank_seg = bank[:, 1:] - bank[:, :-1]
        query_seg = trajectories_spat[:, 1:] - trajectories_spat[:, :-1]
        bank_seg = bank_seg / bank_seg.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        query_seg = query_seg / query_seg.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        shape_dist = ((bank_seg.unsqueeze(0) - query_seg.unsqueeze(1)) ** 2).mean(dim=(2, 3))

        return 0.35 * path_dist + 0.75 * mid_dist + float(self.config.teacher_match_w_end) * end_dist + 0.75 * shape_dist

    def update_from_feature_batch(self, batch) -> Dict[str, float]:
        self._set_train_mode()

        observations = batch.observations
        next_observations = batch.next_observations
        state = observations['state'].float().to(self.device)
        next_state = next_observations['state'].float().to(self.device)
        target_point = observations.get('target_point')
        command = observations.get('command')
        next_target_point = next_observations.get('target_point')
        next_command = next_observations.get('command')
        if target_point is not None:
            target_point = target_point.to(self.device)
        if command is not None:
            command = command.to(self.device)
        if next_target_point is not None:
            next_target_point = next_target_point.to(self.device)
        if next_command is not None:
            next_command = next_command.to(self.device)

        actor_base_features = batch.actor_base_features.float().to(self.device)
        critic_bev_features = batch.critic_bev_features.float().to(self.device)
        next_actor_base_features = batch.next_actor_base_features.float().to(self.device)
        next_critic_bev_features = batch.next_critic_bev_features.float().to(self.device)
        prev_pid_summaries = batch.prev_pid_summaries.float().to(self.device)
        prev_pid_summary_masks = batch.prev_pid_summary_masks.float().to(self.device)
        pid_summaries = batch.pid_summaries.float().to(self.device)
        trajectories = batch.trajectories.float().to(self.device)
        trajectories_temp = batch.trajectories_temp.float().to(self.device)
        trajectories_spat = batch.trajectories_spat.float().to(self.device)
        rewards = batch.rewards.float().to(self.device)
        dones = batch.dones.float().to(self.device)
        batch_size = trajectories.shape[0]
        next_prev_pid_masks = torch.ones_like(dones)

        with torch.no_grad():
            next_policy = self._policy_from_base_features(
                next_actor_base_features,
                next_target_point,
                next_command,
                prev_pid_summary=pid_summaries,
                prev_pid_mask=next_prev_pid_masks,
            )
            next_policy_probs = next_policy['probs']
            next_policy_log_probs = next_policy['log_probs']
            next_candidate_trajectories = next_policy['candidates_temp'].unsqueeze(0).expand(batch_size, -1, -1, -1)
            next_q1_target, next_q2_target = self.critic_target.evaluate_candidate_trajectories_from_cached(
                next_critic_bev_features,
                next_state,
                next_candidate_trajectories,
                pid_summaries,
                next_prev_pid_masks,
                next_target_point,
                next_command,
            )
            min_next_q_target = torch.min(next_q1_target, next_q2_target)
            next_soft_value = (
                next_policy_probs *
                (min_next_q_target - self.alpha.detach() * next_policy_log_probs)
            ).sum(dim=-1, keepdim=True)
            target_q = rewards + (1 - dones) * self.config.gamma * next_soft_value
            target_q = torch.clamp(target_q, min=-100, max=100)

        current_q1, current_q2 = self.critic.forward_from_cached(
            critic_bev_features,
            state,
            trajectories,
            prev_pid_summaries,
            prev_pid_summary_masks,
            target_point,
            command,
        )
        current_q1 = current_q1.float()
        current_q2 = current_q2.float()
        qf1_loss = F.mse_loss(current_q1, target_q)
        qf2_loss = F.mse_loss(current_q2, target_q)
        critic_loss = qf1_loss + qf2_loss

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        policy = self._policy_from_base_features(
            actor_base_features,
            target_point=target_point,
            command=command,
            prev_pid_summary=prev_pid_summaries,
            prev_pid_mask=prev_pid_summary_masks,
        )
        policy_probs = policy['probs']
        policy_log_probs = policy['log_probs']
        entropy = policy['entropy']
        temp_to_spat_gate = policy['spat_to_temp_gate']
        active_mode_mask = policy.get('active_mode_mask')
        candidate_trajectories = policy['candidates_temp'].unsqueeze(0).expand(batch_size, -1, -1, -1)
        spat_policy = self._spat_policy_from_base_features(
            actor_base_features,
            target_point=target_point,
            command=command,
            prev_pid_summary=prev_pid_summaries,
            prev_pid_mask=prev_pid_summary_masks,
        )
        spat_encoded = spat_policy['encoded']
        spat_policy_log_probs = spat_policy['log_probs']

        with torch.no_grad():
            q1_policy, q2_policy = self.critic.evaluate_candidate_trajectories_from_cached(
                critic_bev_features,
                state,
                candidate_trajectories,
                prev_pid_summaries,
                prev_pid_summary_masks,
                target_point,
                command,
            )
            min_q_policy = torch.min(q1_policy, q2_policy)
            soft_state_value = (
                policy_probs.detach() *
                (min_q_policy - self.alpha.detach() * policy_log_probs.detach())
            ).sum(dim=-1, keepdim=True)
            policy_top1_idx = policy_probs.argmax(dim=-1, keepdim=True)
            q_policy_top1 = min_q_policy.gather(1, policy_top1_idx).squeeze(-1)

        actor_rl_loss = (
            policy_probs * (self.alpha.detach() * policy_log_probs - min_q_policy.detach())
        ).sum(dim=-1).mean()

        temp_valid_mask = batch.temp_valid_mask.float().to(self.device).view(-1)
        spat_valid_mask = batch.spat_valid_mask.float().to(self.device).view(-1)
        temp_target = self._masked_topk_from_distance(
            self._teacher_temp_distance_batch(trajectories_temp),
            active_mode_mask,
        )
        spat_target = self._masked_topk_from_distance(
            self._teacher_spat_distance_batch(trajectories_spat),
            active_mode_mask,
        )
        temp_confidence = self._confidence_from_distance(
            temp_target['topk_distance'][:, 0],
            self.config.teacher_temp_abs_threshold,
            self.config.teacher_temp_confidence_tau,
        ) * temp_valid_mask
        spat_confidence = self._confidence_from_distance(
            spat_target['topk_distance'][:, 0],
            self.config.teacher_spat_abs_threshold,
            self.config.teacher_spat_confidence_tau,
        ) * spat_valid_mask

        def _distill_from_target(target: Dict[str, torch.Tensor], confidence: torch.Tensor, student_log_probs: torch.Tensor) -> torch.Tensor:
            selected_log_probs = student_log_probs.gather(1, target['topk_idx'])
            distill_per_sample = (
                target['topk_weight'] *
                (torch.log(target['topk_weight'].clamp(min=1e-8)) - selected_log_probs)
            ).sum(dim=-1)
            return (
                (distill_per_sample * confidence).sum() /
                confidence.sum().clamp(min=1.0)
            )

        q_teacher_top1 = min_q_policy.gather(1, temp_target['topk_idx'][:, :1]).squeeze(-1)
        q_gap_temp = q_policy_top1 - q_teacher_top1
        distill_temp_loss = _distill_from_target(temp_target, temp_confidence, policy_log_probs)
        distill_spat_loss = _distill_from_target(spat_target, spat_confidence, spat_policy_log_probs)
        effective_temp_weight = (
            float(self.config.teacher_distill_temp_weight) *
            float(self._teacher_distill_temp_multiplier)
        )
        effective_spat_weight = (
            float(self.config.teacher_distill_spat_weight) *
            float(self._teacher_distill_spat_multiplier)
        )
        distill_loss = (
            effective_temp_weight * distill_temp_loss +
            effective_spat_weight * distill_spat_loss
        )

        aux_speed_logits = self.teacher_aux_heads['speed'](spat_encoded)
        aux_progress_logits = self.teacher_aux_heads['progress'](spat_encoded)
        teacher_speed = batch.teacher_speed_bin.long().to(self.device)
        teacher_progress = batch.teacher_progress_bin.long().to(self.device)

        def _masked_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            mask = (spat_confidence > 0.0) & (labels >= 0)
            if not mask.any():
                return torch.zeros((), device=self.device)
            return F.cross_entropy(logits[mask], labels[mask])

        speed_loss = _masked_ce(aux_speed_logits, teacher_speed)
        progress_loss = _masked_ce(aux_progress_logits, teacher_progress)

        spat_reg_delta = self.spat_reg_head(spat_encoded).view(-1, int(self.config.fut_ts), 2)
        spat_anchor = self._paired_bank_spat_t[spat_target['topk_idx'][:, 0]]
        pred_spat = spat_anchor + spat_reg_delta
        reg_mask = spat_confidence > 0.0
        if reg_mask.any():
            spat_reg_point_loss = F.smooth_l1_loss(pred_spat[reg_mask], trajectories_spat[reg_mask])
            spat_reg_end_loss = F.smooth_l1_loss(pred_spat[reg_mask, -1], trajectories_spat[reg_mask, -1])
            pred_seg = pred_spat[reg_mask, 1:] - pred_spat[reg_mask, :-1]
            target_seg = trajectories_spat[reg_mask, 1:] - trajectories_spat[reg_mask, :-1]
            pred_seg = pred_seg / pred_seg.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            target_seg = target_seg / target_seg.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            spat_reg_shape_loss = F.smooth_l1_loss(pred_seg, target_seg)
        else:
            spat_reg_point_loss = torch.zeros((), device=self.device)
            spat_reg_end_loss = torch.zeros((), device=self.device)
            spat_reg_shape_loss = torch.zeros((), device=self.device)

        spat_reg_loss = (
            spat_reg_point_loss +
            float(self.config.teacher_spat_reg_end_weight) * spat_reg_end_loss +
            float(self.config.teacher_spat_reg_shape_weight) * spat_reg_shape_loss
        )
        teacher_supervision_loss = (
            distill_loss +
            float(self.config.teacher_spat_reg_weight) * spat_reg_loss
        )
        active_mode_ratio = (
            active_mode_mask.float().mean().item()
            if active_mode_mask is not None else 1.0
        )
        high_conf_mask = temp_confidence >= 0.7
        if high_conf_mask.any():
            q_gap_high_conf = q_gap_temp[high_conf_mask]
            teacher_gap_sample_count = int(q_gap_high_conf.numel())
            median_q_gap_high_conf = float(q_gap_high_conf.median().item())
            positive_q_gap_rate_high_conf = float((q_gap_high_conf > 0.0).float().mean().item())
        else:
            teacher_gap_sample_count = 0
            median_q_gap_high_conf = 0.0
            positive_q_gap_rate_high_conf = 0.0

        actor_loss = actor_rl_loss
        actor_loss = actor_loss + self._teacher_distill_scale() * teacher_supervision_loss
        actor_loss = actor_loss + float(self.config.aux_speed_weight) * speed_loss
        actor_loss = actor_loss + float(self.config.aux_progress_weight) * progress_loss

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        if self.config.learnable_temperature:
            alpha_loss = (self.log_alpha * (entropy.detach() - self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        self._soft_update_target()
        expected_q = (policy_probs.detach() * min_q_policy.detach()).sum(dim=-1, keepdim=True)
        self.update_step += 1

        return {
            'critic_q_loss': float(critic_loss.item()),
            'critic_v_loss': 0.0,
            'actor_loss': float(actor_loss.item()),
            'actor_rl_loss': float(actor_rl_loss.item()),
            'distill_loss': float(distill_loss.item()),
            'distill_temp_loss': float(distill_temp_loss.item()),
            'distill_spat_loss': float(distill_spat_loss.item()),
            'spat_reg_loss': float(spat_reg_loss.item()),
            'spat_reg_point_loss': float(spat_reg_point_loss.item()),
            'spat_reg_end_loss': float(spat_reg_end_loss.item()),
            'spat_reg_shape_loss': float(spat_reg_shape_loss.item()),
            'speed_aux_loss': float(speed_loss.item()),
            'progress_aux_loss': float(progress_loss.item()),
            'active_mode_ratio': float(active_mode_ratio),
            'teacher_phase': self._teacher_phase,
            'teacher_advantage_enabled': float(self._enable_q_teacher_advantage),
            'teacher_valid_rate': float(((temp_valid_mask > 0) & (spat_valid_mask > 0)).float().mean().item()),
            'temp_valid_rate': float((temp_confidence > 0).float().mean().item()),
            'spat_valid_rate': float((spat_confidence > 0).float().mean().item()),
            'temp_confidence': float(temp_confidence.mean().item()),
            'spat_confidence': float(spat_confidence.mean().item()),
            'spat_to_temp_gate': float(temp_to_spat_gate.mean().item()),
            'teacher_rollout_mix_prob': float(self._teacher_rollout_mix_prob()),
            'teacher_distill_scale': float(self._teacher_distill_scale()),
            'teacher_distill_temp_multiplier': float(self._teacher_distill_temp_multiplier),
            'teacher_distill_spat_multiplier': float(self._teacher_distill_spat_multiplier),
            'alpha': float(self.alpha.item()),
            'traj_entropy': float(entropy.mean().item()),
            'q_value': float(expected_q.mean().item()),
            'v_value': float(soft_state_value.mean().item()),
            'q_policy_top1_mean': float(q_policy_top1.mean().item()),
            'q_teacher_top1_mean': float(q_teacher_top1.mean().item()),
            'teacher_gap_sample_count': float(teacher_gap_sample_count),
            'median_q_gap_high_conf': float(median_q_gap_high_conf),
            'positive_q_gap_rate_high_conf': float(positive_q_gap_rate_high_conf),
        }

    def state_dict(self):
        state = super().state_dict()
        state.update({
            'critic_target': self._filtered_module_state_dict(self.critic_target),
            'shared_head_proj': self.shared_head_proj.state_dict(),
            'temp_adapter': self.temp_adapter.state_dict(),
            'spat_adapter': self.spat_adapter.state_dict(),
            'spat_reg_head': self.spat_reg_head.state_dict(),
            'spat_to_temp_proj': self.spat_to_temp_proj.state_dict(),
            'spat_to_temp_gate': self.spat_to_temp_gate.state_dict(),
            'spat_mode_score_net': self.spat_mode_score_net.state_dict(),
            'teacher_aux_heads': self.teacher_aux_heads.state_dict(),
            'rollout_step': int(self.rollout_step),
            'update_step': int(self.update_step),
        })
        return state

    def load_state_dict(self, state_dict, load_optimizers: bool = True):
        super().load_state_dict(state_dict, load_optimizers=load_optimizers)
        if 'critic_target' in state_dict:
            self.critic_target.load_state_dict(state_dict['critic_target'], strict=False)
        else:
            self.critic_target.load_state_dict(self.critic.state_dict(), strict=False)
        if 'shared_head_proj' in state_dict:
            self.shared_head_proj.load_state_dict(state_dict['shared_head_proj'], strict=False)
        if 'temp_adapter' in state_dict:
            self.temp_adapter.load_state_dict(state_dict['temp_adapter'], strict=False)
        if 'spat_adapter' in state_dict:
            self.spat_adapter.load_state_dict(state_dict['spat_adapter'], strict=False)
        if 'spat_reg_head' in state_dict:
            self.spat_reg_head.load_state_dict(state_dict['spat_reg_head'], strict=False)
        if 'spat_to_temp_proj' in state_dict:
            self.spat_to_temp_proj.load_state_dict(state_dict['spat_to_temp_proj'], strict=False)
        if 'spat_to_temp_gate' in state_dict:
            self.spat_to_temp_gate.load_state_dict(state_dict['spat_to_temp_gate'], strict=False)
        if 'spat_mode_score_net' in state_dict:
            self.spat_mode_score_net.load_state_dict(state_dict['spat_mode_score_net'], strict=False)
        if 'teacher_aux_heads' in state_dict:
            self.teacher_aux_heads.load_state_dict(state_dict['teacher_aux_heads'], strict=False)
        self.rollout_step = int(state_dict.get('rollout_step', 0))
        self.update_step = int(state_dict.get('update_step', 0))
        self._set_eval_mode()
