"""
Teacher-distillation replay buffer for paired-bank experiments.
"""

from typing import Dict, NamedTuple, Optional

import numpy as np
import torch

from rl.replay import (
    FeatureReplayBuffer,
    SCHEMA_VERSION,
    _column_tensor_from_storage,
    _tensor_from_storage,
)


class TeacherFeatureBatch(NamedTuple):
    observations: Dict[str, torch.Tensor]
    actor_base_features: torch.Tensor
    critic_bev_features: torch.Tensor
    prev_pid_summaries: torch.Tensor
    prev_pid_summary_masks: torch.Tensor
    trajectories: torch.Tensor
    trajectories_temp: torch.Tensor
    trajectories_spat: torch.Tensor
    mode_idx: torch.Tensor
    pid_summaries: torch.Tensor
    rewards: torch.Tensor
    next_observations: Dict[str, torch.Tensor]
    next_actor_base_features: torch.Tensor
    next_critic_bev_features: torch.Tensor
    dones: torch.Tensor
    teacher_topk_idx: torch.Tensor
    teacher_topk_weight: torch.Tensor
    temp_valid_mask: torch.Tensor
    spat_valid_mask: torch.Tensor
    teacher_speed_bin: torch.Tensor
    teacher_progress_bin: torch.Tensor


class TeacherFeatureReplayBuffer(FeatureReplayBuffer):
    """Feature replay buffer extended with teacher annotations and paired trajectories."""

    BUFFER_KIND = 'teacher_feature_replay'

    @staticmethod
    def estimate_storage_bytes(
        capacity: int,
        state_shape: tuple,
        actor_base_shape: tuple,
        critic_bev_shape: tuple,
        trajectory_shape: tuple,
        teacher_topk: int = 8,
    ) -> int:
        base = FeatureReplayBuffer.estimate_storage_bytes(
            capacity,
            state_shape,
            actor_base_shape,
            critic_bev_shape,
            trajectory_shape,
        )
        extra = (
            np.prod((capacity, *actor_base_shape)) * 4 +  # next actor base features
            np.prod((capacity, *trajectory_shape)) * 4 +  # temp trajectories
            np.prod((capacity, *trajectory_shape)) * 4 +  # spat trajectories
            capacity * 4 +  # mode idx
            capacity * teacher_topk * 4 +  # topk idx
            capacity * teacher_topk * 4 +  # topk weight
            capacity * 4 * 2 +  # temp/spat valid masks
            capacity * 4 * 2  # coarse labels
        )
        return int(base + extra)

    @staticmethod
    def capacity_for_storage_budget(
        max_storage_bytes: int,
        state_shape: tuple,
        actor_base_shape: tuple,
        critic_bev_shape: tuple,
        trajectory_shape: tuple,
        teacher_topk: int = 8,
    ) -> int:
        if max_storage_bytes <= 0:
            return 1
        bytes_per_transition = TeacherFeatureReplayBuffer.estimate_storage_bytes(
            1,
            state_shape,
            actor_base_shape,
            critic_bev_shape,
            trajectory_shape,
            teacher_topk=teacher_topk,
        )
        if bytes_per_transition <= 0:
            return 1
        return max(1, int(max_storage_bytes // bytes_per_transition))

    def __init__(
        self,
        capacity: int,
        state_shape: tuple,
        actor_base_shape: tuple,
        critic_bev_shape: tuple,
        trajectory_shape: tuple,
        teacher_topk: int = 8,
        mmap_dir: str = './teacher_feature_replay_buffer_mmap',
    ):
        self.teacher_topk = int(teacher_topk)
        super().__init__(
            capacity=capacity,
            state_shape=state_shape,
            actor_base_shape=actor_base_shape,
            critic_bev_shape=critic_bev_shape,
            trajectory_shape=trajectory_shape,
            mmap_dir=mmap_dir,
        )
        self.trajectories_temp = self._create_memmap('trajectories_temp.dat', (capacity, *trajectory_shape), np.float32)
        self.trajectories_spat = self._create_memmap('trajectories_spat.dat', (capacity, *trajectory_shape), np.float32)
        self.mode_idx = self._create_memmap('mode_idx.dat', (capacity,), np.int32)
        self.next_actor_base_features = self._create_memmap(
            'next_actor_base_features.dat',
            (capacity, *actor_base_shape),
            np.float32,
        )
        self.teacher_topk_idx = self._create_memmap('teacher_topk_idx.dat', (capacity, self.teacher_topk), np.int32)
        self.teacher_topk_weight = self._create_memmap('teacher_topk_weight.dat', (capacity, self.teacher_topk), np.float32)
        self.temp_valid_mask = self._create_memmap('temp_valid_mask.dat', (capacity,), np.float32)
        self.spat_valid_mask = self._create_memmap('spat_valid_mask.dat', (capacity,), np.float32)
        self.teacher_speed_bin = self._create_memmap('teacher_speed_bin.dat', (capacity,), np.int32)
        self.teacher_progress_bin = self._create_memmap('teacher_progress_bin.dat', (capacity,), np.int32)

    def state_dict(self) -> Dict[str, object]:
        state = super().state_dict()
        state.update({
            'buffer_kind': self.BUFFER_KIND,
            'teacher_topk': int(self.teacher_topk),
            'schema_version': SCHEMA_VERSION,
        })
        return state

    def load_state_dict(self, state: Dict[str, object]) -> bool:
        if not state:
            return False
        schema_version = int(state.get('schema_version', 0))
        if schema_version != SCHEMA_VERSION:
            print(f"[TeacherFeatureReplayBuffer] Schema mismatch: found {schema_version}, expected {SCHEMA_VERSION}")
            return False
        if state.get('buffer_kind') != self.BUFFER_KIND:
            print(
                f"[TeacherFeatureReplayBuffer] Buffer-kind mismatch: found {state.get('buffer_kind')}, "
                f"expected {self.BUFFER_KIND}"
            )
            return False
        if int(state.get('teacher_topk', self.teacher_topk)) != self.teacher_topk:
            print(
                f"[TeacherFeatureReplayBuffer] teacher_topk mismatch: found {state.get('teacher_topk')}, "
                f"expected {self.teacher_topk}"
            )
            return False
        saved_capacity = int(state.get('capacity', self.capacity))
        if saved_capacity != self.capacity:
            print(
                f"[TeacherFeatureReplayBuffer] Capacity mismatch: found {saved_capacity}, "
                f"expected {self.capacity}"
            )
            return False
        if tuple(state.get('state_shape', self.state_shape)) != tuple(self.state_shape):
            print("[TeacherFeatureReplayBuffer] State-shape mismatch")
            return False
        if tuple(state.get('actor_base_shape', self.actor_base_shape)) != tuple(self.actor_base_shape):
            print("[TeacherFeatureReplayBuffer] Actor-base shape mismatch")
            return False
        if tuple(state.get('critic_bev_shape', self.critic_bev_shape)) != tuple(self.critic_bev_shape):
            print("[TeacherFeatureReplayBuffer] Critic-BEV shape mismatch")
            return False
        if tuple(state.get('trajectory_shape', self.trajectory_shape)) != tuple(self.trajectory_shape):
            print("[TeacherFeatureReplayBuffer] Trajectory-shape mismatch")
            return False
        saved_signature = state.get('training_signature')
        if self.training_signature is not None and saved_signature != self.training_signature:
            print(
                f"[TeacherFeatureReplayBuffer] Training-signature mismatch: found {saved_signature}, "
                f"expected {self.training_signature}"
            )
            return False
        ptr = int(state.get('ptr', 0))
        size = int(state.get('size', 0))
        if size < 0 or size > self.capacity:
            print(f"[TeacherFeatureReplayBuffer] Invalid size in state: {size}")
            return False
        if ptr < 0 or ptr >= self.capacity:
            print(f"[TeacherFeatureReplayBuffer] Invalid ptr in state: {ptr}")
            return False
        self.ptr = ptr
        self.size = size
        print(f"[TeacherFeatureReplayBuffer] State loaded: ptr={self.ptr}, size={self.size}")
        return True

    def add(
        self,
        observation: Dict[str, np.ndarray],
        actor_base_features: np.ndarray,
        critic_bev_features: np.ndarray,
        trajectory: np.ndarray,
        pid_summary: np.ndarray,
        reward: float,
        next_observation: Dict[str, np.ndarray],
        next_actor_base_features: np.ndarray,
        next_critic_bev_features: np.ndarray,
        done: bool,
        prev_pid_summary: Optional[np.ndarray] = None,
        trajectory_temp: Optional[np.ndarray] = None,
        trajectory_spat: Optional[np.ndarray] = None,
        mode_idx: int = -1,
        teacher_topk_idx: Optional[np.ndarray] = None,
        teacher_topk_weight: Optional[np.ndarray] = None,
        temp_valid_mask: float = 0.0,
        spat_valid_mask: float = 0.0,
        teacher_speed_bin: int = -1,
        teacher_progress_bin: int = -1,
    ):
        write_idx = int(self.ptr)
        if trajectory_spat is None:
            trajectory_spat = trajectory
        if trajectory_temp is None:
            trajectory_temp = trajectory

        super().add(
            observation=observation,
            actor_base_features=actor_base_features,
            critic_bev_features=critic_bev_features,
            trajectory=np.asarray(trajectory, dtype=np.float32),
            pid_summary=pid_summary,
            reward=reward,
            next_observation=next_observation,
            next_critic_bev_features=next_critic_bev_features,
            done=done,
            prev_pid_summary=prev_pid_summary,
        )

        self.next_actor_base_features[write_idx] = np.asarray(next_actor_base_features, dtype=np.float32)
        self.trajectories_temp[write_idx] = np.asarray(trajectory_temp, dtype=np.float32)
        self.trajectories_spat[write_idx] = np.asarray(trajectory_spat, dtype=np.float32)
        self.mode_idx[write_idx] = int(mode_idx)
        if teacher_topk_idx is None:
            self.teacher_topk_idx[write_idx] = np.full((self.teacher_topk,), -1, dtype=np.int32)
        else:
            idx_value = np.full((self.teacher_topk,), -1, dtype=np.int32)
            src = np.asarray(teacher_topk_idx, dtype=np.int32).reshape(-1)
            idx_value[: min(len(src), self.teacher_topk)] = src[: self.teacher_topk]
            self.teacher_topk_idx[write_idx] = idx_value

        if teacher_topk_weight is None:
            self.teacher_topk_weight[write_idx] = np.zeros((self.teacher_topk,), dtype=np.float32)
        else:
            weight_value = np.zeros((self.teacher_topk,), dtype=np.float32)
            src = np.asarray(teacher_topk_weight, dtype=np.float32).reshape(-1)
            weight_value[: min(len(src), self.teacher_topk)] = src[: self.teacher_topk]
            self.teacher_topk_weight[write_idx] = weight_value

        self.temp_valid_mask[write_idx] = float(temp_valid_mask)
        self.spat_valid_mask[write_idx] = float(spat_valid_mask)
        self.teacher_speed_bin[write_idx] = int(teacher_speed_bin)
        self.teacher_progress_bin[write_idx] = int(teacher_progress_bin)

        if write_idx % 100 == 0:
            self._flush()

    def _flush(self):
        super()._flush()
        self.next_actor_base_features.flush()
        self.trajectories_temp.flush()
        self.trajectories_spat.flush()
        self.mode_idx.flush()
        self.teacher_topk_idx.flush()
        self.teacher_topk_weight.flush()
        self.temp_valid_mask.flush()
        self.spat_valid_mask.flush()
        self.teacher_speed_bin.flush()
        self.teacher_progress_bin.flush()

    def sample(self, batch_size: int, device: str = 'cuda') -> TeacherFeatureBatch:
        indices = np.random.randint(0, self.size, size=batch_size)
        return TeacherFeatureBatch(
            observations={
                'state': _tensor_from_storage(self.states, indices, device, torch.float32),
                'target_point': _tensor_from_storage(self.target_points, indices, device, torch.float32),
                'command': _tensor_from_storage(self.commands, indices, device, torch.long),
            },
            actor_base_features=_tensor_from_storage(self.actor_base_features, indices, device, torch.float32),
            critic_bev_features=_tensor_from_storage(self.critic_bev_features, indices, device, torch.float32),
            prev_pid_summaries=_tensor_from_storage(self.prev_pid_summaries, indices, device, torch.float32),
            prev_pid_summary_masks=_tensor_from_storage(self.prev_pid_summary_masks, indices, device, torch.float32),
            trajectories=_tensor_from_storage(self.trajectories, indices, device, torch.float32),
            trajectories_temp=_tensor_from_storage(self.trajectories_temp, indices, device, torch.float32),
            trajectories_spat=_tensor_from_storage(self.trajectories_spat, indices, device, torch.float32),
            mode_idx=_tensor_from_storage(self.mode_idx, indices, device, torch.long),
            pid_summaries=_tensor_from_storage(self.pid_summaries, indices, device, torch.float32),
            rewards=_column_tensor_from_storage(self.rewards, indices, device, torch.float32),
            next_observations={
                'state': _tensor_from_storage(self.next_states, indices, device, torch.float32),
                'target_point': _tensor_from_storage(self.next_target_points, indices, device, torch.float32),
                'command': _tensor_from_storage(self.next_commands, indices, device, torch.long),
            },
            next_actor_base_features=_tensor_from_storage(self.next_actor_base_features, indices, device, torch.float32),
            next_critic_bev_features=_tensor_from_storage(self.next_critic_bev_features, indices, device, torch.float32),
            dones=_column_tensor_from_storage(self.dones, indices, device, torch.float32),
            teacher_topk_idx=_tensor_from_storage(self.teacher_topk_idx, indices, device, torch.long),
            teacher_topk_weight=_tensor_from_storage(self.teacher_topk_weight, indices, device, torch.float32),
            temp_valid_mask=_column_tensor_from_storage(self.temp_valid_mask, indices, device, torch.float32),
            spat_valid_mask=_column_tensor_from_storage(self.spat_valid_mask, indices, device, torch.float32),
            teacher_speed_bin=_tensor_from_storage(self.teacher_speed_bin, indices, device, torch.long),
            teacher_progress_bin=_tensor_from_storage(self.teacher_progress_bin, indices, device, torch.long),
        )
