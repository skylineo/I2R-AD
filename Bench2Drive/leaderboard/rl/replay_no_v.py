"""
Feature replay buffer for the no-V discrete SAC variant.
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


class NoVFeatureBatch(NamedTuple):
    observations: Dict[str, torch.Tensor]
    actor_base_features: torch.Tensor
    critic_bev_features: torch.Tensor
    prev_pid_summaries: torch.Tensor
    prev_pid_summary_masks: torch.Tensor
    trajectories: torch.Tensor
    pid_summaries: torch.Tensor
    rewards: torch.Tensor
    next_observations: Dict[str, torch.Tensor]
    next_actor_base_features: torch.Tensor
    next_critic_bev_features: torch.Tensor
    dones: torch.Tensor


class NoVFeatureReplayBuffer(FeatureReplayBuffer):
    """Feature replay buffer extended with next actor-base features for discrete SAC."""

    BUFFER_KIND = 'feature_replay_no_v'

    @staticmethod
    def estimate_storage_bytes(
        capacity: int,
        state_shape: tuple,
        actor_base_shape: tuple,
        critic_bev_shape: tuple,
        trajectory_shape: tuple,
    ) -> int:
        base = FeatureReplayBuffer.estimate_storage_bytes(
            capacity,
            state_shape,
            actor_base_shape,
            critic_bev_shape,
            trajectory_shape,
        )
        extra = np.prod((capacity, *actor_base_shape)) * 4
        return int(base + extra)

    @staticmethod
    def capacity_for_storage_budget(
        max_storage_bytes: int,
        state_shape: tuple,
        actor_base_shape: tuple,
        critic_bev_shape: tuple,
        trajectory_shape: tuple,
    ) -> int:
        if max_storage_bytes <= 0:
            return 1
        bytes_per_transition = NoVFeatureReplayBuffer.estimate_storage_bytes(
            1,
            state_shape,
            actor_base_shape,
            critic_bev_shape,
            trajectory_shape,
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
        mmap_dir: str = './feature_replay_buffer_no_v_mmap',
    ):
        super().__init__(
            capacity=capacity,
            state_shape=state_shape,
            actor_base_shape=actor_base_shape,
            critic_bev_shape=critic_bev_shape,
            trajectory_shape=trajectory_shape,
            mmap_dir=mmap_dir,
        )
        self.next_actor_base_features = self._create_memmap(
            'next_actor_base_features.dat',
            (capacity, *actor_base_shape),
            np.float32,
        )

    def state_dict(self) -> Dict[str, object]:
        state = super().state_dict()
        state['buffer_kind'] = self.BUFFER_KIND
        state['schema_version'] = SCHEMA_VERSION
        return state

    def load_state_dict(self, state: Dict[str, object]) -> bool:
        if not state:
            return False
        if state.get('buffer_kind') != self.BUFFER_KIND:
            return False
        return super().load_state_dict({**state, 'buffer_kind': 'feature_replay'})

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
    ):
        write_idx = int(self.ptr)
        super().add(
            observation=observation,
            actor_base_features=actor_base_features,
            critic_bev_features=critic_bev_features,
            trajectory=trajectory,
            pid_summary=pid_summary,
            reward=reward,
            next_observation=next_observation,
            next_critic_bev_features=next_critic_bev_features,
            done=done,
            prev_pid_summary=prev_pid_summary,
        )
        self.next_actor_base_features[write_idx] = np.asarray(next_actor_base_features, dtype=np.float32)

    def _flush(self):
        super()._flush()
        self.next_actor_base_features.flush()

    def sample(self, batch_size: int, device: str = 'cuda') -> NoVFeatureBatch:
        indices = np.random.randint(0, self.size, size=batch_size)
        return NoVFeatureBatch(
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
        )
