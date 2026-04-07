"""
No-V discrete SAC variant for the main VAD trajectory-selection agent.
"""

import copy
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from rl.vad_sac_agent_v2 import VADSACAgentV2


class VADSACAgentNoV(VADSACAgentV2):
    """Pure discrete SAC variant that uses twin Q + target Q, without a V network."""

    def __init__(self, config, device: Optional[torch.device] = None):
        super().__init__(config, device=device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for param in self.critic_target.parameters():
            param.requires_grad = False

        del self.vf
        del self.vf_target
        self.vf_optimizer = None

        self._set_eval_mode()

    def _set_eval_mode(self) -> None:
        self.vad_model.eval()
        self.backbone.eval()
        self.actor.eval()
        self.critic.eval()
        self.critic_target.eval()

    def _set_train_mode(self) -> None:
        self.vad_model.eval()
        self.backbone.eval()
        self.actor.train()
        self.critic.train()
        self.critic_target.eval()

    def _soft_update_target(self):
        tau = self.config.tau
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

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
        rewards = batch.rewards.float().to(self.device)
        dones = batch.dones.float().to(self.device)
        batch_size = trajectories.shape[0]
        next_prev_pid_masks = torch.ones_like(dones)

        with torch.no_grad():
            next_policy_candidates, next_policy_log_probs, next_policy_probs, _ = self.actor.policy_distribution_from_base_features(
                next_actor_base_features,
                target_point=next_target_point,
                command=next_command,
                prev_pid_summary=pid_summaries,
                prev_pid_mask=next_prev_pid_masks,
            )
            next_candidate_trajectories = next_policy_candidates.unsqueeze(0).expand(batch_size, -1, -1, -1)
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

        policy_candidates, policy_log_probs, policy_probs, entropy = self.actor.policy_distribution_from_base_features(
            actor_base_features,
            target_point=target_point,
            command=command,
            prev_pid_summary=prev_pid_summaries,
            prev_pid_mask=prev_pid_summary_masks,
        )
        candidate_trajectories = policy_candidates.unsqueeze(0).expand(batch_size, -1, -1, -1)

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

        actor_loss = (
            policy_probs * (self.alpha.detach() * policy_log_probs - min_q_policy.detach())
        ).sum(dim=-1).mean()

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
        soft_value = (
            policy_probs.detach() *
            (min_q_policy.detach() - self.alpha.detach() * policy_log_probs.detach())
        ).sum(dim=-1, keepdim=True)

        return {
            'critic_q_loss': float(critic_loss.item()),
            'critic_v_loss': 0.0,
            'actor_loss': float(actor_loss.item()),
            'alpha': float(self.alpha.item()),
            'traj_entropy': float(entropy.mean().item()),
            'q_value': float(expected_q.mean().item()),
            'v_value': float(soft_value.mean().item()),
        }

    def state_dict(self):
        return {
            'actor': self._filtered_module_state_dict(self.actor),
            'critic': self._filtered_module_state_dict(self.critic),
            'critic_target': self._filtered_module_state_dict(self.critic_target),
            'log_alpha': self.log_alpha.detach().cpu(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict() if self.alpha_optimizer is not None else None,
        }

    def load_state_dict(self, state_dict, load_optimizers: bool = True):
        self.actor.load_state_dict(state_dict['actor'], strict=False)
        self.critic.load_state_dict(state_dict['critic'], strict=False)
        if 'critic_target' in state_dict:
            self.critic_target.load_state_dict(state_dict['critic_target'], strict=False)
        else:
            self.critic_target.load_state_dict(state_dict['critic'], strict=False)
        if 'log_alpha' in state_dict:
            self.log_alpha.data.copy_(state_dict['log_alpha'].to(self.device))

        if load_optimizers and 'actor_optimizer' in state_dict:
            self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
            self._optimizer_to_device(self.actor_optimizer)
        if load_optimizers and 'critic_optimizer' in state_dict:
            self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
            self._optimizer_to_device(self.critic_optimizer)
        if load_optimizers and self.alpha_optimizer is not None and state_dict.get('alpha_optimizer') is not None:
            self.alpha_optimizer.load_state_dict(state_dict['alpha_optimizer'])
            self._optimizer_to_device(self.alpha_optimizer)

        self._set_eval_mode()
