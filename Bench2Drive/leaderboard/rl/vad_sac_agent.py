"""
VAD-SAC Agent
=============

Complete VAD-based SAC agent for Bench2Drive.
Uses VAD backbone (img_backbone, img_neck, bev_encoder) for both Actor and Critic,
loads pre-trained VAD weights, and freezes backbone layers.
Only the RL heads (trajectory selector for actor, Q-networks for critic) are trainable.
"""

import copy
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical

# Add VAD paths
_VAD_ROOT = Path('/home/tmp2/Bench2DriveZoo')
sys.path.insert(0, str(_VAD_ROOT))
sys.path.insert(0, str(_VAD_ROOT / 'adzoo' / 'vad'))

try:
    from mmcv.models.backbones import ResNet
    from mmcv.models.necks import FPN
except ImportError as e:
    print(f"Warning: Could not import VAD modules: {e}")
    ResNet = None
    FPN = None

from rl.vad_sac_config import VADSACConfig


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class VADImageEncoder(nn.Module):
    """
    VAD Image Encoder using ResNet50 + FPN backbone.

    Loads pre-trained VAD weights and optionally freezes layers.
    """

    def __init__(
        self,
        output_dim: int = 256,
        vad_checkpoint_path: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        if ResNet is None or FPN is None:
            raise ImportError("VAD modules not available. Cannot build VADImageEncoder.")

        self.output_dim = output_dim
        self.freeze_backbone = freeze_backbone

        # Build VAD backbone components
        self._build_backbone()

        # Load VAD weights if provided
        if vad_checkpoint_path and os.path.exists(vad_checkpoint_path):
            self._load_vad_weights(vad_checkpoint_path)

        # Freeze backbone if requested
        if freeze_backbone:
            self._freeze_backbone()
            print("[VADImageEncoder] Frozen backbone (img_backbone, img_neck, bev_encoder)")

    def _build_backbone(self):
        """Build VAD backbone components."""
        # Image backbone (ResNet50)
        self.img_backbone = ResNet(
            depth=50,
            num_stages=4,
            out_indices=(1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type='BN', requires_grad=False),
            norm_eval=True,
            style='pytorch'
        )

        # FPN neck
        self.img_neck = FPN(
            in_channels=[512, 1024, 2048],
            out_channels=256,
            start_level=0,
            add_extra_convs='on_output',
            num_outs=4,
            relu_before_extra_convs=True
        )

        # BEV encoder: projects FPN features to BEV
        # Simplified: flatten and project FPN outputs
        self.bev_encoder = nn.Sequential(
            nn.Linear(256 * 4, 512),  # 4 FPN levels * 256 channels
            nn.ReLU(inplace=True),
            nn.Linear(512, self.output_dim),
        )

    def _load_vad_weights(self, checkpoint_path: str):
        """Load pre-trained VAD weights."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint.get('state_dict', checkpoint)

            # Load img_backbone
            backbone_dict = {
                k.replace('img_backbone.', ''): v
                for k, v in state_dict.items()
                if k.startswith('img_backbone.')
            }
            if backbone_dict:
                self.img_backbone.load_state_dict(backbone_dict, strict=False)
                print(f"[VADImageEncoder] Loaded img_backbone weights")

            # Load img_neck
            neck_dict = {
                k.replace('img_neck.', ''): v
                for k, v in state_dict.items()
                if k.startswith('img_neck.')
            }
            if neck_dict:
                self.img_neck.load_state_dict(neck_dict, strict=False)
                print(f"[VADImageEncoder] Loaded img_neck weights")

            # Try to load bev_encoder (might have different name in VAD)
            bev_dict = {
                k.replace('bev_encoder.', ''): v
                for k, v in state_dict.items()
                if k.startswith('bev_encoder.') or k.startswith('pts_bbox_head.bev_encoder.')
            }
            if bev_dict:
                self.bev_encoder.load_state_dict(bev_dict, strict=False)
                print(f"[VADImageEncoder] Loaded bev_encoder weights")

            print(f"[VADImageEncoder] Successfully loaded VAD weights from {checkpoint_path}")

        except Exception as e:
            print(f"[VADImageEncoder] Warning: Could not load VAD weights: {e}")
            print("[VADImageEncoder] Continuing with random initialization")

    def _freeze_backbone(self):
        """Freeze backbone layers (img_backbone, img_neck, bev_encoder)."""
        for param in self.img_backbone.parameters():
            param.requires_grad = False
        for param in self.img_neck.parameters():
            param.requires_grad = False
        for param in self.bev_encoder.parameters():
            param.requires_grad = False

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb: [B, 6, H, W, 3] multi-camera images
        Returns:
            bev_features: [B, output_dim] BEV features
        """
        batch_size = rgb.shape[0]

        # Reshape for backbone: [B*6, 3, H, W]
        rgb_reshaped = rgb.permute(0, 1, 4, 2, 3).reshape(-1, 3, rgb.shape[2], rgb.shape[3])

        # Normalize (ImageNet normalization)
        mean = torch.tensor([123.675, 116.28, 103.53], device=rgb.device).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375], device=rgb.device).view(1, 3, 1, 1)
        rgb_normalized = (rgb_reshaped.float() - mean) / std

        # Forward through backbone
        with torch.set_grad_enabled(not self.freeze_backbone):
            features = self.img_backbone(rgb_normalized)

        # FPN
        with torch.set_grad_enabled(not self.freeze_backbone):
            fpn_features = self.img_neck(features)

        # Global average pooling on each FPN level
        pooled_features = []
        for f in fpn_features:
            # [B*6, C, H, W] -> [B*6, C]
            pooled = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
            pooled_features.append(pooled)

        # Concatenate FPN levels: [B*6, C*4]
        concat_features = torch.cat(pooled_features, dim=-1)

        # Reshape to separate cameras: [B, 6, C*4]
        concat_features = concat_features.view(batch_size, 6, -1)

        # Average across cameras: [B, C*4]
        concat_features = concat_features.mean(dim=1)

        # BEV encoder: [B, output_dim]
        bev_features = self.bev_encoder(concat_features)

        return bev_features


class SimpleImageEncoder(nn.Module):
    """Simplified image encoder for VAD (fallback if VAD modules not available)."""

    def __init__(self, image_channels: int = 18, output_dim: int = 256):
        super().__init__()
        # Simple CNN backbone
        self.conv = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, output_dim)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb: [B, 6, H, W, 3] or [B, 18, H, W]
        Returns:
            features: [B, output_dim]
        """
        # Handle input format
        if rgb.dim() == 5:
            # [B, 6, H, W, 3] -> [B, 18, H, W]
            batch_size = rgb.shape[0]
            rgb = rgb.permute(0, 1, 4, 2, 3).reshape(batch_size, -1, rgb.shape[2], rgb.shape[3])

        # Normalize
        rgb = rgb.float() / 255.0

        # Forward
        features = self.conv(rgb).flatten(1)
        return self.proj(features)


class TrajectorySelector(nn.Module):
    """
    Trajectory cluster selector (VADV2-style).

    Maintains a set of learnable trajectory candidates and outputs
    probability distribution over them.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        state_dim: int = 21,
        num_modes: int = 256,
        num_modes_eval: int = 4096,
        fut_ts: int = 6,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.num_modes = num_modes
        self.num_modes_eval = num_modes_eval
        self.fut_ts = fut_ts

        # Trajectory candidates: [num_modes_eval, fut_ts, 2]
        # Each candidate is a future trajectory (x, y) for fut_ts steps
        self.register_parameter(
            'traj_candidates',
            nn.Parameter(torch.randn(num_modes_eval, fut_ts, 2) * 0.01)
        )

        # Feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim + state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Score network: predict probability for each trajectory mode
        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim + fut_ts * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        deterministic: bool = False,
    ):
        """
        Args:
            features: [B, feature_dim]
            state: [B, state_dim]
            deterministic: if True, select best mode; else sample

        Returns:
            selected_traj: [B, fut_ts, 2]
            log_prob: [B, 1]
            entropy: [B, 1]
        """
        batch_size = features.shape[0]
        device = features.device

        # Encode features
        combined = torch.cat([features, state], dim=-1)
        encoded = self.feature_encoder(combined)  # [B, hidden_dim]

        # Get trajectory candidates
        num_modes = self.num_modes if self.training else self.num_modes_eval
        candidates = self.traj_candidates[:num_modes]  # [num_modes, fut_ts, 2]

        # Flatten candidates
        candidates_flat = candidates.view(num_modes, -1)  # [num_modes, fut_ts*2]

        # Compute scores for each candidate
        # Expand for batch computation
        encoded_expanded = encoded.unsqueeze(1).expand(-1, num_modes, -1)  # [B, num_modes, hidden_dim]
        candidates_expanded = candidates_flat.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_modes, fut_ts*2]

        # Concatenate and compute scores
        score_input = torch.cat([encoded_expanded, candidates_expanded], dim=-1)  # [B, num_modes, hidden_dim+fut_ts*2]
        scores = self.score_net(score_input).squeeze(-1)  # [B, num_modes]

        # Convert to probability distribution
        log_probs = F.log_softmax(scores, dim=-1)
        probs = log_probs.exp()

        # Sample or select best
        if deterministic:
            mode_idx = probs.argmax(dim=-1)
        else:
            mode_idx = Categorical(probs).sample()

        # Get selected trajectory
        selected_traj = candidates[mode_idx]  # [B, fut_ts, 2]

        # Get log probability of selected mode
        selected_log_prob = log_probs.gather(1, mode_idx.unsqueeze(1))

        # Compute entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)

        return selected_traj, selected_log_prob, entropy


class VADSACActor(nn.Module):
    """
    VAD-based SAC Actor.

    Uses VAD backbone (img_backbone, img_neck, bev_encoder),
    loads pre-trained VAD weights, freezes backbone,
    and only trains trajectory selection head.
    """

    def __init__(self, config: VADSACConfig):
        super().__init__()
        self.config = config

        # Image encoder (VAD backbone with pre-trained weights, frozen)
        try:
            self.image_encoder = VADImageEncoder(
                output_dim=config.bev_dim,
                vad_checkpoint_path=config.vad_checkpoint_path,
                freeze_backbone=True,  # Freeze backbone for actor
            )
            print("[VADActor] Using VADImageEncoder with pre-trained weights")
        except (ImportError, Exception) as e:
            print(f"[VADActor] Warning: Could not use VADImageEncoder: {e}")
            print("[VADActor] Falling back to SimpleImageEncoder")
            self.image_encoder = SimpleImageEncoder(
                image_channels=18,
                output_dim=config.bev_dim,
            )

        # Trajectory selector (trainable)
        self.trajectory_selector = TrajectorySelector(
            feature_dim=config.bev_dim,
            state_dim=config.state_dim,
            num_modes=config.num_modes,
            num_modes_eval=config.num_modes_eval,
            fut_ts=config.fut_ts,
            hidden_dim=config._dim_,
        )

        # Action converter: trajectory -> action
        self.action_head = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, config.action_dim),
            nn.Tanh(),
        )

    def count_trainable_params(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        observation: Dict[str, torch.Tensor],
        deterministic: bool = False,
    ):
        """
        Args:
            observation: dict with 'rgb' and 'state'
            deterministic: whether to select best trajectory

        Returns:
            action: [B, action_dim]
            log_prob: [B, 1]
            info: dict with trajectory and entropy
        """
        rgb = observation['rgb']  # [B, 6, H, W, 3]
        state = observation['state']  # [B, state_dim]

        # Encode images
        features = self.image_encoder(rgb)  # [B, bev_dim]

        # Select trajectory
        traj, log_prob, entropy = self.trajectory_selector(
            features, state, deterministic
        )

        # Convert first timestep to action
        first_step = traj[:, 0, :]  # [B, 2]
        action = self.action_head(first_step)  # [B, action_dim]

        info = {
            'trajectory': traj,
            'entropy': entropy,
        }

        return action, log_prob, info


class VADSACCritic(nn.Module):
    """
    VAD-based SAC Critic (Double Q-Network).

    Uses VAD backbone (img_backbone, img_neck, bev_encoder),
    loads pre-trained VAD weights, freezes backbone,
    and only trains Q-network heads.
    """

    def __init__(self, config: VADSACConfig):
        super().__init__()
        self.config = config

        # Image encoder (VAD backbone with pre-trained weights, frozen)
        try:
            self.image_encoder = VADImageEncoder(
                output_dim=config.bev_dim,
                vad_checkpoint_path=config.vad_checkpoint_path,
                freeze_backbone=True,  # Freeze backbone for critic
            )
            print("[VADCritic] Using VADImageEncoder with pre-trained weights")
        except (ImportError, Exception) as e:
            print(f"[VADCritic] Warning: Could not use VADImageEncoder: {e}")
            print("[VADCritic] Falling back to SimpleImageEncoder")
            self.image_encoder = SimpleImageEncoder(
                image_channels=18,
                output_dim=config.bev_dim,
            )

        # Q-networks (trainable)
        input_dim = config.bev_dim + config.state_dim + config.action_dim

        self.q1 = nn.Sequential(
            nn.Linear(input_dim, config._dim_),
            nn.ReLU(inplace=True),
            nn.Linear(config._dim_, config._dim_),
            nn.ReLU(inplace=True),
            nn.Linear(config._dim_, 1),
        )

        self.q2 = nn.Sequential(
            nn.Linear(input_dim, config._dim_),
            nn.ReLU(inplace=True),
            nn.Linear(config._dim_, config._dim_),
            nn.ReLU(inplace=True),
            nn.Linear(config._dim_, 1),
        )

    def count_trainable_params(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        observation: Dict[str, torch.Tensor],
        action: torch.Tensor,
    ):
        """
        Args:
            observation: dict with 'rgb' and 'state'
            action: [B, action_dim]

        Returns:
            q1, q2: [B, 1]
        """
        rgb = observation['rgb']
        state = observation['state']

        # Encode images
        features = self.image_encoder(rgb)  # [B, bev_dim]

        # Combine features
        combined = torch.cat([features, state, action], dim=-1)

        # Compute Q-values
        q1 = self.q1(combined)
        q2 = self.q2(combined)

        return q1, q2


class VADSACAgent:
    """
    Complete VAD-based SAC Agent.
    """

    def __init__(
        self,
        config: VADSACConfig,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create networks
        self.actor = VADSACActor(config).to(self.device)
        self.critic = VADSACCritic(config).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        # Freeze target critic
        for param in self.critic_target.parameters():
            param.requires_grad = False

        # Create optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_lr,
        )

        # Temperature parameter
        self.log_alpha = torch.tensor(
            [float(torch.log(torch.tensor(config.alpha)))],
            device=self.device,
            requires_grad=config.learnable_temperature,
        )
        self.alpha_optimizer = None
        if config.learnable_temperature:
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha],
                lr=config.alpha_lr,
            )

        print(f"[VADSACAgent] Initialized on {self.device}")
        print(f"  - Actor total params: {sum(p.numel() for p in self.actor.parameters()):,}")
        print(f"  - Actor trainable params: {sum(p.numel() for p in self.actor.parameters() if p.requires_grad):,}")
        print(f"  - Critic total params: {sum(p.numel() for p in self.critic.parameters()):,}")
        print(f"  - Critic trainable params: {sum(p.numel() for p in self.critic.parameters() if p.requires_grad):,}")

        # Verify backbone freezing
        self._verify_backbone_freezing()

    def _verify_backbone_freezing(self):
        """Verify that VAD backbones are properly frozen."""
        # Check actor backbone
        if hasattr(self.actor.image_encoder, 'img_backbone'):
            actor_backbone_frozen = all(
                not p.requires_grad for p in self.actor.image_encoder.img_backbone.parameters()
            )
            actor_neck_frozen = all(
                not p.requires_grad for p in self.actor.image_encoder.img_neck.parameters()
            )
            actor_bev_frozen = all(
                not p.requires_grad for p in self.actor.image_encoder.bev_encoder.parameters()
            )
            print(f"[VADSACAgent] Actor backbone frozen: {actor_backbone_frozen}")
            print(f"[VADSACAgent] Actor neck frozen: {actor_neck_frozen}")
            print(f"[VADSACAgent] Actor BEV encoder frozen: {actor_bev_frozen}")

        # Check critic backbone
        if hasattr(self.critic.image_encoder, 'img_backbone'):
            critic_backbone_frozen = all(
                not p.requires_grad for p in self.critic.image_encoder.img_backbone.parameters()
            )
            critic_neck_frozen = all(
                not p.requires_grad for p in self.critic.image_encoder.img_neck.parameters()
            )
            critic_bev_frozen = all(
                not p.requires_grad for p in self.critic.image_encoder.bev_encoder.parameters()
            )
            print(f"[VADSACAgent] Critic backbone frozen: {critic_backbone_frozen}")
            print(f"[VADSACAgent] Critic neck frozen: {critic_neck_frozen}")
            print(f"[VADSACAgent] Critic BEV encoder frozen: {critic_bev_frozen}")

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, observation: Dict, deterministic: bool = False):
        """Select action given observation."""
        obs_t = {
            'rgb': torch.from_numpy(observation['rgb']).unsqueeze(0).to(self.device),
            'state': torch.from_numpy(observation['state']).unsqueeze(0).to(self.device),
        }

        action, _, _ = self.actor(obs_t, deterministic)
        return action.squeeze(0).cpu().numpy()

    def update(self, batch) -> Dict[str, float]:
        """Update agent with batch of transitions."""
        critic_info = self._update_critic(batch)
        actor_info = self._update_actor(batch)
        self._soft_update_target()

        metrics = {}
        metrics.update(critic_info)
        metrics.update(actor_info)
        return metrics

    def _update_critic(self, batch):
        """Update critic networks."""
        with torch.no_grad():
            # Sample action from current policy
            next_action, next_log_prob, _ = self.actor(
                batch.next_observations, deterministic=False
            )

            # Compute target Q-value
            target_q1, target_q2 = self.critic_target(
                batch.next_observations, next_action
            )
            target_q = torch.min(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target_value = batch.rewards + (1.0 - batch.dones) * self.config.gamma * target_q

        # Compute current Q-values
        current_q1, current_q2 = self.critic(batch.observations, batch.actions)

        # Critic loss
        critic_loss = F.mse_loss(current_q1, target_value) + F.mse_loss(current_q2, target_value)

        # Update critic
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        return {
            'critic_loss': float(critic_loss.detach().cpu()),
            'q1_mean': float(current_q1.mean().detach().cpu()),
            'q2_mean': float(current_q2.mean().detach().cpu()),
        }

    def _update_actor(self, batch):
        """Update actor network."""
        # Sample action and get log probability
        action, log_prob, info = self.actor(batch.observations, deterministic=False)

        # Compute Q-value
        q1, q2 = self.critic(batch.observations, action)
        q = torch.min(q1, q2)

        # Actor loss (maximize Q - alpha * log_prob)
        actor_loss = (self.alpha.detach() * log_prob - q).mean()

        # Update actor
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        metrics = {
            'actor_loss': float(actor_loss.detach().cpu()),
            'alpha': float(self.alpha.detach().cpu()),
            'entropy': float((-log_prob).mean().detach().cpu()),
            'traj_entropy': float(info['entropy'].mean().detach().cpu()),
        }

        # Update temperature
        if self.alpha_optimizer is not None:
            alpha_loss = -(self.log_alpha * (log_prob + self.config.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            metrics['alpha_loss'] = float(alpha_loss.detach().cpu())

        return metrics

    def _soft_update_target(self):
        """Soft update target critic."""
        tau = self.config.tau
        for target_param, param in zip(
            self.critic_target.parameters(),
            self.critic.parameters()
        ):
            target_param.data.mul_(1.0 - tau)
            target_param.data.add_(tau * param.data)

    def state_dict(self):
        """Get state dict for checkpointing."""
        return {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict() if self.alpha_optimizer else None,
        }

    def load_state_dict(self, state_dict):
        """Load from state dict."""
        self.actor.load_state_dict(state_dict['actor'])
        self.critic.load_state_dict(state_dict['critic'])
        self.critic_target.load_state_dict(state_dict['critic_target'])
        self.log_alpha.data.copy_(state_dict['log_alpha'].to(self.device))
        self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
        if self.alpha_optimizer and state_dict.get('alpha_optimizer'):
            self.alpha_optimizer.load_state_dict(state_dict['alpha_optimizer'])
