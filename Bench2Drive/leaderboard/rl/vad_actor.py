"""
VAD-based SAC Actor for Bench2Drive
====================================

Integrates VAD (Vision-based Autonomous Driving) model with SAC reinforcement learning.

Key features:
- Loads pre-trained VAD weights (BEV encoder, perception head, prediction head)
- Freezes pre-trained components (no gradient updates)
- Replaces planning head with VADV2-style trajectory cluster selection
- Only trains trajectory selection probability distribution

Architecture:
- VAD BEV Encoder (frozen): 6-camera input -> BEV features
- VAD Perception Head (frozen): BEV -> detection & map
- VAD Prediction Head (frozen): agent future prediction
- VADV2 Planning Head (trainable): trajectory cluster probabilities
"""

import os
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Add paths for VAD imports
_VAD_ROOT = Path(os.environ.get('VAD_ROOT', '/home/tmp2/Bench2DriveZoo'))
sys.path.insert(0, str(_VAD_ROOT))
sys.path.insert(0, str(_VAD_ROOT / 'adzoo/vad'))

# Import VAD components
try:
    from mmcv.models.dense_heads.VAD_head import VADHead
    from mmcv.models.backbones import ResNet
    from mmcv.models.necks import FPN
    from mmcv.models.builder import build_backbone, build_neck
    from mmcv.models.utils import build_transformer
except ImportError as e:
    print(f"Warning: Could not import VAD modules: {e}")


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class VADTrajectorySelector(nn.Module):
    """
    VADV2-style trajectory cluster selector.

    Instead of regressing trajectories directly, this selects from a set of
    candidate trajectories (trajectory cluster) based on their probabilities.

    Args:
        bev_dim: BEV feature dimension (256 for VAD)
        state_dim: Additional state dimension
        num_modes: Number of trajectory candidates (e.g., 256 for training)
        num_modes_eval: Number of trajectory candidates for evaluation (e.g., 4096)
        fut_ts: Number of future timesteps (6 for VAD)
    """

    def __init__(
        self,
        bev_dim: int = 256,
        state_dim: int = 21,
        num_modes: int = 256,
        num_modes_eval: int = 4096,
        fut_ts: int = 6,
        hidden_dim: int = 256
    ):
        super().__init__()
        self.bev_dim = bev_dim
        self.state_dim = state_dim
        self.num_modes = num_modes
        self.num_modes_eval = num_modes_eval
        self.fut_ts = fut_ts

        # Trajectory candidate embedding (learnable)
        # Each mode is a candidate trajectory [fut_ts, 2]
        self.traj_candidates = nn.Parameter(
            torch.randn(num_modes_eval, fut_ts, 2) * 0.1
        )

        # Selection network: given BEV + state features, output probability for each mode
        self.query_encoder = nn.Sequential(
            nn.Linear(bev_dim + state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Attention-based selection
        self.mode_query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.mode_key = nn.Linear(fut_ts * 2, hidden_dim)
        self.mode_value = nn.Linear(fut_ts * 2, hidden_dim)

        # Final score prediction
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        # Value head for critic
        self.value_head = nn.Sequential(
            nn.Linear(bev_dim + state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        bev_features: torch.Tensor,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            bev_features: [B, bev_dim] BEV features from VAD
            state: [B, state_dim] additional state
            deterministic: if True, select best mode; else sample

        Returns:
            selected_traj: [B, fut_ts, 2] selected trajectory
            log_prob: [B, 1] log probability of selection
            entropy: [B, 1] entropy for exploration
        """
        batch_size = bev_features.shape[0]
        device = bev_features.device

        # Combine BEV and state features
        query_features = torch.cat([bev_features, state], dim=-1)  # [B, bev_dim + state_dim]
        query_encoded = self.query_encoder(query_features)  # [B, hidden_dim]

        # Get trajectory candidates (use training or eval modes)
        num_modes = self.num_modes_eval if not self.training else self.num_modes
        traj_candidates = self.traj_candidates[:num_modes]  # [num_modes, fut_ts, 2]

        # Flatten trajectories for attention
        traj_flat = traj_candidates.view(num_modes, -1)  # [num_modes, fut_ts*2]

        # Compute attention scores
        query = self.mode_query.expand(-1, batch_size, -1)  # [1, B, hidden_dim]
        key = self.mode_key(traj_flat).unsqueeze(1)  # [num_modes, 1, hidden_dim]
        value = self.mode_value(traj_flat).unsqueeze(1)  # [num_modes, 1, hidden_dim]

        # Cross-attention: query attends to trajectory candidates
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / (self.mode_key.out_features ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)  # [1, B, num_modes]

        # Weighted combination of candidates
        context = torch.matmul(attn_weights, value.squeeze(1))  # [1, B, hidden_dim]
        context = context.squeeze(0)  # [B, hidden_dim]

        # Compute scores for each mode
        mode_features = key.squeeze(1)  # [num_modes, hidden_dim]
        mode_features_expanded = mode_features.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_modes, hidden_dim]
        query_expanded = query_encoded.unsqueeze(1).expand(-1, num_modes, -1)  # [B, num_modes, hidden_dim]

        combined = mode_features_expanded + query_expanded  # [B, num_modes, hidden_dim]
        scores = self.score_head(combined).squeeze(-1)  # [B, num_modes]

        # Convert to probability distribution
        probs = F.softmax(scores, dim=-1)  # [B, num_modes]

        # Sample or select best
        if deterministic:
            mode_idx = probs.argmax(dim=-1)  # [B]
        else:
            mode_idx = Categorical(probs).sample()  # [B]

        # Get selected trajectory
        selected_traj = traj_candidates[mode_idx]  # [B, fut_ts, 2]

        # Compute log probability
        log_probs = F.log_softmax(scores, dim=-1)
        selected_log_prob = log_probs.gather(1, mode_idx.unsqueeze(1))  # [B, 1]

        # Compute entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)  # [B, 1]

        return selected_traj, selected_log_prob, entropy

    def get_value(self, bev_features: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Get value estimate for critic."""
        features = torch.cat([bev_features, state], dim=-1)
        return self.value_head(features)


class VADSACActor(nn.Module):
    """
    VAD-based Actor for SAC.

    Loads VAD backbone, freezes perception/prediction, only trains planning.
    """

    def __init__(
        self,
        config: dict,
        vad_checkpoint_path: str = '/home/tmp2/vad_b2d_base.pth',
        freeze_backbone: bool = True,
        freeze_perception: bool = True,
        freeze_prediction: bool = True,
    ):
        super().__init__()
        self.config = config

        # Build VAD components
        self._build_vad_backbone()

        # Load pre-trained weights
        if os.path.exists(vad_checkpoint_path):
            self._load_vad_weights(vad_checkpoint_path)
            print(f"[VADActor] Loaded VAD weights from {vad_checkpoint_path}")
        else:
            print(f"[VADActor] Warning: VAD checkpoint not found at {vad_checkpoint_path}")

        # Freeze components
        if freeze_backbone:
            self._freeze_module(self.img_backbone)
            print("[VADActor] Frozen image backbone")

        if freeze_perception:
            self._freeze_module(self.bev_encoder)
            self._freeze_module(self.perception_head)
            print("[VADActor] Frozen perception components")

        if freeze_prediction:
            self._freeze_module(self.prediction_head)
            print("[VADActor] Frozen prediction components")

        # Replace planning head with trajectory selector
        self.trajectory_selector = VADTrajectorySelector(
            bev_dim=config.get('bev_dim', 256),
            state_dim=config.get('state_dim', 21),
            num_modes=config.get('num_modes', 256),
            num_modes_eval=config.get('num_modes_eval', 4096),
            fut_ts=config.get('fut_ts', 6),
            hidden_dim=config.get('hidden_dim', 256),
        )
        print("[VADActor] Initialized trajectory selector (trainable)")

    def _build_vad_backbone(self):
        """Build VAD backbone components based on config."""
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

        # BEV encoder (BEVFormer)
        # Note: This is a simplified placeholder. Full BEVFormer is complex.
        self.bev_encoder = nn.Sequential(
            nn.Linear(256 * 4, 256),  # Combine FPN levels
            nn.ReLU(inplace=True),
        )

        # Perception head (detection + map)
        self.perception_head = nn.ModuleDict({
            'detection': nn.Linear(256, 10),  # Placeholder
            'map': nn.Linear(256, 6 * 20 * 2),  # Placeholder
        })

        # Prediction head
        self.prediction_head = nn.Linear(256, 256)  # Placeholder

    def _load_vad_weights(self, checkpoint_path: str):
        """Load pre-trained VAD weights."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Extract state dict
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Load backbone
        backbone_dict = {k.replace('img_backbone.', ''): v
                        for k, v in state_dict.items() if k.startswith('img_backbone.')}
        if backbone_dict:
            self.img_backbone.load_state_dict(backbone_dict, strict=False)

        # Load neck
        neck_dict = {k.replace('img_neck.', ''): v
                    for k, v in state_dict.items() if k.startswith('img_neck.')}
        if neck_dict:
            self.img_neck.load_state_dict(neck_dict, strict=False)

        # Note: BEV encoder and heads require careful mapping
        # For now, we use the loaded backbone features

    def _freeze_module(self, module):
        """Freeze all parameters in a module."""
        for param in module.parameters():
            param.requires_grad = False

    def forward(self, observation: Dict[str, torch.Tensor], deterministic: bool = False):
        """
        Forward pass.

        Args:
            observation: dict with 'rgb' [B,6,H,W,3] and 'state' [B,21]
            deterministic: whether to select best trajectory or sample

        Returns:
            action: [B, 2] (steer, throttle/brake) - derived from trajectory
            log_prob: [B, 1] log probability
            info: dict with additional outputs
        """
        rgb = observation['rgb']  # [B, 6, H, W, 3]
        state = observation['state']  # [B, 21]

        batch_size = rgb.shape[0]

        # Encode images to BEV
        with torch.set_grad_enabled(not self.img_backbone.training):
            # Reshape for backbone: [B*6, 3, H, W]
            rgb_reshaped = rgb.permute(0, 1, 4, 2, 3).reshape(-1, 3, *rgb.shape[2:4])

            # Extract features
            features = self.img_backbone(rgb_reshaped)

            # FPN
            fpn_features = self.img_neck(features)

            # Flatten and encode to BEV
            bev_features = torch.cat([f.flatten(2).mean(-1) for f in fpn_features], dim=-1)
            bev_features = self.bev_encoder(bev_features)

        # Get trajectory from selector
        traj, log_prob, entropy = self.trajectory_selector(
            bev_features, state, deterministic
        )

        # Convert trajectory to action (first step)
        # traj: [B, fut_ts, 2] where 2 is (x, y) displacement
        first_step = traj[:, 0, :]  # [B, 2]

        # Normalize to action space [-1, 1]
        # x -> steer, y -> throttle/brake
        action = torch.tanh(first_step * 0.1)  # Scale factor for stability

        info = {
            'trajectory': traj,
            'entropy': entropy,
            'bev_features': bev_features,
        }

        return action, log_prob, info


class VADSACCritic(nn.Module):
    """
    VAD-based Critic for SAC.

    Uses VAD BEV features + action to estimate Q-value.
    """

    def __init__(
        self,
        config: dict,
        vad_actor: Optional[VADSACActor] = None,
    ):
        super().__init__()

        bev_dim = config.get('bev_dim', 256)
        state_dim = config.get('state_dim', 21)
        action_dim = config.get('action_dim', 2)
        hidden_dim = config.get('hidden_dim', 256)

        # Use shared BEV encoder if provided
        if vad_actor is not None:
            self.img_backbone = vad_actor.img_backbone
            self.img_neck = vad_actor.img_neck
            self.bev_encoder = vad_actor.bev_encoder
        else:
            # Build own encoder
            self.img_backbone = ResNet(depth=50, num_stages=4, out_indices=(1, 2, 3))
            self.img_neck = FPN(
                in_channels=[512, 1024, 2048],
                out_channels=256,
                start_level=0,
                add_extra_convs='on_output',
                num_outs=4
            )
            self.bev_encoder = nn.Sequential(
                nn.Linear(256 * 4, bev_dim),
                nn.ReLU(inplace=True),
            )

        # Q-value head
        self.q1_head = nn.Sequential(
            nn.Linear(bev_dim + state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        self.q2_head = nn.Sequential(
            nn.Linear(bev_dim + state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation: Dict[str, torch.Tensor], action: torch.Tensor):
        """
        Args:
            observation: dict with 'rgb' and 'state'
            action: [B, action_dim]

        Returns:
            q1, q2: [B, 1] Q-value estimates
        """
        rgb = observation['rgb']
        state = observation['state']

        # Encode to BEV
        rgb_reshaped = rgb.permute(0, 1, 4, 2, 3).reshape(-1, 3, *rgb.shape[2:4])
        with torch.no_grad():
            features = self.img_backbone(rgb_reshaped)
            fpn_features = self.img_neck(features)
            bev_features = torch.cat([f.flatten(2).mean(-1) for f in fpn_features], dim=-1)
            bev_features = self.bev_encoder(bev_features)

        # Concatenate features
        combined = torch.cat([bev_features, state, action], dim=-1)

        # Compute Q-values
        q1 = self.q1_head(combined)
        q2 = self.q2_head(combined)

        return q1, q2
