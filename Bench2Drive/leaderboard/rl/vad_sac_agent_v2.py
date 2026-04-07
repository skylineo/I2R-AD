"""
VAD-SAC Agent V2 - Using Original VAD Components
================================================

Directly uses VAD model components to leverage pre-trained weights:
- Actor: Uses VADHead.forward() (lines 506-708) for perception + prediction + planning
- Critic: Uses VADHead.forward() up to line 555 (BEV features) + value head
- Feature extraction: Uses VAD.extract_feat() (lines 243-253 equivalent)

Only trainable parts:
- Actor: Trajectory selection head (replaces ego_fut_decoder)
- Critic: Q-value heads
"""

import copy
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Add VAD paths
_VAD_ROOT = Path('/home/tmp2/Bench2DriveZoo')
_TRAJ_CANDIDATES_PATH = (
    Path('/home/tmp2/Bench2Drive/leaderboard/rl') /
    'fps_sampled_4096_last_point_trajectories_balanced_center1152_turn1472_fulltrajfps.npy'
)
sys.path.insert(0, str(_VAD_ROOT))
sys.path.insert(0, str(_VAD_ROOT / 'adzoo' / 'vad'))

try:
    from mmcv.models.dense_heads.VAD_head import VADHead, inverse_sigmoid
    from mmcv.models.detectors.VAD import VAD
    from mmcv.core.bbox import get_box_type
    from mmcv import Config
    from mmcv.datasets.pipelines import Compose
except ImportError as e:
    print(f"Warning: Could not import VAD modules: {e}")
    VADHead = None
    VAD = None
    get_box_type = None

from rl.vad_sac_config import VADSACConfig

PID_PREV_SUMMARY_DIM = 7
PID_PREV_INPUT_DIM = PID_PREV_SUMMARY_DIM + 1
PID_PLAN_SUMMARY_DIM = 5
PID_BRAKE_SPEED = 0.4
PID_BRAKE_RATIO = 1.1
PID_CLIP_DELTA = 0.25
PID_AIM_DIST = 4.0
PID_ANGLE_THRESH = 0.3
PID_DIST_THRESH = 10.0


def extract_pid_plan_summary(trajectory: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """Approximate the stateless part of the PID translation for a trajectory."""
    if trajectory.dim() == 3:
        traj = trajectory
        speed_expanded = speed.view(speed.shape[0], 1)
        reshape_prefix = trajectory.shape[:-2]
    elif trajectory.dim() == 4:
        batch_size, num_modes = trajectory.shape[:2]
        traj = trajectory.reshape(batch_size * num_modes, trajectory.shape[2], trajectory.shape[3])
        speed_expanded = speed.view(batch_size, 1).expand(-1, num_modes).reshape(-1, 1)
        reshape_prefix = trajectory.shape[:-2]
    else:
        raise ValueError(f'Unsupported trajectory shape for PID summary: {trajectory.shape}')

    num_pairs = max(1, traj.shape[1] - 1)
    deltas = traj[:, 1:] - traj[:, :-1]
    desired_speed = torch.linalg.norm(deltas, dim=-1).mean(dim=-1) * 2.0

    midpoints = (traj[:, 1:] + traj[:, :-1]) * 0.5
    midpoint_norms = torch.linalg.norm(midpoints, dim=-1)
    aim_indices = torch.argmin(torch.abs(midpoint_norms - PID_AIM_DIST), dim=-1)
    batch_idx = torch.arange(traj.shape[0], device=traj.device)
    aim = traj[batch_idx, aim_indices]
    aim_last = traj[:, -1] - traj[:, -2]
    target = traj[:, 1] if traj.shape[1] > 1 else traj[:, 0]

    angle = torch.rad2deg(torch.tensor(np.pi / 2, device=traj.device) - torch.atan2(aim[:, 1], aim[:, 0])) / 90.0
    angle_last = torch.rad2deg(torch.tensor(np.pi / 2, device=traj.device) - torch.atan2(aim_last[:, 1], aim_last[:, 0])) / 90.0
    angle_target = torch.rad2deg(torch.tensor(np.pi / 2, device=traj.device) - torch.atan2(target[:, 1], target[:, 0])) / 90.0

    use_target = torch.abs(angle_target) < torch.abs(angle)
    use_target = use_target | (
        (torch.abs(angle_target - angle_last) > PID_ANGLE_THRESH) &
        (target[:, 1] < PID_DIST_THRESH)
    )
    angle_final = torch.where(use_target, angle_target, angle)

    safe_desired_speed = torch.clamp(desired_speed, min=1e-3)
    speed_scalar = speed_expanded.squeeze(-1)
    brake = (desired_speed < PID_BRAKE_SPEED) | ((speed_scalar / safe_desired_speed) > PID_BRAKE_RATIO)
    delta = torch.clamp(desired_speed - speed_scalar, 0.0, PID_CLIP_DELTA)

    summary = torch.stack(
        [
            desired_speed,
            angle_final,
            angle_target,
            delta,
            brake.float(),
        ],
        dim=-1,
    )
    return summary.view(*reshape_prefix, PID_PLAN_SUMMARY_DIM)


def build_prev_pid_input(
    prev_pid_summary: Optional[torch.Tensor],
    prev_pid_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a masked controller-history input shared by actor/critic/value."""
    if prev_pid_summary is None:
        summary = torch.zeros(batch_size, PID_PREV_SUMMARY_DIM, device=device)
    else:
        summary = prev_pid_summary.float().to(device)
        if summary.dim() == 1:
            summary = summary.unsqueeze(0)

    if prev_pid_mask is None:
        if prev_pid_summary is None:
            mask = torch.zeros(batch_size, 1, device=device)
        else:
            mask = torch.ones(batch_size, 1, device=device)
    else:
        mask = prev_pid_mask.float().to(device)
        if mask.dim() == 0:
            mask = mask.view(1, 1).expand(batch_size, 1)
        elif mask.dim() == 1:
            mask = mask.unsqueeze(1)
        elif mask.dim() > 2:
            mask = mask.view(batch_size, 1)

    return torch.cat([summary, mask], dim=-1)


class FrozenSubmoduleMixin:
    """Keep explicitly frozen submodules in eval mode even when parents train."""

    _frozen_submodules: Tuple[nn.Module, ...] = ()

    def _keep_frozen_submodules_eval(self) -> None:
        for submodule in self._frozen_submodules:
            if submodule is not None:
                submodule.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._keep_frozen_submodules_eval()
        return self


class VADBackboneWrapper(FrozenSubmoduleMixin, nn.Module):
    """
    Wrapper around VAD model to extract mlvl_feats and prev_bev.
    Uses VAD.extract_feat() and obtains history BEV.
    """

    def __init__(self, vad_model: VAD):
        super().__init__()
        self.vad_model = vad_model
        self._frozen_submodules = (self.vad_model,)

        # Freeze all parameters
        for param in self.parameters():
            param.requires_grad = False
        self._keep_frozen_submodules_eval()

    def forward(
        self,
        img: torch.Tensor,
        img_metas: list,
        prev_bev: Optional[torch.Tensor] = None
    ) -> Tuple[list, torch.Tensor]:
        """
        Extract multi-level features and new prev_bev.

        Args:
            img: [B, num_cams, C, H, W] - multi-camera input
            img_metas: list of dicts
            prev_bev: [B, H*W, C] previous BEV features (None for first frame)

        Returns:
            mlvl_feats: list of [B, N, C, H, W] multi-level features
            new_prev_bev: [B, H*W, C] new BEV features for next frame
        """
        with torch.no_grad():
            # img should be [B, num_cams, C, H, W]
            if img.dim() == 4:
                # Add batch dimension if missing: [num_cams, C, H, W] -> [1, num_cams, C, H, W]
                img = img.unsqueeze(0)

            # Extract current features
            mlvl_feats = self.vad_model.extract_img_feat(img, img_metas)

            # Extract BEV features (same as VAD.simple_test_pts does)
            # This computes new_prev_bev from current image and prev_bev
            new_prev_bev = self.vad_model.pts_bbox_head(
                mlvl_feats,
                img_metas,
                prev_bev=prev_bev,
                only_bev=True
            )

        return mlvl_feats, new_prev_bev


class VADRLActor(FrozenSubmoduleMixin, nn.Module):
    """
    VAD-based SAC Actor using original VADHead.

    Uses VADHead.forward() (lines 506-708) for perception + prediction,
    then replaces ego_fut_decoder with trajectory selection.
    """

    def __init__(
        self,
        vad_head: VADHead,
        config: VADSACConfig,
        traj_candidates_path: Optional[str] = None,
    ):
        super().__init__()
        self.vad_head = vad_head
        self.config = config
        self._frozen_submodules = (self.vad_head,)

        # Store original ego_fut_decoder output dimension
        self.ego_feat_dim = self.vad_head.embed_dims * 2
        if self.vad_head.ego_lcf_feat_idx is not None:
            self.ego_feat_dim += len(self.vad_head.ego_lcf_feat_idx)

        # Replace ego_fut_decoder with dummy that returns zeros (we don't use its output)
        # The original decoder is not deleted to avoid errors in VADHead.forward()
        if hasattr(self.vad_head, 'ego_fut_decoder'):
            # The original output dimension is ego_fut_mode * fut_ts * 2
            output_dim = self.vad_head.ego_fut_mode * self.vad_head.fut_ts * 2
            # Create a dummy module that returns zeros of the expected shape
            self.vad_head.ego_fut_decoder = nn.Sequential(
                nn.Linear(self.ego_feat_dim, self.ego_feat_dim),
                nn.ReLU(),
                nn.Linear(self.ego_feat_dim, output_dim),
            )
            # Initialize to output zeros (so it doesn't affect training)
            for m in self.vad_head.ego_fut_decoder.modules():
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)

        # Load trajectory candidates
        self.num_traj_modes = config.num_modes
        self.num_traj_modes_eval = config.num_modes_eval

        if traj_candidates_path and os.path.exists(traj_candidates_path):
            import numpy as np
            candidates = np.load(traj_candidates_path)
            if candidates.shape[0] >= config.num_modes_eval:
                candidates = candidates[:config.num_modes_eval]
            # Interpolate to match fut_ts if needed
            if candidates.shape[1] != self.vad_head.fut_ts:
                old_ts = np.linspace(0, 1, candidates.shape[1])
                new_ts = np.linspace(0, 1, self.vad_head.fut_ts)
                new_candidates = np.zeros((candidates.shape[0], self.vad_head.fut_ts, 2))
                for i in range(candidates.shape[0]):
                    for j in range(2):
                        new_candidates[i, :, j] = np.interp(new_ts, old_ts, candidates[i, :, j])
                candidates = new_candidates
            # Keep as numpy array to stay on CPU during exploration
            self._traj_candidates_numpy = candidates.astype(np.float32)
            # Also register as buffer for state_dict saving/loading
            self.register_buffer('_traj_candidates',
                torch.from_numpy(candidates).float(),
                persistent=True
            )
        else:
            # Keep as numpy array to stay on CPU during exploration
            self._traj_candidates_numpy = np.random.randn(
                config.num_modes_eval, self.vad_head.fut_ts, 2
            ).astype(np.float32) * 0.01
            self.register_buffer('_traj_candidates',
                torch.from_numpy(self._traj_candidates_numpy),
                persistent=True
            )

        # Navigation information encoders (refer to VADv2_head.py)
        # Target point (near_node) encoder: projects 2D target point to feature space
        self.target_point_encoder = nn.Sequential(
            nn.Linear(2, self.vad_head.embed_dims),
            nn.LayerNorm(self.vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )

        # Command (near_command) encoder: projects one-hot command to feature space
        # Commands: [VOID, LEFT, RIGHT, STRAIGHT, LANEFOLLOW, CHANGELANELEFT, CHANGELANERIGHT] = 7 types
        # But VAD uses 6 classes (excluding VOID), values 1-6
        self.command_encoder = nn.Sequential(
            nn.Linear(6, self.vad_head.embed_dims),  # 6 command types
            nn.LayerNorm(self.vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.prev_pid_encoder = nn.Sequential(
            nn.Linear(PID_PREV_INPUT_DIM, self.vad_head.embed_dims),
            nn.LayerNorm(self.vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )

        # Trajectory selection network - now includes navigation features
        # Input: ego_feat + target_point_feat + command_feat + prev_pid_feat
        nav_feat_dim = self.ego_feat_dim + self.vad_head.embed_dims * 3
        self.mode_feature_encoder = nn.Sequential(
            nn.Linear(nav_feat_dim, config._dim_),
            nn.LayerNorm(config._dim_),
            nn.ReLU(inplace=True),
        )

        self.mode_score_net = nn.Sequential(
            nn.Linear(config._dim_ + self.vad_head.fut_ts * 2, config._dim_),
            nn.ReLU(inplace=True),
            nn.Linear(config._dim_, 1),
        )

        # Initialize trajectory selection network to output near-zero scores initially
        # This ensures more uniform trajectory selection at the start
        for m in self.mode_score_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

        # No action converter - directly output trajectory waypoints
        # Selected trajectory from candidates: [B, fut_ts, 2]

        # Freeze VAD head components (only train trajectory selection)
        self._freeze_vad_head()
        self._keep_frozen_submodules_eval()

    def _freeze_vad_head(self):
        """Freeze all VADHead parameters except trajectory selection."""
        for name, param in self.vad_head.named_parameters():
            # Only trajectory selection parts are trainable
            if 'mode_feature_encoder' not in name and 'mode_score_net' not in name and 'traj_candidates' not in name:
                param.requires_grad = False

        # Our added modules are trainable
        for param in self.mode_feature_encoder.parameters():
            param.requires_grad = True
        for param in self.mode_score_net.parameters():
            param.requires_grad = True

    @property
    def traj_candidates(self):
        """Return trajectory candidates as tensor on the correct device."""
        if hasattr(self, '_traj_candidates_numpy'):
            # Convert from numpy on-the-fly to avoid GPU memory usage during exploration
            return torch.from_numpy(self._traj_candidates_numpy).float().to(next(self.parameters()).device)
        return self._traj_candidates

    def get_traj_candidates_numpy(self):
        """Return trajectory candidates as numpy array (for exploration on CPU)."""
        if hasattr(self, '_traj_candidates_numpy'):
            return self._traj_candidates_numpy
        return self._traj_candidates.cpu().numpy()

    def _compute_base_ego_features(
        self,
        outs: dict,
        ego_his_trajs: torch.Tensor,
        ego_lcf_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute frozen ego features before trainable navigation fusion.

        Args:
            outs: VADHead outputs
            ego_his_trajs: ego history trajectories [B, T, 2]
            ego_lcf_feat: low control features [B, 1, D]

        Returns:
            ego_feats: [B, 1, ego_feat_dim] frozen ego features
        """
        # Extract motion_hs and map_hs from outputs
        motion_hs = outs.get('motion_hs', None)
        map_hs = outs.get('map_hs', None)

        if motion_hs is None or map_hs is None:
            # Fallback: return zeros with the frozen ego feature dimension.
            batch_size = ego_his_trajs.shape[0]
            return torch.zeros(batch_size, 1, self.ego_feat_dim, device=ego_his_trajs.device)

        batch_size = motion_hs.shape[0]

        # Get required tensors
        outputs_classes = outs['all_cls_scores']
        outputs_coords_bev = outs.get('outputs_coords_bev', outs.get('all_bbox_preds', None))
        map_outputs_classes = outs['map_all_cls_scores']
        map_outputs_pts_coords = outs['map_all_pts_preds']

        # Ego history encoding
        if self.vad_head.ego_his_encoder is not None:
            ego_his_feats = self.vad_head.ego_his_encoder(ego_his_trajs)  # [B, 1, D]
        else:
            ego_his_feats = self.vad_head.ego_query.weight.unsqueeze(0).repeat(batch_size, 1, 1)

        # Ego <-> Agent interaction
        ego_query = ego_his_feats
        ego_pos = torch.zeros((batch_size, 1, 2), device=ego_query.device)
        ego_pos_emb = self.vad_head.ego_agent_pos_mlp(ego_pos)
        agent_conf = outputs_classes[-1]
        num_agent = motion_hs.shape[1]
        agent_query = motion_hs.reshape(batch_size, num_agent, -1)
        agent_query = self.vad_head.agent_fus_mlp(agent_query)  # [B, A, D]
        agent_pos = outputs_coords_bev[-1][..., :2] if outputs_coords_bev is not None else torch.zeros((batch_size, num_agent, 2), device=ego_query.device)

        agent_query, agent_pos, agent_mask = self.vad_head.select_and_pad_query(
            agent_query, agent_pos, agent_conf,
            score_thresh=self.vad_head.query_thresh, use_fix_pad=self.vad_head.query_use_fix_pad
        )
        agent_pos_emb = self.vad_head.ego_agent_pos_mlp(agent_pos)

        ego_agent_query = self.vad_head.ego_agent_decoder(
            query=ego_query.permute(1, 0, 2),
            key=agent_query.permute(1, 0, 2),
            value=agent_query.permute(1, 0, 2),
            query_pos=ego_pos_emb.permute(1, 0, 2),
            key_pos=agent_pos_emb.permute(1, 0, 2),
            key_padding_mask=agent_mask
        )

        # Ego <-> Map interaction
        ego_pos = torch.zeros((batch_size, 1, 2), device=ego_query.device)
        ego_pos_emb = self.vad_head.ego_map_pos_mlp(ego_pos)
        map_query = map_hs[-1].view(batch_size, self.vad_head.map_num_vec, self.vad_head.map_num_pts_per_vec, -1)
        map_query = self.vad_head.lane_encoder(map_query)  # [B, P, D]
        map_conf = map_outputs_classes[-1]
        map_pos = map_outputs_pts_coords[-1]

        # Use the closest point position in each map instance as the instance's position
        num_map = map_pos.shape[1]
        map_dis = torch.sqrt(map_pos[..., 0]**2 + map_pos[..., 1]**2)
        min_map_pos_idx = map_dis.argmin(dim=-1).flatten()  # [B*P]
        min_map_pos = map_pos.flatten(0, 1)  # [B*P, pts, 2]
        min_map_pos = min_map_pos[range(min_map_pos.shape[0]), min_map_pos_idx]  # [B*P, 2]
        min_map_pos = min_map_pos.view(batch_size, num_map, 2)  # [B, P, 2]

        map_query, map_pos, map_mask = self.vad_head.select_and_pad_query(
            map_query, min_map_pos, map_conf,
            score_thresh=self.vad_head.query_thresh, use_fix_pad=self.vad_head.query_use_fix_pad
        )
        map_pos_emb = self.vad_head.ego_map_pos_mlp(map_pos)

        ego_map_query = self.vad_head.ego_map_decoder(
            query=ego_agent_query,
            key=map_query.permute(1, 0, 2),
            value=map_query.permute(1, 0, 2),
            query_pos=ego_pos_emb.permute(1, 0, 2),
            key_pos=map_pos_emb.permute(1, 0, 2),
            key_padding_mask=map_mask
        )

        # Combine features
        if self.vad_head.ego_his_encoder is not None and self.vad_head.ego_lcf_feat_idx is not None:
            if ego_lcf_feat is not None:
                ego_feats = torch.cat([
                    ego_his_feats,
                    ego_map_query.permute(1, 0, 2),
                    ego_lcf_feat.squeeze(1)[..., self.vad_head.ego_lcf_feat_idx]
                ], dim=-1)
            else:
                ego_feats = torch.cat([
                    ego_his_feats,
                    ego_map_query.permute(1, 0, 2),
                    torch.zeros(batch_size, 1, len(self.vad_head.ego_lcf_feat_idx), device=ego_his_feats.device)
                ], dim=-1)
        elif self.vad_head.ego_his_encoder is not None and self.vad_head.ego_lcf_feat_idx is None:
            ego_feats = torch.cat([
                ego_his_feats,
                ego_map_query.permute(1, 0, 2)
            ], dim=-1)
        elif self.vad_head.ego_his_encoder is None and self.vad_head.ego_lcf_feat_idx is not None:
            if ego_lcf_feat is not None:
                ego_feats = torch.cat([
                    ego_agent_query.permute(1, 0, 2),
                    ego_map_query.permute(1, 0, 2),
                    ego_lcf_feat.squeeze(1)[..., self.vad_head.ego_lcf_feat_idx]
                ], dim=-1)
            else:
                ego_feats = torch.cat([
                    ego_agent_query.permute(1, 0, 2),
                    ego_map_query.permute(1, 0, 2),
                    torch.zeros(batch_size, 1, len(self.vad_head.ego_lcf_feat_idx), device=ego_his_feats.device)
                ], dim=-1)
        else:
            ego_feats = torch.cat([
                ego_agent_query.permute(1, 0, 2),
                ego_map_query.permute(1, 0, 2)
            ], dim=-1)

        return ego_feats

    def _fuse_navigation_features(
        self,
        ego_feats: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse trainable navigation encoders on top of frozen ego features."""
        batch_size = ego_feats.shape[0]

        if target_point is not None:
            target_feat = self.target_point_encoder(target_point.float())
            target_feat = target_feat.unsqueeze(1)
        else:
            target_feat = torch.zeros(batch_size, 1, self.vad_head.embed_dims, device=ego_feats.device)

        if command is not None:
            cmd_onehot = torch.zeros(batch_size, 6, device=ego_feats.device)
            cmd_clamped = torch.clamp(command.long(), 1, 6) - 1
            for i in range(batch_size):
                if cmd_clamped[i] >= 0 and cmd_clamped[i] < 6:
                    cmd_onehot[i, cmd_clamped[i]] = 1.0
            cmd_feat = self.command_encoder(cmd_onehot)
            cmd_feat = cmd_feat.unsqueeze(1)
        else:
            cmd_feat = torch.zeros(batch_size, 1, self.vad_head.embed_dims, device=ego_feats.device)

        prev_pid_input = build_prev_pid_input(
            prev_pid_summary,
            prev_pid_mask,
            batch_size,
            ego_feats.device,
        )
        prev_pid_feat = self.prev_pid_encoder(prev_pid_input).unsqueeze(1)

        ego_feats = torch.cat([ego_feats, target_feat, cmd_feat, prev_pid_feat], dim=-1)
        return ego_feats

    def _compute_ego_features(
        self,
        outs: dict,
        ego_his_trajs: torch.Tensor,
        ego_lcf_feat: Optional[torch.Tensor],
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute full actor features = frozen ego features + trainable navigation fusion.
        """
        ego_feats = self._compute_base_ego_features(outs, ego_his_trajs, ego_lcf_feat)
        return self._fuse_navigation_features(ego_feats, target_point, command, prev_pid_summary, prev_pid_mask)

    def policy_distribution_from_base_features(
        self,
        actor_base_features: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the categorical policy using cached frozen actor-base features."""
        if actor_base_features.dim() == 2:
            actor_base_features = actor_base_features.unsqueeze(1)
        ego_feats = self._fuse_navigation_features(
            actor_base_features, target_point, command, prev_pid_summary, prev_pid_mask
        )
        return self._policy_distribution(ego_feats)

    def _policy_distribution(
        self,
        ego_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the categorical policy over trajectory candidates."""
        batch_size = ego_feats.shape[0]
        ego_feats = ego_feats.squeeze(1)
        encoded = self.mode_feature_encoder(ego_feats)

        num_modes = self.num_traj_modes if self.training else self.num_traj_modes_eval
        candidates = self.traj_candidates[:num_modes]
        candidates_flat = candidates.view(num_modes, -1)

        encoded_exp = encoded.unsqueeze(1).expand(-1, num_modes, -1)
        candidates_exp = candidates_flat.unsqueeze(0).expand(batch_size, -1, -1)
        score_input = torch.cat([encoded_exp, candidates_exp], dim=-1)
        scores = self.mode_score_net(score_input).squeeze(-1)

        log_probs = F.log_softmax(scores, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        return candidates, log_probs, probs, entropy

    def select_trajectory(self, ego_feats: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select trajectory from candidates."""
        candidates, log_probs, probs, entropy = self._policy_distribution(ego_feats)

        if deterministic:
            mode_idx = probs.argmax(dim=-1)
        else:
            mode_idx = Categorical(probs).sample()

        selected_traj = candidates[mode_idx]
        selected_log_prob = log_probs.gather(1, mode_idx.unsqueeze(1))
        return selected_traj, selected_log_prob, entropy, mode_idx

    def forward(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        ego_his_trajs: torch.Tensor,
        ego_lcf_feat: Optional[torch.Tensor],
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        Forward pass using VADHead.

        Args:
            mlvl_feats: multi-level features from VAD.extract_feat
            img_metas: image metadata
            prev_bev: previous BEV features
            ego_his_trajs: ego history trajectories [B, T, 2]
            ego_lcf_feat: low control features [B, 1, D]
            target_point: target waypoint (near_node) in ego coordinates [B, 2] (x, y)
            command: navigation command (near_command) [B] (1-6)
            deterministic: whether to select best mode

        Returns:
            action: [B, action_dim]
            log_prob: [B, 1]
            entropy: [B, 1]
            info: dict with trajectory and other info
        """
        # Call VADHead.forward() to get perception outputs
        with torch.no_grad():
            outs = self.vad_head(
                mlvl_feats,
                img_metas,
                prev_bev=prev_bev,
                ego_his_trajs=ego_his_trajs,
                ego_lcf_feat=ego_lcf_feat,
            )

        # Compute ego features for planning (with navigation)
        ego_feats = self._compute_ego_features(outs, ego_his_trajs, ego_lcf_feat, target_point, command)

        # Select trajectory
        traj, log_prob, entropy, mode_idx = self.select_trajectory(ego_feats, deterministic)

        # Return selected trajectory directly (not converted to control)
        # traj: [B, fut_ts, 2] - future waypoints (x, y) for each timestep

        # Get mode probabilities for info
        with torch.no_grad():
            _, _, probs, _ = self._policy_distribution(ego_feats)

        info = {
            'trajectory': traj,  # [B, fut_ts, 2] - selected trajectory waypoints
            'mode_idx': mode_idx,
            'mode_probs': probs,
            'bev_embed': outs.get('bev_embed'),
        }

        # Return trajectory as 'action' for SAC framework compatibility
        # The trajectory can be used by a downstream controller (PID, MPC, etc.)
        return traj, log_prob, entropy, info


class VADRLCritic(FrozenSubmoduleMixin, nn.Module):
    """
    VAD-based SAC Critic using original VADHead up to BEV features.

    Uses VADHead.forward() lines 506-555 (BEV extraction),
    then adds Q-value heads.
    """

    def __init__(self, vad_head: VADHead, config: VADSACConfig):
        super().__init__()
        self.vad_head = vad_head
        self.config = config
        self.ego_dyn_dim = 4  # speed, ax, ay, yaw_rate
        self._frozen_submodules = (self.vad_head,)

        # Navigation encoders (same as actor)
        self.target_point_encoder = nn.Sequential(
            nn.Linear(2, vad_head.embed_dims),
            nn.LayerNorm(vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.command_encoder = nn.Sequential(
            nn.Linear(6, vad_head.embed_dims),
            nn.LayerNorm(vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )

        # Q-networks take BEV + compact ego dynamics + navigation +
        # previous PID/controller summary + trajectory + current plan summary.
        # Trajectory: [B, fut_ts, 2] -> flattened to [B, fut_ts * 2]
        bev_dim = config.bev_dim
        traj_dim = config.fut_ts * 2
        nav_dim = vad_head.embed_dims * 2  # target_point + command
        input_dim = bev_dim + self.ego_dyn_dim + nav_dim + PID_PREV_INPUT_DIM + traj_dim + PID_PLAN_SUMMARY_DIM

        # Q-networks with residual blocks for better gradient flow
        self.q1_input_proj = nn.Sequential(
            nn.Linear(input_dim, config._dim_),
            nn.LayerNorm(config._dim_),
            nn.ReLU(inplace=True),
        )
        self.q1_res_block1 = self._make_residual_block(config._dim_)
        self.q1_output = nn.Linear(config._dim_, 1)

        self.q2_input_proj = nn.Sequential(
            nn.Linear(input_dim, config._dim_),
            nn.LayerNorm(config._dim_),
            nn.ReLU(inplace=True),
        )
        self.q2_res_block1 = self._make_residual_block(config._dim_)
        self.q2_output = nn.Linear(config._dim_, 1)

        # Freeze VADHead
        for param in self.vad_head.parameters():
            param.requires_grad = False
        self._keep_frozen_submodules_eval()

    def _make_residual_block(self, dim: int) -> nn.Module:
        """Create a residual block with LayerNorm."""
        return nn.Sequential(
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

    def extract_bev_features(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Extract BEV features using VADHead (lines 506-555).

        Returns:
            bev_embed: [B, H*W, C] BEV features
        """
        with torch.no_grad():
            bev_embed = self.vad_head(
                mlvl_feats,
                img_metas,
                prev_bev=prev_bev,
                only_bev=True,
            )
        return bev_embed

    def extract_ego_dynamics(self, state: torch.Tensor) -> torch.Tensor:
        """Compact ego-dynamics features from raw RL state."""
        state = state.float()
        speed = state[:, 0:1]
        ax = state[:, 10:11]
        ay = state[:, 11:12]
        yaw_rate = state[:, 9:10]
        return torch.cat([speed, ax, ay, yaw_rate], dim=-1)

    def _encode_navigation_features(
        self,
        batch_size: int,
        state: torch.Tensor,
        target_point: Optional[torch.Tensor],
        command: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if target_point is not None:
            target_feat = self.target_point_encoder(target_point.float())
        else:
            target_feat = torch.zeros(batch_size, self.vad_head.embed_dims, device=state.device)

        if command is not None:
            cmd_onehot = torch.zeros(batch_size, 6, device=state.device)
            cmd_clamped = torch.clamp(command.long(), 1, 6) - 1
            for i in range(batch_size):
                cmd_onehot[i, cmd_clamped[i]] = 1.0
            cmd_feat = self.command_encoder(cmd_onehot)
        else:
            cmd_feat = torch.zeros(batch_size, self.vad_head.embed_dims, device=state.device)

        return target_feat, cmd_feat

    def _build_context(
        self,
        critic_bev_pooled: torch.Tensor,
        state: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        ego_dyn = self.extract_ego_dynamics(state)
        target_feat, cmd_feat = self._encode_navigation_features(batch_size, state, target_point, command)
        prev_pid_input = build_prev_pid_input(prev_pid_summary, prev_pid_mask, batch_size, state.device)
        return torch.cat([critic_bev_pooled.float(), ego_dyn, target_feat, cmd_feat, prev_pid_input], dim=-1)

    def build_context_from_backbone(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bev_embed = self.extract_bev_features(mlvl_feats, img_metas, prev_bev).float()
        critic_bev_pooled = bev_embed.mean(dim=1)
        return self._build_context(critic_bev_pooled, state, prev_pid_summary, prev_pid_mask, target_point, command)

    def _q_values_from_inputs(self, combined: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q1_feat = self.q1_input_proj(combined)
        q1_feat = q1_feat + self.q1_res_block1(q1_feat)
        q1 = self.q1_output(q1_feat)

        q2_feat = self.q2_input_proj(combined)
        q2_feat = q2_feat + self.q2_res_block1(q2_feat)
        q2 = self.q2_output(q2_feat)
        return q1, q2

    def forward(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        trajectory: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        context = self.build_context_from_backbone(
            mlvl_feats, img_metas, prev_bev, state, prev_pid_summary, prev_pid_mask, target_point, command
        )
        traj_flat = trajectory.view(trajectory.size(0), -1).float()
        plan_summary = extract_pid_plan_summary(trajectory, state[:, 0:1]).float()
        combined = torch.cat([context, traj_flat, plan_summary], dim=-1)
        return self._q_values_from_inputs(combined)

    def forward_from_cached(
        self,
        critic_bev_pooled: torch.Tensor,
        state: torch.Tensor,
        trajectory: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        context = self._build_context(critic_bev_pooled, state, prev_pid_summary, prev_pid_mask, target_point, command)
        traj_flat = trajectory.view(trajectory.size(0), -1).float()
        plan_summary = extract_pid_plan_summary(trajectory, state[:, 0:1]).float()
        combined = torch.cat([context, traj_flat, plan_summary], dim=-1)
        return self._q_values_from_inputs(combined)

    def evaluate_candidate_trajectories(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        candidate_trajectories: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_modes = candidate_trajectories.shape[:2]
        context = self.build_context_from_backbone(
            mlvl_feats, img_metas, prev_bev, state, prev_pid_summary, prev_pid_mask, target_point, command
        )

        q1_chunks = []
        q2_chunks = []
        for start in range(0, num_modes, chunk_size):
            end = min(num_modes, start + chunk_size)
            traj_chunk = candidate_trajectories[:, start:end].reshape(batch_size * (end - start), -1).float()
            plan_summary_chunk = extract_pid_plan_summary(
                candidate_trajectories[:, start:end],
                state[:, 0:1],
            ).reshape(batch_size * (end - start), PID_PLAN_SUMMARY_DIM).float()
            context_chunk = context.unsqueeze(1).expand(-1, end - start, -1).reshape(batch_size * (end - start), -1)
            combined_chunk = torch.cat([context_chunk, traj_chunk, plan_summary_chunk], dim=-1)
            q1_chunk, q2_chunk = self._q_values_from_inputs(combined_chunk)
            q1_chunks.append(q1_chunk.view(batch_size, end - start))
            q2_chunks.append(q2_chunk.view(batch_size, end - start))

        return torch.cat(q1_chunks, dim=1), torch.cat(q2_chunks, dim=1)

    def evaluate_candidate_trajectories_from_cached(
        self,
        critic_bev_pooled: torch.Tensor,
        state: torch.Tensor,
        candidate_trajectories: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_modes = candidate_trajectories.shape[:2]
        context = self._build_context(critic_bev_pooled, state, prev_pid_summary, prev_pid_mask, target_point, command)

        q1_chunks = []
        q2_chunks = []
        for start in range(0, num_modes, chunk_size):
            end = min(num_modes, start + chunk_size)
            traj_chunk = candidate_trajectories[:, start:end].reshape(batch_size * (end - start), -1).float()
            plan_summary_chunk = extract_pid_plan_summary(
                candidate_trajectories[:, start:end],
                state[:, 0:1],
            ).reshape(batch_size * (end - start), PID_PLAN_SUMMARY_DIM).float()
            context_chunk = context.unsqueeze(1).expand(-1, end - start, -1).reshape(batch_size * (end - start), -1)
            combined_chunk = torch.cat([context_chunk, traj_chunk, plan_summary_chunk], dim=-1)
            q1_chunk, q2_chunk = self._q_values_from_inputs(combined_chunk)
            q1_chunks.append(q1_chunk.view(batch_size, end - start))
            q2_chunks.append(q2_chunk.view(batch_size, end - start))

        return torch.cat(q1_chunks, dim=1), torch.cat(q2_chunks, dim=1)


class VADRLValue(FrozenSubmoduleMixin, nn.Module):
    """
    VAD-based Value Network for SAC (using V-network to update Q-network).

    Similar to Critic but only takes state (BEV + state) and outputs V(s).
    Reference: tf2rl/algos/sac.py CriticV class
    """

    def __init__(self, vad_head: VADHead, config: VADSACConfig):
        super().__init__()
        self.vad_head = vad_head
        self.config = config
        self.ego_dyn_dim = 4  # speed, ax, ay, yaw_rate
        self._frozen_submodules = (self.vad_head,)

        # Navigation encoders (same as actor)
        self.target_point_encoder = nn.Sequential(
            nn.Linear(2, vad_head.embed_dims),
            nn.LayerNorm(vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.command_encoder = nn.Sequential(
            nn.Linear(6, vad_head.embed_dims),
            nn.LayerNorm(vad_head.embed_dims),
            nn.ReLU(inplace=True),
        )

        # V-network takes BEV + compact ego dynamics + navigation + previous PID summary.
        bev_dim = config.bev_dim
        nav_dim = vad_head.embed_dims * 2  # target_point + command
        input_dim = bev_dim + self.ego_dyn_dim + nav_dim + PID_PREV_INPUT_DIM

        # V-network with residual blocks
        self.v_input_proj = nn.Sequential(
            nn.Linear(input_dim, config._dim_),
            nn.LayerNorm(config._dim_),
            nn.ReLU(inplace=True),
        )
        self.v_res_block1 = self._make_residual_block(config._dim_)
        self.v_output = nn.Linear(config._dim_, 1)

        # Freeze VADHead
        for param in self.vad_head.parameters():
            param.requires_grad = False
        self._keep_frozen_submodules_eval()

    def _make_residual_block(self, dim: int) -> nn.Module:
        """Create a residual block with LayerNorm."""
        return nn.Sequential(
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

    def extract_bev_features(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Extract BEV features using VADHead (lines 506-555).

        Returns:
            bev_embed: [B, H*W, C] BEV features
        """
        with torch.no_grad():
            bev_embed = self.vad_head(
                mlvl_feats,
                img_metas,
                prev_bev=prev_bev,
                only_bev=True,
            )
        return bev_embed

    def extract_ego_dynamics(self, state: torch.Tensor) -> torch.Tensor:
        """Compact ego-dynamics features from raw RL state."""
        state = state.float()
        speed = state[:, 0:1]
        ax = state[:, 10:11]
        ay = state[:, 11:12]
        yaw_rate = state[:, 9:10]
        return torch.cat([speed, ax, ay, yaw_rate], dim=-1)

    def forward(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute V-value for a state with navigation.

        Args:
            mlvl_feats: multi-level features
            img_metas: image metadata
            prev_bev: previous BEV
            state: [B, state_dim]
            target_point: target waypoint [B, 2] (x, y in ego coordinates)
            command: navigation command [B] (1-6)

        Returns:
            v: [B, 1]
        """
        bev_embed = self.extract_bev_features(mlvl_feats, img_metas, prev_bev)
        critic_bev_pooled = bev_embed.float().mean(dim=1)
        return self.forward_from_cached(critic_bev_pooled, state, prev_pid_summary, prev_pid_mask, target_point, command)

    def forward_from_cached(
        self,
        critic_bev_pooled: torch.Tensor,
        state: torch.Tensor,
        prev_pid_summary: Optional[torch.Tensor] = None,
        prev_pid_mask: Optional[torch.Tensor] = None,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute V-value from cached frozen critic features."""
        batch_size = state.shape[0]

        if target_point is not None:
            target_feat = self.target_point_encoder(target_point.float())
        else:
            target_feat = torch.zeros(batch_size, self.vad_head.embed_dims, device=state.device)

        if command is not None:
            cmd_onehot = torch.zeros(batch_size, 6, device=state.device)
            cmd_clamped = torch.clamp(command.long(), 1, 6) - 1
            for i in range(batch_size):
                cmd_onehot[i, cmd_clamped[i]] = 1.0
            cmd_feat = self.command_encoder(cmd_onehot)
        else:
            cmd_feat = torch.zeros(batch_size, self.vad_head.embed_dims, device=state.device)

        ego_dyn = self.extract_ego_dynamics(state)
        prev_pid_input = build_prev_pid_input(prev_pid_summary, prev_pid_mask, batch_size, state.device)

        combined = torch.cat([critic_bev_pooled.float(), ego_dyn, target_feat, cmd_feat, prev_pid_input], dim=-1)
        v_feat = self.v_input_proj(combined)
        v_feat = v_feat + self.v_res_block1(v_feat)
        v = self.v_output(v_feat)
        return v


# Lidar to ego transformation matrix (from vad_b2d_agent.py line 162-165)
LIDAR2EGO = np.array([[ 0. ,  1. ,  0. , -0.39],
                      [-1. ,  0. ,  0. ,  0.  ],
                      [ 0. ,  0. ,  1. ,  1.84],
                      [ 0. ,  0. ,  0. ,  1.  ]], dtype=np.float32)

# Predefined lidar2img matrices from VAD agent calibration
# These match the camera intrinsics used in vad_b2d_agent.py
LIDAR2IMG_VAD = {
    'CAM_FRONT': np.array([[ 1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -9.52000000e+02],
                           [ 0.00000000e+00,  4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                           [ 0.00000000e+00,  1.00000000e+00,  0.00000000e+00, -1.19000000e+00],
                           [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
    'CAM_FRONT_LEFT': np.array([[ 6.03961325e-14,  1.39475744e+03,  0.00000000e+00, -9.20539908e+02],
                                [-3.68618420e+02,  2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                [-8.19152044e-01,  5.73576436e-01,  0.00000000e+00, -8.29094072e-01],
                                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
    'CAM_FRONT_RIGHT': np.array([[ 1.31064327e+03, -4.77035138e+02,  0.00000000e+00,-4.06010608e+02],
                                 [ 3.68618420e+02,  2.58109396e+02, -1.14251841e+03,-6.47296750e+02],
                                 [ 8.19152044e-01,  5.73576436e-01,  0.00000000e+00,-8.29094072e-01],
                                 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
    'CAM_BACK': np.array([[-5.60166031e+02, -8.00000000e+02,  0.00000000e+00, -1.28800000e+03],
                          [ 5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                          [ 1.22464680e-16, -1.00000000e+00,  0.00000000e+00, -1.61000000e+00],
                          [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
    'CAM_BACK_LEFT': np.array([[-1.14251841e+03,  8.00000000e+02,  0.00000000e+00, -6.84385123e+02],
                               [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                               [-9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                               [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
    'CAM_BACK_RIGHT': np.array([[ 3.60989788e+02, -1.34723223e+03,  0.00000000e+00, -1.04238127e+02],
                                [ 4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                [ 9.39692621e-01, -3.42020143e-01,  0.00000000e+00, -4.92889531e-01],
                                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]], dtype=np.float32),
}

LIDAR2CAM_VAD = {
    'CAM_FRONT': np.array([[ 1.  ,  0.  ,  0.  ,  0.  ],
                           [ 0.  ,  0.  , -1.  , -0.24],
                           [ 0.  ,  1.  ,  0.  , -1.19],
                           [ 0.  ,  0.  ,  0.  ,  1.  ]], dtype=np.float32),
    'CAM_FRONT_LEFT': np.array([[ 0.57357644,  0.81915204,  0.  , -0.22517331],
                                [ 0.        ,  0.        , -1.  , -0.24      ],
                                [-0.81915204,  0.57357644,  0.  , -0.82909407],
                                [ 0.        ,  0.        ,  0.  ,  1.        ]], dtype=np.float32),
    'CAM_FRONT_RIGHT': np.array([[ 0.57357644, -0.81915204,  0.  ,  0.22517331],
                                 [ 0.        ,  0.        , -1.  , -0.24      ],
                                 [ 0.81915204,  0.57357644,  0.  , -0.82909407],
                                 [ 0.        ,  0.        ,  0.  ,  1.        ]], dtype=np.float32),
    'CAM_BACK': np.array([[-1. ,  0.,  0.,  0.  ],
                          [ 0. ,  0., -1., -0.24],
                          [ 0. , -1.,  0., -1.61],
                          [ 0. ,  0.,  0.,  1.  ]], dtype=np.float32),
    'CAM_BACK_LEFT': np.array([[-0.34202014,  0.93969262,  0.  , -0.25388956],
                               [ 0.        ,  0.        , -1.  , -0.24      ],
                               [-0.93969262, -0.34202014,  0.  , -0.49288953],
                               [ 0.        ,  0.        ,  0.  ,  1.        ]], dtype=np.float32),
    'CAM_BACK_RIGHT': np.array([[-0.34202014, -0.93969262,  0.  ,  0.25388956],
                                [ 0.        ,  0.        , -1.  , -0.24      ],
                                [ 0.93969262, -0.34202014,  0.  , -0.49288953],
                                [ 0.        ,  0.        ,  0.  ,  1.        ]], dtype=np.float32),
}

# Camera order in RL agent
def get_lidar2img_matrix(cam_name: str) -> np.ndarray:
    """Get lidar2img matrix for a camera."""
    return LIDAR2IMG_VAD.get(cam_name, np.eye(4, dtype=np.float32))


def get_lidar2cam_matrix(cam_name: str) -> np.ndarray:
    """Get lidar2cam matrix for a camera."""
    return LIDAR2CAM_VAD.get(cam_name, np.eye(4, dtype=np.float32))


class VADSACAgentV2:
    """
    Complete VAD-based SAC Agent using original VAD components.
    """

    def __init__(
        self,
        config: VADSACConfig,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if VAD is None or VADHead is None:
            raise ImportError("VAD modules not available")

        # Load VAD config and build model
        print("[VADSACAgentV2] Loading VAD model...")
        vad_cfg = Config.fromfile(config.vad_config_path)
        if hasattr(vad_cfg, 'model') and hasattr(vad_cfg.model, 'use_grid_mask'):
            vad_cfg.model.use_grid_mask = False

        # Build VAD model
        self.vad_model = build_model(vad_cfg.model)

        # Load pre-trained weights
        if os.path.exists(config.vad_checkpoint_path):
            checkpoint = torch.load(config.vad_checkpoint_path, map_location='cpu')
            state_dict = checkpoint.get('state_dict', checkpoint)
            self.vad_model.load_state_dict(state_dict, strict=False)
            print(f"[VADSACAgentV2] Loaded VAD weights from {config.vad_checkpoint_path}")

        self.vad_model.to(self.device)
        self.vad_model.eval()

        # Extract the shared frozen VAD head from the loaded model.
        vad_head = self.vad_model.pts_bbox_head

        # Create backbone wrapper for feature extraction
        self.backbone = VADBackboneWrapper(self.vad_model)

        # Build inference pipeline from config
        self.inference_pipeline = self._build_inference_pipeline(vad_cfg)

        # Create actor and critic
        self.actor = VADRLActor(
            vad_head,
            config,
            traj_candidates_path=str(_TRAJ_CANDIDATES_PATH),
        ).to(self.device)

        # Temporal modeling state (similar to VAD.simple_test)
        self.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
        }

        self.critic = VADRLCritic(
            vad_head,
            config,
        ).to(self.device)

        # Value network (V) and target V for SAC with V-network update
        # Reference: tf2rl/algos/sac.py
        self.vf = VADRLValue(
            vad_head,
            config,
        ).to(self.device)

        self.vf_target = VADRLValue(
            vad_head,
            config,
        ).to(self.device)
        self.vf_target.load_state_dict(self.vf.state_dict(), strict=False)
        for param in self.vf_target.parameters():
            param.requires_grad = False

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_lr,
        )
        self.vf_optimizer = torch.optim.Adam(
            self.vf.parameters(),
            lr=config.critic_lr,
        )

        # Temperature
        self.log_alpha = torch.tensor(
            [np.log(config.alpha)],
            dtype=torch.float32,
            device=self.device,
            requires_grad=config.learnable_temperature,
        )
        if config.learnable_temperature:
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        else:
            self.alpha_optimizer = None

        if config.target_entropy > 0:
            self.target_entropy = float(config.target_entropy)
        else:
            self.target_entropy = float(0.98 * np.log(max(2, config.num_modes)))

        self._print_stats()
        self._set_eval_mode()

    def _print_stats(self):
        """Print parameter statistics."""
        print(f"[VADSACAgentV2] Initialized on {self.device}")

        # Count parameters
        actor_total = sum(p.numel() for p in self.actor.parameters())
        actor_trainable = sum(p.numel() for p in self.actor.parameters() if p.requires_grad)
        critic_total = sum(p.numel() for p in self.critic.parameters())
        critic_trainable = sum(p.numel() for p in self.critic.parameters() if p.requires_grad)

        print(f"  - Actor total params: {actor_total:,}")
        print(f"  - Actor trainable params: {actor_trainable:,}")
        print(f"  - Critic total params: {critic_total:,}")
        print(f"  - Critic trainable params: {critic_trainable:,}")
        print(f"  - Target entropy: {self.target_entropy:.4f}")

    def _set_eval_mode(self) -> None:
        """Use eval mode for rollout while keeping frozen VAD blocks frozen."""
        self.vad_model.eval()
        self.backbone.eval()
        self.actor.eval()
        self.critic.eval()
        self.vf.eval()
        self.vf_target.eval()

    def _set_train_mode(self) -> None:
        """Train only RL heads while frozen VAD blocks stay in eval mode."""
        self.vad_model.eval()
        self.backbone.eval()
        self.actor.train()
        self.critic.train()
        self.vf.train()
        self.vf_target.eval()

    def _build_inference_pipeline(self, vad_cfg):
        """Build inference pipeline from VAD config."""
        # Get inference_only_pipeline from config
        pipeline_cfg = vad_cfg.get('inference_only_pipeline', [])

        # Filter out LoadMultiViewImageFromFiles (we load images separately)
        filtered_pipeline = []
        for p in pipeline_cfg:
            if p.get('type') not in ['LoadMultiViewImageFromFiles', 'LoadMultiViewImageFromFilesInCeph']:
                filtered_pipeline.append(p)

        return Compose(filtered_pipeline)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _camera_names(self):
        """Canonical camera order matching vad_b2d_agent.py."""
        return [
            'CAM_FRONT',
            'CAM_FRONT_LEFT',
            'CAM_FRONT_RIGHT',
            'CAM_BACK',
            'CAM_BACK_LEFT',
            'CAM_BACK_RIGHT',
        ]

    def _build_vad_results(
        self,
        rgb_frames,
        can_bus: np.ndarray,
        command_val: int,
        scene_token: str,
        timestamp: float,
    ):
        """Build the raw VAD input dict before pipeline processing."""
        yaw = can_bus[16] if can_bus[16] != 0 else 0.0
        ego2world = np.eye(4, dtype=np.float32)
        ego2world[0, 0] = np.cos(yaw)
        ego2world[0, 1] = -np.sin(yaw)
        ego2world[1, 0] = np.sin(yaw)
        ego2world[1, 1] = np.cos(yaw)
        ego2world[0, 3] = can_bus[0]
        ego2world[1, 3] = can_bus[1]
        lidar2global = ego2world @ LIDAR2EGO
        l2g_r_mat = lidar2global[0:3, 0:3]
        l2g_t = lidar2global[0:3, 3]

        ego_fut_cmd = np.zeros(6, dtype=np.float32)
        command_val = max(1, min(6, int(command_val)))
        ego_fut_cmd[command_val - 1] = 1.0

        cam_names = self._camera_names()
        results = {
            'img': [rgb_frames[i] for i in range(len(cam_names))],
            'lidar2img': [get_lidar2img_matrix(cam) for cam in cam_names],
            'lidar2cam': [get_lidar2cam_matrix(cam) for cam in cam_names],
            'ego_fut_cmd': ego_fut_cmd,
            'can_bus': can_bus,
            'l2g_r_mat': l2g_r_mat,
            'l2g_t': l2g_t,
            'folder': ' ',
            'scene_token': scene_token,
            'frame_idx': 0,
            'timestamp': timestamp,
        }
        if get_box_type is not None:
            results['box_type_3d'], _ = get_box_type('LiDAR')
        return results, ego_fut_cmd, l2g_r_mat, l2g_t

    def _run_inference_pipeline_on_results(
        self,
        results,
        l2g_r_mat: np.ndarray,
        l2g_t: np.ndarray,
        ego_fut_cmd: np.ndarray,
    ):
        """Run the VAD inference pipeline and normalize outputs."""
        results = self.inference_pipeline(results)

        def _extract_data(x):
            if hasattr(x, 'data'):
                return x.data
            return x

        img_result = results['img']
        if isinstance(img_result, list) and len(img_result) > 0:
            img = _extract_data(img_result[0])
        else:
            img = _extract_data(img_result)

        img_metas_data = results.get('img_metas', [{}])
        if isinstance(img_metas_data, list) and len(img_metas_data) > 0:
            img_metas = _extract_data(img_metas_data[0])
        elif hasattr(img_metas_data, 'data'):
            img_metas = img_metas_data.data
        else:
            img_metas = img_metas_data

        if 'can_bus' in img_metas and isinstance(img_metas['can_bus'], np.ndarray):
            img_metas['can_bus'] = [float(x) for x in img_metas['can_bus']]
        if 'l2g_r_mat' not in img_metas or img_metas['l2g_r_mat'] is None:
            img_metas['l2g_r_mat'] = l2g_r_mat.tolist()
        if 'l2g_t' not in img_metas or img_metas['l2g_t'] is None:
            img_metas['l2g_t'] = l2g_t.tolist()
        if 'ego_fut_cmd' not in img_metas or img_metas['ego_fut_cmd'] is None:
            img_metas['ego_fut_cmd'] = ego_fut_cmd.tolist()

        return img, img_metas

    def preprocess_observation(self, obs: Dict) -> Dict:
        """Preprocess observation for VAD using inference pipeline.

        Reference: vad_b2d_agent.py inference_only_pipeline
        """
        # Get images and state
        rgb = obs['rgb']  # [6, H, W, 3] numpy array
        state = obs['state']  # [state_dim,]

        # Build can_bus from observation state
        # can_bus format: [x, y, z, qw, qx, qy, qz, speed, ..., theta_rad, theta_deg]
        # NOTE: y coordinate needs to be negated to match VAD coordinate system
        # Reference: vad_b2d_agent.py line 340: can_bus[1] = -tick_data['pos'][1]
        # State format from obs_builder:
        # [speed, steer, throttle, brake,
        #  vx, vy, vz,
        #  ang_vx, ang_vy, ang_vz,
        #  acc_x, acc_y, acc_z,
        #  x, y, z,
        #  roll, pitch, yaw]
        can_bus = np.zeros(18, dtype=np.float32)
        if 'can_bus' in obs:
            can_bus = obs['can_bus'].astype(np.float32)
        elif len(state) >= 16:
            # Extract from obs_builder state format
            can_bus[0] = state[13]  # x position
            can_bus[1] = -state[14]  # y position (negated to match VAD coords)
            # Match the original VAD runtime agent: raw can_bus keeps z at 0.
            can_bus[2] = 0.0
            can_bus[7] = state[0]  # speed
            if len(state) >= 13:
                can_bus[10] = state[10]  # acceleration.x
                can_bus[11] = -state[11]  # acceleration.y (negated to match VAD coords)
                can_bus[12] = state[12]  # acceleration.z
            if len(state) >= 10:
                can_bus[13] = -state[7]  # angular_velocity.x
                can_bus[14] = -state[8]  # angular_velocity.y
                can_bus[15] = -state[9]  # angular_velocity.z

            # Get yaw from state[18] if available, otherwise from velocity direction
            if len(state) >= 19:
                yaw_deg = state[18]  # yaw in degrees
                yaw_rad = np.radians(yaw_deg)
            else:
                # Compute yaw from velocity
                vx, vy = state[4], state[5]
                yaw_rad = np.arctan2(vy, vx) if (abs(vx) > 0.01 or abs(vy) > 0.01) else 0.0

            # Compute quaternion from yaw (assuming roll=pitch=0)
            # qw = cos(yaw/2), qz = sin(yaw/2), qx=qy=0
            qw = np.cos(yaw_rad / 2)
            qz = np.sin(yaw_rad / 2)
            can_bus[3:7] = [qw, 0.0, 0.0, qz]

            can_bus[16] = float(yaw_rad)  # theta in radians
            can_bus[17] = float(np.degrees(yaw_rad))  # theta in degrees

        command_val = int(obs['command']) if 'command' in obs else 3
        results, ego_fut_cmd, l2g_r_mat, l2g_t = self._build_vad_results(
            rgb_frames=rgb,
            can_bus=can_bus,
            command_val=command_val,
            scene_token=obs.get('scene_token', ' '),
            timestamp=obs.get('timestamp', 0.0),
        )
        img, img_metas = self._run_inference_pipeline_on_results(results, l2g_r_mat, l2g_t, ego_fut_cmd)
        img = img.to(self.device)

        # Add batch dimension: [6, 3, H, W] -> [1, 6, 3, H, W]
        if img.dim() == 4:
            img = img.unsqueeze(0)

        state = torch.from_numpy(state).unsqueeze(0).to(self.device)  # [1, state_dim]

        # Extract navigation information from observation
        # target_point: target waypoint in ego coordinates [2] (x, y)
        # command: navigation command [1] (1-6)
        target_point = None
        command = None

        if 'target_point' in obs:
            target_point = obs['target_point']
            if isinstance(target_point, np.ndarray):
                target_point = torch.from_numpy(target_point).float().unsqueeze(0).to(self.device)
            elif torch.is_tensor(target_point):
                target_point = target_point.float().unsqueeze(0).to(self.device)

        if 'command' in obs:
            command = obs['command']
            if isinstance(command, np.ndarray):
                command = torch.from_numpy(command).long().unsqueeze(0).to(self.device)
            elif torch.is_tensor(command):
                command = command.long().unsqueeze(0).to(self.device)
            elif isinstance(command, (int, float)):
                command = torch.tensor([int(command)], dtype=torch.long, device=self.device)

        return {
            'rgb': img,  # [1, 6, 3, H, W]
            'state': state,
            'img_metas': img_metas,
            'target_point': target_point,  # [1, 2] or None
            'command': command,  # [1] or None
        }

    @torch.no_grad()
    def _extract_temporal_features(
        self, observation: Dict
    ) -> Tuple[Dict, list, Optional[torch.Tensor], list, torch.Tensor]:
        """Preprocess an observation and update temporal BEV state."""
        obs = self.preprocess_observation(observation)

        # img_metas needs to be a list for VAD
        # Make a deep copy to avoid modifying cached data
        import copy
        img_metas = [copy.deepcopy(obs['img_metas'])]

        # Get scene token from observation or use default
        scene_token = observation.get('scene_token', 'scene_0')

        # Handle scene change (reset prev_bev if scene changed)
        if scene_token != self.prev_frame_info['scene_token']:
            self.prev_frame_info['prev_bev'] = None
            self.prev_frame_info['prev_pos'] = 0
            self.prev_frame_info['prev_angle'] = 0

        self.prev_frame_info['scene_token'] = scene_token

        # Get prev_bev from cache (None for first frame of scene)
        prev_bev = self.prev_frame_info['prev_bev']

        # Update can_bus with delta from previous frame BEFORE calling backbone
        # (backbone uses prev_bev which needs rotation_angle from can_bus)
        can_bus = img_metas[0].get('can_bus', np.zeros(18, dtype=np.float32))
        if isinstance(can_bus, np.ndarray):
            can_bus = can_bus.tolist()  # Convert to Python list

        # Store original values before modification
        tmp_pos = np.array(can_bus[:3], dtype=np.float32)
        tmp_angle = float(can_bus[-1])

        # Compute delta from previous frame (only if we have prev_bev)
        if prev_bev is not None:
            prev_pos = self.prev_frame_info['prev_pos']
            prev_angle = float(self.prev_frame_info['prev_angle'])

            # Match the VAD detector behavior exactly: preserve all other can_bus
            # fields and only turn position / angle into frame-to-frame deltas.
            if isinstance(img_metas[0]['can_bus'], list):
                img_metas[0]['can_bus'] = [float(x) for x in img_metas[0]['can_bus']]
            img_metas[0]['can_bus'][:3] = [
                float(can_bus[j]) - float(prev_pos[j] if hasattr(prev_pos, '__getitem__') else prev_pos[j])
                for j in range(3)
            ]
            img_metas[0]['can_bus'][-1] = float(can_bus[-1]) - prev_angle
        else:
            # Match the VAD detector behavior exactly: zero only position / angle
            # on the first frame of a scene and keep the rest untouched.
            if isinstance(img_metas[0]['can_bus'], list):
                img_metas[0]['can_bus'] = [float(x) for x in img_metas[0]['can_bus']]
            img_metas[0]['can_bus'][-1] = 0.0
            img_metas[0]['can_bus'][:3] = [0.0, 0.0, 0.0]

        mlvl_feats, new_prev_bev = self.backbone(obs['rgb'], img_metas, prev_bev)

        # Update temporal state for next frame
        self.prev_frame_info['prev_pos'] = tmp_pos.copy() if isinstance(tmp_pos, np.ndarray) else np.array(tmp_pos)
        self.prev_frame_info['prev_angle'] = float(tmp_angle)
        self.prev_frame_info['prev_bev'] = new_prev_bev

        return obs, img_metas, prev_bev, mlvl_feats, new_prev_bev

    @torch.no_grad()
    def update_temporal_bev(self, observation: Dict) -> np.ndarray:
        """Update temporal BEV cache without using the actor policy."""
        self._set_eval_mode()
        _, _, _, _, new_prev_bev = self._extract_temporal_features(observation)
        return new_prev_bev.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def extract_feature_cache(self, observation: Dict) -> Dict[str, np.ndarray]:
        """Extract frozen actor/critic features for replay without sampling an action."""
        self._set_eval_mode()

        obs, img_metas, prev_bev, mlvl_feats, new_prev_bev = self._extract_temporal_features(observation)
        target_point = obs.get('target_point')
        command = obs.get('command')
        ego_his_trajs = torch.zeros(1, 10, 2, device=self.device)
        outs = self.actor.vad_head(
            mlvl_feats,
            img_metas,
            prev_bev=prev_bev,
            ego_his_trajs=ego_his_trajs,
            ego_lcf_feat=None,
        )
        actor_base_features = self.actor._compute_base_ego_features(outs, ego_his_trajs, None).squeeze(0).squeeze(0)
        critic_bev_pooled = new_prev_bev.float().mean(dim=1).squeeze(0)

        return {
            'actor_base_features': actor_base_features.cpu().numpy().astype(np.float32),
            'critic_bev_pooled': critic_bev_pooled.cpu().numpy().astype(np.float32),
        }

    @torch.no_grad()
    def act(
        self,
        observation: Dict,
        deterministic: bool = False,
        return_features: bool = False,
        prev_pid_summary: Optional[np.ndarray] = None,
        prev_pid_mask: float = 0.0,
    ):
        """
        Select trajectory with temporal modeling.

        Args:
            observation: dict with 'rgb', 'state', and optionally 'scene_token'
            deterministic: whether to select best mode

        Returns:
            trajectory: [fut_ts, 2] - future waypoints (x, y)
            new_prev_bev: [H*W, C] - BEV features for next frame
        """
        # Ensure eval mode for consistent inference
        self._set_eval_mode()

        obs, img_metas, prev_bev, mlvl_feats, new_prev_bev = self._extract_temporal_features(observation)

        # Get navigation info from observation
        target_point = obs.get('target_point')  # [1, 2] or None
        command = obs.get('command')  # [1] or None

        ego_his_trajs = torch.zeros(1, 10, 2, device=self.device)
        outs = self.actor.vad_head(
            mlvl_feats,
            img_metas,
            prev_bev=prev_bev,
            ego_his_trajs=ego_his_trajs,
            ego_lcf_feat=None,
        )
        actor_base_features = self.actor._compute_base_ego_features(outs, ego_his_trajs, None)
        candidates, log_probs, probs, entropy = self.actor.policy_distribution_from_base_features(
            actor_base_features,
            target_point=target_point,
            command=command,
            prev_pid_summary=None if prev_pid_summary is None else torch.from_numpy(np.asarray(prev_pid_summary, dtype=np.float32)).to(self.device),
            prev_pid_mask=torch.tensor([prev_pid_mask], dtype=torch.float32, device=self.device),
        )
        if deterministic:
            mode_idx = probs.argmax(dim=-1)
        else:
            mode_idx = Categorical(probs).sample()
        traj = candidates[mode_idx]

        if not return_features:
            return traj.squeeze(0).cpu().numpy(), new_prev_bev.squeeze(0).cpu().numpy()

        critic_bev_pooled = new_prev_bev.float().mean(dim=1)
        feature_cache = {
            'actor_base_features': actor_base_features.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32),
            'critic_bev_pooled': critic_bev_pooled.squeeze(0).cpu().numpy().astype(np.float32),
        }
        return traj.squeeze(0).cpu().numpy(), new_prev_bev.squeeze(0).cpu().numpy(), feature_cache

    @torch.no_grad()
    def act_from_feature_cache(
        self,
        observation: Dict,
        feature_cache: Dict[str, np.ndarray],
        deterministic: bool = False,
        prev_pid_summary: Optional[np.ndarray] = None,
        prev_pid_mask: float = 0.0,
    ) -> np.ndarray:
        """Sample a trajectory from cached frozen features without rerunning perception."""
        self._set_eval_mode()

        target_point = observation.get('target_point')
        command = observation.get('command')
        target_point_t = None
        command_t = None
        if target_point is not None:
            target_point_t = torch.from_numpy(np.asarray(target_point, dtype=np.float32)).unsqueeze(0).to(self.device)
        if command is not None:
            command_t = torch.tensor([int(command)], dtype=torch.long, device=self.device)

        prev_pid_t = None
        if prev_pid_summary is not None:
            prev_pid_t = torch.from_numpy(np.asarray(prev_pid_summary, dtype=np.float32)).unsqueeze(0).to(self.device)
        prev_pid_mask_t = torch.tensor([prev_pid_mask], dtype=torch.float32, device=self.device)
        actor_base_t = torch.from_numpy(np.asarray(feature_cache['actor_base_features'], dtype=np.float32)).unsqueeze(0).to(self.device)
        candidates, _, probs, _ = self.actor.policy_distribution_from_base_features(
            actor_base_t,
            target_point=target_point_t,
            command=command_t,
            prev_pid_summary=prev_pid_t,
            prev_pid_mask=prev_pid_mask_t,
        )
        if deterministic:
            mode_idx = probs.argmax(dim=-1)
        else:
            mode_idx = Categorical(probs).sample()
        traj = candidates[mode_idx]
        return traj.squeeze(0).cpu().numpy()

    def update(self, batch) -> Dict[str, float]:
        """
        Update agent using SAC algorithm with V-network updating Q-network.
        Reference: tf2rl/algos/sac.py

        Args:
            batch: Batch of transitions from replay buffer (includes prev_bevs)

        Returns:
            metrics: dict with training metrics
        """
        self._set_train_mode()

        observations = batch.observations
        prev_can_buses = batch.prev_can_buses.float()
        prev_can_bus_masks = batch.prev_can_bus_masks.float()
        pid_summaries = batch.pid_summaries.float()
        prev_pid_summaries = batch.prev_pid_summaries.float()
        prev_pid_summary_masks = batch.prev_pid_summary_masks.float()
        trajectories = batch.trajectories  # [B, fut_ts, 2]
        prev_bevs = batch.prev_bevs  # [B, H*W, C] - prev_bev for each transition
        prev_bev_masks = batch.prev_bev_masks.float()
        rewards = batch.rewards.float()  # [B, 1]
        next_observations = batch.next_observations
        dones = batch.dones.float()  # [B, 1]

        batch_size = trajectories.shape[0]

        # Preprocess observations
        obs = self._preprocess_batch(observations)
        next_obs = self._preprocess_batch(next_observations)

        # Reconstruct rollout-time can_bus deltas for temporal BEV usage.
        self._apply_temporal_can_bus_delta(
            obs['img_metas'],
            observations['can_bus'].to(self.device),
            prev_can_buses.to(self.device),
            (prev_can_bus_masks.to(self.device) > 0.5),
        )
        self._apply_temporal_can_bus_delta(
            next_obs['img_metas'],
            next_observations['can_bus'].to(self.device),
            observations['can_bus'].to(self.device),
            (~dones.squeeze(1).bool()),
        )

        # Ensure trajectories are float32
        trajectories = trajectories.float()

        # Move prev_bevs to device
        prev_bevs = prev_bevs.to(self.device)  # [B, H*W, C]
        prev_bev_masks = prev_bev_masks.to(self.device)
        pid_summaries = pid_summaries.to(self.device)
        prev_pid_summaries = prev_pid_summaries.to(self.device)
        prev_pid_summary_masks = prev_pid_summary_masks.to(self.device)

        # Extract features for current and next observations
        # Use stored prev_bev from replay buffer for temporal consistency
        with torch.no_grad():
            mlvl_feats, new_prev_bev = self._backbone_with_prev_bev_mask(
                obs['rgb'], obs['img_metas'], prev_bevs, prev_bev_masks
            )
            nonterminal_mask = ~dones.squeeze(1).bool()
            next_prev_bev_in = new_prev_bev.clone()
            next_mlvl_feats, next_new_prev_bev = self._backbone_with_prev_bev_mask(
                next_obs['rgb'],
                next_obs['img_metas'],
                next_prev_bev_in,
                nonterminal_mask.float(),
            )

        # Get state vectors and ensure float32
        state = obs['state'].float()  # [B, state_dim]
        next_state = next_obs['state'].float()

        # Get navigation info for current and next observations
        target_point = obs.get('target_point')  # [B, 2] or None
        command = obs.get('command')  # [B] or None
        next_target_point = next_obs.get('target_point')  # [B, 2] or None
        next_command = next_obs.get('command')  # [B] or None

        # ===== Update Critic Q =====
        # Compute target Q using V_target (not Q_target)
        # target_q = reward + gamma * V_target(next_state)
        with torch.no_grad():
            next_v_target = torch.zeros_like(rewards)
            if nonterminal_mask.any():
                idxs = torch.nonzero(nonterminal_mask, as_tuple=False).squeeze(-1)
                next_v_target_nonterminal = self.vf_target(
                    [feat[idxs] for feat in next_mlvl_feats],
                    [next_obs['img_metas'][i] for i in idxs.tolist()],
                    new_prev_bev[idxs].clone(),
                    next_state[idxs],
                    pid_summaries[idxs],
                    torch.ones_like(dones[idxs]),
                    next_target_point[idxs] if next_target_point is not None else None,
                    next_command[idxs] if next_command is not None else None,
                )
                next_v_target[idxs] = next_v_target_nonterminal.float()

            target_q = rewards + (1 - dones) * self.config.gamma * next_v_target
            target_q = torch.clamp(target_q, min=-100, max=100)

            # IMPORTANT: Free next features memory immediately to avoid OOM
            del next_mlvl_feats, next_new_prev_bev
            torch.cuda.empty_cache()

        # Compute current Q-values (with navigation)
        current_q1, current_q2 = self.critic(
            mlvl_feats, obs['img_metas'], prev_bevs,
            state, trajectories, prev_pid_summaries, prev_pid_summary_masks, target_point, command
        )
        current_q1 = current_q1.float()
        current_q2 = current_q2.float()

        # Q loss: MSE between current Q and target Q
        qf1_loss = F.mse_loss(current_q1, target_q)
        qf2_loss = F.mse_loss(current_q2, target_q)
        critic_loss = qf1_loss + qf2_loss

        # Update Q networks
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ===== Update Critic V / Actor (discrete trajectory policy) =====
        target_point = obs.get('target_point')
        command = obs.get('command')

        policy_candidates, policy_log_probs, policy_probs, entropy = self._actor_distribution_batch(
            mlvl_feats, obs['img_metas'], prev_bevs, state,
            target_point=target_point, command=command
        )
        candidate_trajectories = policy_candidates.unsqueeze(0).expand(batch_size, -1, -1, -1)

        with torch.no_grad():
            q1_policy, q2_policy = self.critic.evaluate_candidate_trajectories(
                mlvl_feats, obs['img_metas'], prev_bevs,
                state, candidate_trajectories, prev_pid_summaries, prev_pid_summary_masks, target_point, command
            )
            min_q_policy = torch.min(q1_policy, q2_policy)
            target_v = (
                policy_probs.detach() *
                (min_q_policy - self.alpha.detach() * policy_log_probs.detach())
            ).sum(dim=-1, keepdim=True)

        current_v = self.vf(
            mlvl_feats, obs['img_metas'], prev_bevs,
            state, prev_pid_summaries, prev_pid_summary_masks, target_point, command
        ).float()
        vf_loss = F.mse_loss(current_v, target_v)

        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        self.vf_optimizer.step()

        with torch.no_grad():
            q1_actor, q2_actor = self.critic.evaluate_candidate_trajectories(
                mlvl_feats, obs['img_metas'], prev_bevs,
                state, candidate_trajectories, prev_pid_summaries, prev_pid_summary_masks, target_point, command
            )
            min_q_actor = torch.min(q1_actor, q2_actor)

        actor_loss = (
            policy_probs * (self.alpha.detach() * policy_log_probs - min_q_actor.detach())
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

        expected_q = (policy_probs.detach() * min_q_actor.detach()).sum(dim=-1, keepdim=True)

        return {
            'critic_q_loss': float(critic_loss.item()),
            'critic_v_loss': float(vf_loss.item()),
            'actor_loss': float(actor_loss.item()),
            'alpha': float(self.alpha.item()),
            'traj_entropy': float(entropy.mean().item()),
            'q_value': float(expected_q.mean().item()),
            'v_value': float(current_v.mean().item()),
        }

    def update_from_feature_batch(self, batch) -> Dict[str, float]:
        """Update agent using cached frozen features instead of raw images."""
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
        next_critic_bev_features = batch.next_critic_bev_features.float().to(self.device)
        prev_pid_summaries = batch.prev_pid_summaries.float().to(self.device)
        prev_pid_summary_masks = batch.prev_pid_summary_masks.float().to(self.device)
        pid_summaries = batch.pid_summaries.float().to(self.device)
        trajectories = batch.trajectories.float().to(self.device)
        rewards = batch.rewards.float().to(self.device)
        dones = batch.dones.float().to(self.device)
        batch_size = trajectories.shape[0]

        with torch.no_grad():
            next_v_target = self.vf_target.forward_from_cached(
                next_critic_bev_features,
                next_state,
                pid_summaries,
                torch.ones_like(dones),
                next_target_point,
                next_command,
            ).float()
            target_q = rewards + (1 - dones) * self.config.gamma * next_v_target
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
            target_v = (
                policy_probs.detach() *
                (min_q_policy - self.alpha.detach() * policy_log_probs.detach())
            ).sum(dim=-1, keepdim=True)

        current_v = self.vf.forward_from_cached(
            critic_bev_features,
            state,
            prev_pid_summaries,
            prev_pid_summary_masks,
            target_point,
            command,
        ).float()
        vf_loss = F.mse_loss(current_v, target_v)

        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        self.vf_optimizer.step()

        with torch.no_grad():
            q1_actor, q2_actor = self.critic.evaluate_candidate_trajectories_from_cached(
                critic_bev_features,
                state,
                candidate_trajectories,
                prev_pid_summaries,
                prev_pid_summary_masks,
                target_point,
                command,
            )
            min_q_actor = torch.min(q1_actor, q2_actor)

        actor_loss = (
            policy_probs * (self.alpha.detach() * policy_log_probs - min_q_actor.detach())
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
        expected_q = (policy_probs.detach() * min_q_actor.detach()).sum(dim=-1, keepdim=True)

        return {
            'critic_q_loss': float(critic_loss.item()),
            'critic_v_loss': float(vf_loss.item()),
            'actor_loss': float(actor_loss.item()),
            'alpha': float(self.alpha.item()),
            'traj_entropy': float(entropy.mean().item()),
            'q_value': float(expected_q.mean().item()),
            'v_value': float(current_v.mean().item()),
        }

    def _preprocess_batch(self, observations: Dict) -> Dict:
        """Preprocess a batch of observations using the same inference pipeline.

        This ensures training preprocessing matches inference preprocessing exactly.
        """
        rgb = observations['rgb']  # [B, 6, H, W, 3] numpy or tensor
        state = observations['state'].to(self.device)  # [B, state_dim]

        batch_size = rgb.shape[0]

        # Replay sampling promotes uint8 camera frames to float tensors; cast them
        # back so the VAD inference pipeline sees the same image dtype as rollout.
        if torch.is_tensor(rgb):
            rgb = rgb.detach().cpu().numpy()
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

        # Convert state/can_bus to numpy for preprocessing.
        state_np = state.cpu().numpy() if torch.is_tensor(state) else state
        can_bus_tensor = observations.get('can_bus')
        can_bus_np = can_bus_tensor.cpu().numpy() if torch.is_tensor(can_bus_tensor) else can_bus_tensor

        processed_imgs = []
        img_metas_list = []

        for i in range(batch_size):
            can_bus = np.zeros(18, dtype=np.float32)
            if can_bus_np is not None:
                can_bus = np.asarray(can_bus_np[i], dtype=np.float32).copy()
            elif state_np.shape[1] >= 16:
                can_bus[0] = state_np[i, 13]  # x position
                can_bus[1] = -state_np[i, 14]  # y position (negated to match VAD coords)
                # Match the original VAD runtime agent: raw can_bus keeps z at 0.
                can_bus[2] = 0.0
                can_bus[7] = state_np[i, 0]  # speed
                if state_np.shape[1] >= 13:
                    can_bus[10] = state_np[i, 10]  # acceleration.x
                    can_bus[11] = -state_np[i, 11]  # acceleration.y
                    can_bus[12] = state_np[i, 12]  # acceleration.z
                if state_np.shape[1] >= 10:
                    can_bus[13] = -state_np[i, 7]  # angular_velocity.x
                    can_bus[14] = -state_np[i, 8]  # angular_velocity.y
                    can_bus[15] = -state_np[i, 9]  # angular_velocity.z

                # Get yaw from state[18] if available
                if state_np.shape[1] >= 19:
                    yaw_deg = state_np[i, 18]
                    yaw_rad = np.radians(yaw_deg)
                else:
                    vx, vy = state_np[i, 4], state_np[i, 5]
                    yaw_rad = np.arctan2(vy, vx) if (abs(vx) > 0.01 or abs(vy) > 0.01) else 0.0

                # Compute quaternion from yaw
                qw = np.cos(yaw_rad / 2)
                qz = np.sin(yaw_rad / 2)
                can_bus[3:7] = [qw, 0.0, 0.0, qz]

                can_bus[16] = yaw_rad  # theta in radians
                can_bus[17] = np.degrees(yaw_rad)  # theta in degrees

            ego_fut_cmd = np.zeros(6, dtype=np.float32)
            command_val = 3
            if 'command' in observations:
                cmd_source = observations['command']
                if torch.is_tensor(cmd_source):
                    command_val = int(cmd_source[i].item())
                else:
                    command_val = int(cmd_source[i])
            command_val = max(1, min(6, command_val))
            ego_fut_cmd[command_val - 1] = 1.0

            scene_token = observations.get('scene_token', [' '] * batch_size)[i] if 'scene_token' in observations else ' '
            timestamp = observations.get('timestamp', torch.zeros(batch_size, device=state.device))[i].item() if 'timestamp' in observations else 0.0
            results, ego_fut_cmd, l2g_r_mat, l2g_t = self._build_vad_results(
                rgb_frames=rgb[i],
                can_bus=can_bus,
                command_val=command_val,
                scene_token=scene_token,
                timestamp=timestamp,
            )
            img, img_metas = self._run_inference_pipeline_on_results(results, l2g_r_mat, l2g_t, ego_fut_cmd)
            processed_imgs.append(img)
            img_metas_list.append(img_metas)

        # Stack processed images: list of [6, 3, H, W] -> [B, 6, 3, H, W]
        rgb_processed = torch.stack(processed_imgs).to(self.device)

        # Extract navigation info from batch observations
        target_points = observations.get('target_point')  # [B, 2] or None
        commands = observations.get('command')  # [B] or None

        if target_points is not None and torch.is_tensor(target_points):
            target_points = target_points.to(self.device)
        if commands is not None and torch.is_tensor(commands):
            commands = commands.to(self.device)

        return {
            'rgb': rgb_processed,
            'state': state,
            'img_metas': img_metas_list,
            'target_point': target_points,
            'command': commands,
        }

    def _apply_temporal_can_bus_delta(
        self,
        img_metas_list: list,
        current_can_buses: torch.Tensor,
        prev_can_buses: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        """Rewrite can_bus to the rollout-time delta format expected when prev_bev is present."""
        current_np = current_can_buses.detach().cpu().numpy()
        prev_np = prev_can_buses.detach().cpu().numpy()
        valid_np = valid_mask.detach().cpu().numpy().astype(bool)

        for i, img_meta in enumerate(img_metas_list):
            cur_can_bus = np.asarray(current_np[i], dtype=np.float32).copy()
            if not valid_np[i]:
                cur_can_bus[:3] = 0.0
                cur_can_bus[-1] = 0.0
                img_meta['can_bus'] = [float(x) for x in cur_can_bus]
                continue

            prev_can_bus = np.asarray(prev_np[i], dtype=np.float32).copy()
            cur_can_bus[:3] -= prev_can_bus[:3]
            cur_can_bus[-1] -= prev_can_bus[-1]
            img_meta['can_bus'] = [float(x) for x in cur_can_bus]

    def _backbone_with_prev_bev_mask(
        self,
        rgb: torch.Tensor,
        img_metas: list,
        prev_bevs: torch.Tensor,
        prev_bev_masks: torch.Tensor,
    ):
        """Run the backbone with exact rollout semantics one sample at a time."""
        batch_size = rgb.shape[0]
        use_prev_mask = prev_bev_masks > 0.5
        mlvl_feats_full = None
        bev_full = None

        for i in range(batch_size):
            prev_bev = prev_bevs[i:i + 1] if use_prev_mask[i] else None
            feats_part, bev_part = self.backbone(
                rgb[i:i + 1],
                [img_metas[i]],
                prev_bev,
            )
            if mlvl_feats_full is None:
                mlvl_feats_full = []
                for feat in feats_part:
                    full_shape = (batch_size,) + tuple(feat.shape[1:])
                    mlvl_feats_full.append(feat.new_zeros(full_shape))
            if bev_full is None:
                bev_full = bev_part.new_zeros((batch_size,) + tuple(bev_part.shape[1:]))
            for lvl, feat in enumerate(feats_part):
                mlvl_feats_full[lvl][i:i + 1] = feat
            bev_full[i:i + 1] = bev_part

        return mlvl_feats_full, bev_full

    def _actor_distribution_batch(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the full categorical trajectory distribution for a batch."""
        batch_size = state.shape[0]

        with torch.no_grad():
            ego_his_trajs = torch.zeros(batch_size, 10, 2).to(self.device)
            outs = self.actor.vad_head(
                mlvl_feats,
                img_metas,
                prev_bev=prev_bev,
                ego_his_trajs=ego_his_trajs,
                ego_lcf_feat=None,
            )

        ego_feats = self.actor._compute_ego_features(outs, ego_his_trajs, None, target_point, command)
        return self.actor._policy_distribution(ego_feats)

    def _actor_forward_batch(
        self,
        mlvl_feats: list,
        img_metas: list,
        prev_bev: Optional[torch.Tensor],
        state: torch.Tensor,
        target_point: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Actor forward pass for batch with navigation.
        """
        candidates, log_probs, probs, entropy = self._actor_distribution_batch(
            mlvl_feats, img_metas, prev_bev, state, target_point=target_point, command=command
        )
        mode_idx = Categorical(probs).sample()
        traj = candidates[mode_idx]
        log_prob = log_probs.gather(1, mode_idx.unsqueeze(1))
        return traj, log_prob, entropy, mode_idx

    def _soft_update_target(self):
        """Soft update target value network (V-network based SAC)."""
        tau = self.config.tau
        for param, target_param in zip(self.vf.parameters(), self.vf_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def _optimizer_to_device(self, optimizer: Optional[torch.optim.Optimizer]) -> None:
        """Move optimizer state tensors onto the active device after checkpoint load."""
        if optimizer is None:
            return
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)

    def _filtered_module_state_dict(self, module: nn.Module) -> Dict[str, torch.Tensor]:
        """Drop duplicated frozen VAD weights from checkpoints."""
        state = module.state_dict()
        return {
            key: value
            for key, value in state.items()
            if not key.startswith('vad_head.')
        }

    def reset_temporal_state(self):
        """Reset temporal state for new episode (similar to VAD scene change)."""
        self.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
        }

    def state_dict(self):
        """Get full training state dict (models + optimizers + temperature state)."""
        return {
            'actor': self._filtered_module_state_dict(self.actor),
            'critic': self._filtered_module_state_dict(self.critic),
            'vf': self._filtered_module_state_dict(self.vf),
            'vf_target': self._filtered_module_state_dict(self.vf_target),
            'log_alpha': self.log_alpha.detach().cpu(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'vf_optimizer': self.vf_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict() if self.alpha_optimizer is not None else None,
        }

    def load_state_dict(self, state_dict, load_optimizers: bool = True):
        """Load training state dict with optional optimizer restoration."""
        self.actor.load_state_dict(state_dict['actor'], strict=False)
        self.critic.load_state_dict(state_dict['critic'], strict=False)
        # Handle both old (critic_target) and new (vf/vf_target) checkpoints
        if 'vf' in state_dict:
            self.vf.load_state_dict(state_dict['vf'], strict=False)
        if 'vf_target' in state_dict:
            self.vf_target.load_state_dict(state_dict['vf_target'], strict=False)
        elif 'critic_target' in state_dict:
            # Backward compatibility: load old checkpoint
            print("[VADSACAgentV2] Warning: Loading old checkpoint without V-network")
        if 'log_alpha' in state_dict:
            self.log_alpha.data.copy_(state_dict['log_alpha'].to(self.device))

        if load_optimizers and 'actor_optimizer' in state_dict:
            self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
            self._optimizer_to_device(self.actor_optimizer)
        if load_optimizers and 'critic_optimizer' in state_dict:
            self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])
            self._optimizer_to_device(self.critic_optimizer)
        if load_optimizers and 'vf_optimizer' in state_dict:
            self.vf_optimizer.load_state_dict(state_dict['vf_optimizer'])
            self._optimizer_to_device(self.vf_optimizer)
        if load_optimizers and self.alpha_optimizer is not None and state_dict.get('alpha_optimizer') is not None:
            self.alpha_optimizer.load_state_dict(state_dict['alpha_optimizer'])
            self._optimizer_to_device(self.alpha_optimizer)

        self._set_eval_mode()


def build_model(cfg):
    """Build model from config."""
    from mmcv.models.builder import build_detector
    return build_detector(cfg)
