"""
VAD-RL Head for Bench2Drive
============================

Extends VADHead with VADV2-style trajectory cluster selection for RL training.
Only modifies the planning head; keeps BEV encoder, perception, and prediction frozen.

Features:
- Pre-generated trajectory candidates (4096 diverse maneuvers)
- Supports: straight, turns, lane changes, U-turns, stop-and-go, emergency maneuvers
- Trajectory format: [N, 6, 2] (6 timesteps, x/y coordinates)
- Loaded from .npy file or initialized randomly

Usage:
    # 1. Generate trajectory candidates (run once)
    python generate_trajectory_candidates.py --output ./trajectory_candidates_4096.npy

    # 2. In model config, replace VADHead with VADRLHead
    model = dict(
        pts_bbox_head=dict(
            type='VADRLHead',  # instead of 'VADHead'
            ...  # other VAD config
            # RL-specific parameters
            num_traj_modes=256,
            num_traj_modes_eval=4096,
            traj_candidates_path='./trajectory_candidates_4096_fixed.npy',  # Pre-generated trajectories
        )
    )
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.models.builder import HEADS
from mmcv.models.dense_heads.VAD_head import VADHead
from torch.distributions import Categorical


@HEADS.register_module()
class VADRLHead(VADHead):
    """
    VAD Head with RL-based trajectory cluster selection.

    Key differences from VADHead:
    1. Replaces ego_fut_decoder (regression) with trajectory mode selector
    2. Maintains learnable trajectory candidates (cluster)
    3. Outputs probability distribution over trajectory modes
    4. Compatible with SAC/PPO training

    The forward() method is modified to return RL-compatible outputs while
    maintaining the same interface as VADHead for perception/prediction.
    """

    def __init__(self,
                 # VAD params (passed to parent)
                 *args,
                 # RL-specific params
                 num_traj_modes=256,
                 num_traj_modes_eval=4096,
                 traj_selection_hidden_dim=256,
                 freeze_perception=True,
                 freeze_prediction=True,
                 traj_candidates_path=None,  # Path to pre-generated trajectory candidates .npy file
                 **kwargs):

        # Call parent init first
        super().__init__(*args, **kwargs)

        self.num_traj_modes = num_traj_modes
        self.num_traj_modes_eval = num_traj_modes_eval
        self.traj_selection_hidden_dim = traj_selection_hidden_dim

        # Delete original regression decoder (we'll use mode selection instead)
        if hasattr(self, 'ego_fut_decoder'):
            del self.ego_fut_decoder

        # Trajectory candidate bank: [num_modes_eval, fut_ts, 2]
        # Each mode is a candidate trajectory (x, y) for fut_ts steps
        # Load from file if provided, otherwise use random initialization
        self.traj_candidates = self._load_trajectory_candidates(
            traj_candidates_path, num_traj_modes_eval, self.fut_ts
        )

        # Optionally make trajectory candidates trainable (default: False = fixed)
        # If False, trajectories are fixed anchors (like VADV2)
        # If True, trajectories can be fine-tuned during RL training
        self.traj_candidates.requires_grad = kwargs.get('trainable_trajectories', False)

        # Trajectory mode selector network
        # Compute ego_feat_dim the same way as original VADHead
        ego_feat_dim = self.embed_dims * 2
        if self.ego_lcf_feat_idx is not None:
            ego_feat_dim += len(self.ego_lcf_feat_idx)

        self.mode_feature_encoder = nn.Sequential(
            nn.Linear(ego_feat_dim, traj_selection_hidden_dim),
            nn.LayerNorm(traj_selection_hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Score network: predict logit for each trajectory mode
        self.mode_score_net = nn.Sequential(
            nn.Linear(traj_selection_hidden_dim + self.fut_ts * 2, traj_selection_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(traj_selection_hidden_dim, 1),
        )

        # Action converter: first step of trajectory -> (steer, throttle)
        self.action_head = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

        # Freeze components if requested
        if freeze_perception:
            self._freeze_perception()
        if freeze_prediction:
            self._freeze_prediction()

        print(f"[VADRLHead] Initialized with {num_traj_modes} training modes")
        print(f"  - Trajectory candidates: {num_traj_modes_eval}")
        print(f"  - Trajectory source: {'loaded from ' + traj_candidates_path if traj_candidates_path and os.path.exists(traj_candidates_path) else 'random initialization'}")
        print(f"  - Ego feature dim: {ego_feat_dim}")
        print(f"  - Trainable params: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")

    def _load_trajectory_candidates(self, traj_candidates_path, num_modes_eval, fut_ts):
        """
        Load trajectory candidates from .npy file or initialize randomly.

        Args:
            traj_candidates_path: Path to .npy file with shape [N, 12, 2] or [N, 6, 2]
            num_modes_eval: Number of modes to use for evaluation
            fut_ts: Number of future timesteps (should match saved trajectories)

        Returns:
            traj_candidates: nn.Parameter with shape [num_modes_eval, fut_ts, 2]
        """
        if traj_candidates_path and os.path.exists(traj_candidates_path):
            # Load pre-generated trajectories
            candidates = np.load(traj_candidates_path)
            print(f"[VADRLHead] Loaded trajectory candidates from {traj_candidates_path}")
            print(f"  - Shape: {candidates.shape}")

            # Ensure correct shape (interpolate timesteps if needed)
            if candidates.shape[1] != fut_ts:
                print(f"[VADRLHead] Warning: Loaded trajectories have {candidates.shape[1]} timesteps, "
                      f"but model expects {fut_ts}. Interpolating...")
                # Simple linear interpolation without scipy
                old_timesteps = np.linspace(0, 1, candidates.shape[1])
                new_timesteps = np.linspace(0, 1, fut_ts)
                new_candidates = np.zeros((candidates.shape[0], fut_ts, 2))

                for i in range(candidates.shape[0]):
                    for j in range(2):  # x and y
                        # Linear interpolation
                        new_candidates[i, :, j] = np.interp(
                            new_timesteps, old_timesteps, candidates[i, :, j]
                        )
                candidates = new_candidates

            # Take subset if more than needed, pad if less
            if candidates.shape[0] >= num_modes_eval:
                candidates = candidates[:num_modes_eval]
            else:
                # Pad with random trajectories
                pad_count = num_modes_eval - candidates.shape[0]
                pad_candidates = np.random.randn(pad_count, fut_ts, 2) * 0.01
                candidates = np.concatenate([candidates, pad_candidates], axis=0)

            return nn.Parameter(torch.from_numpy(candidates).float())
        else:
            # Random initialization
            if traj_candidates_path:
                print(f"[VADRLHead] Warning: Trajectory file not found at {traj_candidates_path}")
                print(f"  - Using random initialization")
            return nn.Parameter(torch.randn(num_modes_eval, fut_ts, 2) * 0.01)

    def _freeze_perception(self):
        """Freeze perception components (backbone, BEV encoder, detection, map)."""
        # Transformer encoder (BEV encoding)
        if hasattr(self, 'transformer') and hasattr(self.transformer, 'encoder'):
            for p in self.transformer.encoder.parameters():
                p.requires_grad = False

        # Detection heads
        if hasattr(self, 'cls_branches'):
            for p in self.cls_branches.parameters():
                p.requires_grad = False
        if hasattr(self, 'reg_branches'):
            for p in self.reg_branches.parameters():
                p.requires_grad = False

        # Map heads
        if hasattr(self, 'map_cls_branches'):
            for p in self.map_cls_branches.parameters():
                p.requires_grad = False
        if hasattr(self, 'map_reg_branches'):
            for p in self.map_reg_branches.parameters():
                p.requires_grad = False

        print("[VADRLHead] Frozen perception components")

    def _freeze_prediction(self):
        """Freeze prediction components (motion decoder, trajectory branches)."""
        if self.motion_decoder is not None:
            for p in self.motion_decoder.parameters():
                p.requires_grad = False
        if hasattr(self, 'traj_branches'):
            for p in self.traj_branches.parameters():
                p.requires_grad = False
        if hasattr(self, 'traj_cls_branches'):
            for p in self.traj_cls_branches.parameters():
                p.requires_grad = False

        # Also freeze interaction components that are part of prediction
        if hasattr(self, 'agent_fus_mlp'):
            for p in self.agent_fus_mlp.parameters():
                p.requires_grad = False

        print("[VADRLHead] Frozen prediction components")

    def _compute_ego_features(self, bev_embed, hs, map_hs, outputs_coords_bev,
                              outputs_classes, ego_his_trajs, ego_lcf_feat):
        """
        Compute ego features for planning (same logic as parent forward).

        Returns:
            ego_feats: [B, 1, ego_feat_dim] features before planning head
        """
        batch = bev_embed.shape[0]

        # Ego history encoding
        if self.ego_his_encoder is not None:
            ego_his_feats = self.ego_his_encoder(ego_his_trajs)  # [B, 1, dim]
        else:
            ego_his_feats = self.ego_query.weight.unsqueeze(0).repeat(batch, 1, 1)

        # Interaction
        ego_query = ego_his_feats
        ego_pos = torch.zeros((batch, 1, 2), device=ego_query.device)
        ego_pos_emb = self.ego_agent_pos_mlp(ego_pos)

        # Agent interaction
        agent_conf = outputs_classes[-1]
        motion_hs = hs[-1].permute(1, 0, 2)  # [A, B, D]
        num_agent = motion_hs.shape[0]
        agent_query = motion_hs.reshape(batch, num_agent, -1)
        agent_query = self.agent_fus_mlp(agent_query)  # [B, A, D]
        agent_pos = outputs_coords_bev[-1]
        agent_query, agent_pos, agent_mask = self.select_and_pad_query(
            agent_query, agent_pos, agent_conf,
            score_thresh=self.query_thresh, use_fix_pad=self.query_use_fix_pad
        )
        agent_pos_emb = self.ego_agent_pos_mlp(agent_pos)

        # ego <-> agent interaction
        ego_agent_query = self.ego_agent_decoder(
            query=ego_query.permute(1, 0, 2),
            key=agent_query.permute(1, 0, 2),
            value=agent_query.permute(1, 0, 2),
            query_pos=ego_pos_emb.permute(1, 0, 2),
            key_pos=agent_pos_emb.permute(1, 0, 2),
            key_padding_mask=agent_mask)

        # ego <-> map interaction
        ego_pos = torch.zeros((batch, 1, 2), device=agent_query.device)
        ego_pos_emb = self.ego_map_pos_mlp(ego_pos)
        map_query = map_hs[-1].view(batch, self.map_num_vec, self.map_num_pts_per_vec, -1)
        map_query = self.lane_encoder(map_query)  # [B, P, D]
        map_conf = self.map_cls_branches[-1](
            map_hs[-1].view(batch, self.map_num_vec, self.map_num_pts_per_vec, -1).mean(2)
        )

        # Get map positions
        map_pos = self.map_reg_branches[-1](map_hs[-1])
        reference = self.map_transform_box(map_pos)[1]  # Get points
        batch_idx, num_map = reference.shape[:2]
        map_dis = torch.sqrt(reference[..., 0]**2 + reference[..., 1]**2)
        min_map_pos_idx = map_dis.argmin(dim=-1).flatten()
        min_map_pos = reference.flatten(0, 1)
        min_map_pos = min_map_pos[range(min_map_pos.shape[0]), min_map_pos_idx]
        min_map_pos = min_map_pos.view(batch_idx, num_map, 2)

        map_query, map_pos, map_mask = self.select_and_pad_query(
            map_query, min_map_pos, map_conf,
            score_thresh=self.query_thresh, use_fix_pad=self.query_use_fix_pad
        )
        map_pos_emb = self.ego_map_pos_mlp(map_pos)
        ego_map_query = self.ego_map_decoder(
            query=ego_agent_query,
            key=map_query.permute(1, 0, 2),
            value=map_query.permute(1, 0, 2),
            query_pos=ego_pos_emb.permute(1, 0, 2),
            key_pos=map_pos_emb.permute(1, 0, 2),
            key_padding_mask=map_mask)

        # Combine ego features (same as original)
        if self.ego_his_encoder is not None and self.ego_lcf_feat_idx is not None:
            ego_feats = torch.cat(
                [ego_his_feats,
                 ego_map_query.permute(1, 0, 2),
                 ego_lcf_feat.squeeze(1)[..., self.ego_lcf_feat_idx]],
                dim=-1
            )
        elif self.ego_his_encoder is not None and self.ego_lcf_feat_idx is None:
            ego_feats = torch.cat(
                [ego_his_feats,
                 ego_map_query.permute(1, 0, 2)],
                dim=-1
            )
        elif self.ego_his_encoder is None and self.ego_lcf_feat_idx is not None:
            ego_feats = torch.cat(
                [ego_agent_query.permute(1, 0, 2),
                 ego_map_query.permute(1, 0, 2),
                 ego_lcf_feat.squeeze(1)[..., self.ego_lcf_feat_idx]],
                dim=-1
            )
        else:
            ego_feats = torch.cat(
                [ego_agent_query.permute(1, 0, 2),
                 ego_map_query.permute(1, 0, 2)],
                dim=-1
            )

        return ego_feats

    def select_trajectory(self, ego_feats, deterministic=False):
        """
        Select trajectory from candidates using RL-style mode selection.

        Args:
            ego_feats: [B, 1, ego_feat_dim] ego features
            deterministic: if True, select best mode; else sample

        Returns:
            dict with:
                - actions: [B, 2] (steer, throttle)
                - trajectories: [B, fut_ts, 2]
                - log_probs: [B, 1]
                - entropy: [B, 1]
                - mode_probs: [B, num_modes]
                - mode_idx: [B]
        """
        batch_size = ego_feats.shape[0]
        device = ego_feats.device

        # Squeeze the time dimension (it's always 1 for ego)
        ego_feats = ego_feats.squeeze(1)  # [B, ego_feat_dim]

        # Encode ego features
        encoded = self.mode_feature_encoder(ego_feats)  # [B, hidden_dim]

        # Get trajectory candidates
        num_modes = self.num_traj_modes if self.training else self.num_traj_modes_eval
        candidates = self.traj_candidates[:num_modes]  # [num_modes, fut_ts, 2]
        candidates_flat = candidates.view(num_modes, -1)  # [num_modes, fut_ts*2]

        # Compute scores for each candidate
        encoded_exp = encoded.unsqueeze(1).expand(-1, num_modes, -1)  # [B, num_modes, hidden_dim]
        candidates_exp = candidates_flat.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_modes, fut_ts*2]

        score_input = torch.cat([encoded_exp, candidates_exp], dim=-1)
        scores = self.mode_score_net(score_input).squeeze(-1)  # [B, num_modes]

        # Convert to probability
        log_probs = F.log_softmax(scores, dim=-1)
        probs = log_probs.exp()

        # Sample or select best
        if deterministic:
            mode_idx = probs.argmax(dim=-1)
        else:
            mode_idx = Categorical(probs).sample()

        # Get selected trajectory
        selected_traj = candidates[mode_idx]  # [B, fut_ts, 2]

        # Get log prob of selected mode
        selected_log_prob = log_probs.gather(1, mode_idx.unsqueeze(1))

        # Compute entropy
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)

        # Convert first step to action
        first_step = selected_traj[:, 0, :]  # [B, 2]
        actions = self.action_head(first_step)  # [B, 2]

        return {
            'actions': actions,
            'trajectories': selected_traj,
            'log_probs': selected_log_prob,
            'entropy': entropy,
            'mode_probs': probs,
            'mode_idx': mode_idx,
        }

    def forward(self,
                mlvl_feats,
                img_metas,
                prev_bev=None,
                only_bev=False,
                ego_his_trajs=None,
                ego_lcf_feat=None,
                deterministic=False):
        """
        Forward pass with RL-based planning.

        This overrides the parent forward to use trajectory cluster selection
        instead of regression-based planning.

        Args:
            mlvl_feats: multi-level image features
            img_metas: image metadata
            prev_bev: previous BEV features
            only_bev: only compute BEV features
            ego_his_trajs: ego history trajectories
            ego_lcf_feat: ego low-control features
            deterministic: for RL inference (select best vs sample)

        Returns:
            outs: dict with all outputs including RL-specific ones
        """
        # Get parent forward outputs (perception + prediction)
        # We need to replicate the parent logic to get intermediate features
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype = mlvl_feats[0].dtype
        object_query_embeds = self.query_embedding.weight.to(dtype)

        if self.map_query_embed_type == 'all_pts':
            map_query_embeds = self.map_query_embedding.weight.to(dtype)
        elif self.map_query_embed_type == 'instance_pts':
            map_pts_embeds = self.map_pts_embedding.weight.unsqueeze(0)
            map_instance_embeds = self.map_instance_embedding.weight.unsqueeze(1)
            map_query_embeds = (map_pts_embeds + map_instance_embeds).flatten(0, 1).to(dtype)

        bev_queries = self.bev_embedding.weight.to(dtype)

        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w),
                               device=bev_queries.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)

        if only_bev:
            return self.transformer.get_bev_features(
                mlvl_feats, bev_queries, self.bev_h, self.bev_w,
                grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w),
                bev_pos=bev_pos, img_metas=img_metas, prev_bev=prev_bev)

        # Full forward pass
        outputs = self.transformer(
            mlvl_feats, bev_queries, object_query_embeds, map_query_embeds,
            self.bev_h, self.bev_w,
            grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w),
            bev_pos=bev_pos,
            reg_branches=self.reg_branches if self.with_box_refine else None,
            cls_branches=self.cls_branches if self.as_two_stage else None,
            map_reg_branches=self.map_reg_branches if self.with_box_refine else None,
            map_cls_branches=self.map_cls_branches if self.as_two_stage else None,
            img_metas=img_metas, prev_bev=prev_bev)

        bev_embed, hs, init_reference, inter_references, \
            map_hs, map_init_reference, map_inter_references = outputs

        # Process detection outputs
        hs = hs.permute(0, 2, 1, 3)
        outputs_classes = []
        outputs_coords = []
        outputs_coords_bev = []
        outputs_trajs = []
        outputs_trajs_classes = []

        map_hs = map_hs.permute(0, 2, 1, 3)
        map_outputs_classes = []
        map_outputs_coords = []
        map_outputs_pts_coords = []

        for lvl in range(hs.shape[0]):
            reference = init_reference if lvl == 0 else inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            outputs_class = self.cls_branches[lvl](hs[lvl])
            tmp = self.reg_branches[lvl](hs[lvl])
            tmp[..., 0:2] = tmp[..., 0:2] + reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            outputs_coords_bev.append(tmp[..., 0:2].clone().detach())
            tmp[..., 4:5] = tmp[..., 4:5] + reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()
            tmp[..., 0:1] = (tmp[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])
            tmp[..., 1:2] = (tmp[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])
            tmp[..., 4:5] = (tmp[..., 4:5] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])
            outputs_coords.append(tmp)
            outputs_classes.append(outputs_class)

        for lvl in range(map_hs.shape[0]):
            reference = map_init_reference if lvl == 0 else map_inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            map_outputs_class = self.map_cls_branches[lvl](
                map_hs[lvl].view(bs, self.map_num_vec, self.map_num_pts_per_vec, -1).mean(2))
            tmp = self.map_reg_branches[lvl](map_hs[lvl])
            tmp[..., 0:2] += reference[..., 0:2]
            tmp = tmp.sigmoid()
            map_outputs_coord, map_outputs_pts_coord = self.map_transform_box(tmp)
            map_outputs_classes.append(map_outputs_class)
            map_outputs_coords.append(map_outputs_coord)
            map_outputs_pts_coords.append(map_outputs_pts_coord)

        # Motion prediction
        if self.motion_decoder is not None:
            batch_size, num_agent = outputs_coords_bev[-1].shape[:2]
            motion_query = hs[-1].permute(1, 0, 2)
            mode_query = self.motion_mode_query.weight
            motion_query = (motion_query[:, None, :, :] + mode_query[None, :, None, :]).flatten(0, 1)

            if self.use_pe:
                motion_coords = outputs_coords_bev[-1]
                motion_pos = self.pos_mlp_sa(motion_coords)
                motion_pos = motion_pos.unsqueeze(2).repeat(1, 1, self.fut_mode, 1).flatten(1, 2)
                motion_pos = motion_pos.permute(1, 0, 2)
            else:
                motion_pos = None

            motion_hs = self.motion_decoder(query=motion_query, key=motion_query,
                                           value=motion_query, query_pos=motion_pos,
                                           key_pos=motion_pos)

            if self.motion_map_decoder is not None:
                motion_coords = outputs_coords_bev[-1].unsqueeze(2).repeat(1, 1, self.fut_mode, 1).flatten(1, 2)
                map_query_tmp = map_hs[-1].view(batch_size, self.map_num_vec, self.map_num_pts_per_vec, -1)
                map_query_tmp = self.lane_encoder(map_query_tmp)
                map_score = map_outputs_classes[-1]
                map_pos_tmp = map_outputs_pts_coords[-1]
                map_query_tmp, map_pos_tmp, key_padding_mask = self.select_and_pad_pred_map(
                    motion_coords, map_query_tmp, map_score, map_pos_tmp)
                map_query_tmp = map_query_tmp.permute(1, 0, 2)
                ca_motion_query = motion_hs.permute(1, 0, 2).flatten(0, 1).unsqueeze(0)

                if self.use_pe:
                    ca_motion_pos = torch.zeros((1, ca_motion_query.shape[1], 2), device=motion_hs.device)
                    ca_motion_pos = self.pos_mlp(ca_motion_pos)
                    map_pos_tmp = map_pos_tmp.permute(1, 0, 2)
                    map_pos_tmp = self.pos_mlp(map_pos_tmp)
                else:
                    ca_motion_pos, map_pos_tmp = None, None

                ca_motion_query = self.motion_map_decoder(
                    query=ca_motion_query, key=map_query_tmp, value=map_query_tmp,
                    query_pos=ca_motion_pos, key_pos=map_pos_tmp, key_padding_mask=key_padding_mask)
            else:
                ca_motion_query = motion_hs.permute(1, 0, 2).flatten(0, 1).unsqueeze(0)

            motion_hs = motion_hs.permute(1, 0, 2).unflatten(dim=1, sizes=(num_agent, self.fut_mode))
            ca_motion_query = ca_motion_query.squeeze(0).unflatten(dim=0, sizes=(batch_size, num_agent, self.fut_mode))
            motion_hs = torch.cat([motion_hs, ca_motion_query], dim=-1)
        else:
            raise NotImplementedError('Motion decoder required')

        outputs_traj = self.traj_branches[0](motion_hs)
        outputs_trajs.append(outputs_traj)
        outputs_traj_class = self.traj_cls_branches[0](motion_hs)
        outputs_trajs_classes.append(outputs_traj_class.squeeze(-1))

        # Stack outputs
        outputs_classes = torch.stack(outputs_classes)
        outputs_coords = torch.stack(outputs_coords)
        outputs_trajs = torch.stack(outputs_trajs)
        outputs_trajs_classes = torch.stack(outputs_trajs_classes)
        map_outputs_classes = torch.stack(map_outputs_classes)
        map_outputs_coords = torch.stack(map_outputs_coords)
        map_outputs_pts_coords = torch.stack(map_outputs_pts_coords)

        # Planning: Compute ego features and select trajectory
        ego_feats = self._compute_ego_features(
            bev_embed, hs, map_hs, outputs_coords_bev,
            outputs_classes, ego_his_trajs, ego_lcf_feat)

        # RL-based trajectory selection
        rl_out = self.select_trajectory(ego_feats, deterministic=deterministic)

        # Reshape trajectory to match expected format [B, ego_fut_mode, fut_ts, 2]
        # For RL, we use a single selected mode
        outputs_ego_trajs = rl_out['trajectories'].unsqueeze(1)  # [B, 1, fut_ts, 2]

        outs = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            'all_bbox_preds': outputs_coords,
            'all_traj_preds': outputs_trajs.repeat(outputs_classes.shape[0], 1, 1, 1, 1),
            'all_traj_cls_scores': outputs_trajs_classes.repeat(outputs_classes.shape[0], 1, 1, 1),
            'map_all_cls_scores': map_outputs_classes,
            'map_all_bbox_preds': map_outputs_coords,
            'map_all_pts_preds': map_outputs_pts_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
            'map_enc_cls_scores': None,
            'map_enc_bbox_preds': None,
            'map_enc_pts_preds': None,
            'ego_fut_preds': outputs_ego_trajs,
            # RL-specific outputs
            'rl_actions': rl_out['actions'],
            'rl_log_probs': rl_out['log_probs'],
            'rl_entropy': rl_out['entropy'],
            'rl_mode_probs': rl_out['mode_probs'],
            'rl_mode_idx': rl_out['mode_idx'],
            'rl_trajectories': rl_out['trajectories'],
        }

        return outs

    def forward_train(self,
                      mlvl_feats,
                      img_metas,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_map_labels=None,
                      gt_map_pts=None,
                      gt_agent_fut_trajs=None,
                      gt_agent_fut_masks=None,
                      gt_agent_fut_labels=None,
                      gt_ego_fut_trajs=None,
                      gt_ego_fut_masks=None,
                      gt_ego_fut_cmd=None,
                      ego_his_trajs=None,
                      ego_lcf_feat=None,
                      prev_bev=None):
        """
        Training forward with RL-based planning.

        For RL training, we don't compute the original planning losses.
        Instead, we return the RL outputs for the SAC algorithm to use.
        """
        outs = self.forward(mlvl_feats, img_metas, prev_bev=prev_bev,
                           ego_his_trajs=ego_his_trajs, ego_lcf_feat=ego_lcf_feat,
                           deterministic=False)  # Sample during training

        # Compute detection and prediction losses (frozen, but kept for consistency)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs,
                      gt_agent_fut_trajs, gt_agent_fut_masks]
        losses = self.loss(*loss_inputs)

        # Add RL-specific outputs to losses dict
        # The actual RL loss is computed outside by SAC
        losses['rl_log_probs'] = outs['rl_log_probs']
        losses['rl_entropy'] = outs['rl_entropy']
        losses['rl_actions'] = outs['rl_actions']
        losses['rl_trajectories'] = outs['rl_trajectories']

        return losses

    def simple_test_rl(self, mlvl_feats, img_metas, prev_bev=None,
                       ego_his_trajs=None, ego_lcf_feat=None):
        """Test with RL-based planning."""
        outs = self.forward(mlvl_feats, img_metas, prev_bev=prev_bev,
                           ego_his_trajs=ego_his_trajs, ego_lcf_feat=ego_lcf_feat,
                           deterministic=True)  # Select best during inference

        return outs

    def get_trajectory_candidates(self):
        """Get all trajectory candidates for visualization."""
        return self.traj_candidates.data

    def set_traj_candidates(self, candidates):
        """Set trajectory candidates (e.g., from expert demonstrations)."""
        with torch.no_grad():
            num = min(candidates.shape[0], self.num_traj_modes_eval)
            if isinstance(candidates, np.ndarray):
                candidates = torch.from_numpy(candidates).float()
            self.traj_candidates[:num].copy_(candidates[:num].to(self.traj_candidates.device))

    def save_trajectory_candidates(self, save_path):
        """Save current trajectory candidates to a .npy file."""
        candidates = self.traj_candidates.detach().cpu().numpy()
        np.save(save_path, candidates)
        print(f"[VADRLHead] Saved trajectory candidates to {save_path}")
        print(f"  - Shape: {candidates.shape}")

    def visualize_trajectory_candidates(self, num_samples=100, save_path=None):
        """
        Visualize trajectory candidates.

        Args:
            num_samples: Number of trajectories to plot
            save_path: Path to save the figure (optional)
        """
        try:
            import matplotlib.pyplot as plt

            candidates = self.traj_candidates.detach().cpu().numpy()
            indices = np.random.choice(len(candidates), min(num_samples, len(candidates)), replace=False)

            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Plot 1: X-Y trajectories
            ax = axes[0]
            for idx in indices:
                traj = candidates[idx]
                ax.plot(traj[:, 0], traj[:, 1], alpha=0.3, linewidth=0.5)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_title(f'Trajectory Candidates Sample (n={num_samples})')
            ax.grid(True)
            ax.axis('equal')

            # Plot 2: Distribution of final positions
            ax = axes[1]
            final_pos = candidates[:, -1, :]
            ax.scatter(final_pos[:, 0], final_pos[:, 1], alpha=0.3, s=1)
            ax.set_xlabel('Final X (m)')
            ax.set_ylabel('Final Y (m)')
            ax.set_title('Distribution of Final Positions')
            ax.grid(True)
            ax.axis('equal')

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150)
                print(f"[VADRLHead] Visualization saved to {save_path}")
            else:
                plt.show()
            plt.close()

        except ImportError:
            print("[VADRLHead] matplotlib not available, skipping visualization")


class VADRLValueHead(nn.Module):
    """Separate value head for critic (optional, for PPO/A2C)."""

    def __init__(self, ego_feat_dim=512, hidden_dim=256):
        super().__init__()
        self.value_net = nn.Sequential(
            nn.Linear(ego_feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, ego_feats):
        """
        Args:
            ego_feats: [B, ego_feat_dim]
        Returns:
            value: [B, 1]
        """
        return self.value_net(ego_feats)
