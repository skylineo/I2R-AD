#!/usr/bin/env python3
"""
Verify 5-frame consistency across:
1. VAD reference inference vs RL inference
2. RL rollout inference vs SAC update-time frozen-network path

This is an offline synthetic check that does not require CARLA.
"""

import copy
import json
import os
import sys

import torch

PROJECT_ROOT = "/home/tmp2/Bench2Drive"
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "leaderboard", "scripts")
for path in [
    PROJECT_ROOT,
    os.path.join(PROJECT_ROOT, "leaderboard"),
    os.path.join(PROJECT_ROOT, "scenario_runner"),
    "/home/tmp2/Bench2DriveZoo",
    SCRIPTS_DIR,
]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rl.vad_sac_agent_v2 import VADSACAgentV2  # noqa: E402
from rl.vad_sac_config import VADSACConfig  # noqa: E402
from verify_same_frame_rl_vad import (  # noqa: E402
    build_reference_processed,
    make_observation,
    tensor_diff,
    array_diff,
    unwrap_meta,
)
from verify_update_temporal_semantics import batchify  # noqa: E402


def clone_feats(mlvl_feats):
    return [feat.detach().clone() for feat in mlvl_feats]


def head_output_diffs(agent, feats_a, img_metas_a, prev_bev_a, feats_b, img_metas_b, prev_bev_b):
    zeros = torch.zeros(1, 10, 2, device=agent.device)
    prev_bev_a = None if prev_bev_a is None else prev_bev_a.detach().clone()
    prev_bev_b = None if prev_bev_b is None else prev_bev_b.detach().clone()
    with torch.no_grad():
        out_a = agent.actor.vad_head(
            feats_a,
            img_metas_a,
            prev_bev=prev_bev_a,
            ego_his_trajs=zeros,
            ego_lcf_feat=None,
        )
        out_b = agent.actor.vad_head(
            feats_b,
            img_metas_b,
            prev_bev=prev_bev_b,
            ego_his_trajs=zeros,
            ego_lcf_feat=None,
        )

    keys = [
        "bev_embed",
        "all_cls_scores",
        "all_bbox_preds",
        "all_traj_preds",
        "all_traj_cls_scores",
        "map_all_cls_scores",
        "map_all_bbox_preds",
        "map_all_pts_preds",
    ]
    diffs = {}
    for key in keys:
        if key in out_a and key in out_b:
            diffs[key] = tensor_diff(out_a[key], out_b[key])
    return diffs


def max_dict_value(values):
    return max(values.values()) if values else 0.0


def build_observations():
    observations = []
    base_pos = torch.tensor([100.0, 200.0], dtype=torch.float32).numpy()
    base_compass = 0.30
    base_speed = 5.0
    base_accel = torch.tensor([0.2, -0.1], dtype=torch.float32).numpy()
    base_yaw_rate = 0.03
    scene_token = "RouteScenario_test__ep000001"
    num_frames = 5

    for i in range(num_frames):
        pos = base_pos + torch.tensor([0.4 * i, -0.3 * i], dtype=torch.float32).numpy()
        compass = base_compass + 0.02 * i
        speed = base_speed + 0.2 * i
        accel = base_accel + torch.tensor([-0.02 * i, 0.01 * i], dtype=torch.float32).numpy()
        yaw_rate = base_yaw_rate - 0.002 * i
        observations.append(
            make_observation(
                i,
                pos,
                compass,
                speed,
                accel,
                yaw_rate,
                scene_token,
                0.05 * i,
                3,
            )
        )
    return observations


def build_rollout_reference(agent, observations):
    agent.reset_temporal_state()
    rollout = []
    for obs in observations:
        scene_token = obs.get("scene_token", "scene_0")
        if scene_token != agent.prev_frame_info["scene_token"]:
            prev_bev_before = None
        else:
            prev_bev_before = agent.prev_frame_info["prev_bev"]
            prev_bev_before = None if prev_bev_before is None else prev_bev_before.detach().clone()

        _, img_metas, _, mlvl_feats, new_prev_bev = agent._extract_temporal_features(obs)
        rollout.append(
            {
                "img_metas": copy.deepcopy(img_metas),
                "delta_can_bus": copy.deepcopy(img_metas[0]["can_bus"]),
                "prev_bev": prev_bev_before,
                "mlvl_feats": clone_feats(mlvl_feats),
                "new_prev_bev": new_prev_bev.detach().clone(),
            }
        )
    return rollout


def build_reference_temporal_with_feats(agent, observations):
    prev = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    outputs = []
    for obs in observations:
        processed = build_reference_processed(agent, obs)
        img_metas = [copy.deepcopy(processed["img_metas"])]
        img_metas[0]["can_bus"] = torch.tensor(img_metas[0]["can_bus"], dtype=torch.float32).numpy()

        scene_token = obs.get("scene_token", "scene_0")
        if scene_token != prev["scene_token"]:
            prev["prev_bev"] = None
        prev["scene_token"] = scene_token

        prev_bev_in = prev["prev_bev"]
        prev_bev_in_ref = None if prev_bev_in is None else prev_bev_in.detach().clone()
        tmp_pos = copy.deepcopy(img_metas[0]["can_bus"][:3])
        tmp_angle = copy.deepcopy(img_metas[0]["can_bus"][-1])

        if prev_bev_in is not None:
            img_metas[0]["can_bus"][:3] -= prev["prev_pos"]
            img_metas[0]["can_bus"][-1] -= prev["prev_angle"]
        else:
            img_metas[0]["can_bus"][-1] = 0
            img_metas[0]["can_bus"][:3] = 0
        img_metas[0]["can_bus"] = [float(x) for x in img_metas[0]["can_bus"]]

        with torch.no_grad():
            mlvl_feats, new_prev_bev = agent.backbone(processed["rgb"], img_metas, prev_bev_in)

        prev["prev_pos"] = tmp_pos
        prev["prev_angle"] = tmp_angle
        prev["prev_bev"] = new_prev_bev
        outputs.append(
            {
                "img_metas": img_metas,
                "mlvl_feats": clone_feats(mlvl_feats),
                "prev_bev_in": prev_bev_in_ref,
                "new_prev_bev": new_prev_bev.detach().clone(),
            }
        )
    return outputs


def build_inference_report(agent, observations):
    rl_rollout = build_rollout_reference(agent, observations)
    agent.reset_temporal_state()
    ref_temporal = build_reference_temporal_with_feats(agent, observations)

    preprocess_reports = []
    for i, obs in enumerate(observations):
        rl_processed = agent.preprocess_observation(obs)
        rl_meta = unwrap_meta(rl_processed["img_metas"])
        ref_processed = build_reference_processed(agent, obs)
        ref_meta = ref_processed["img_metas"]
        preprocess_reports.append(
            {
                "frame": i,
                "can_bus_diff": array_diff(rl_meta.get("can_bus", []), ref_meta.get("can_bus", [])),
                "lidar2img_diff": array_diff(rl_meta.get("lidar2img", []), ref_meta.get("lidar2img", [])),
                "l2g_r_mat_diff": array_diff(rl_meta.get("l2g_r_mat", []), ref_meta.get("l2g_r_mat", [])),
                "l2g_t_diff": array_diff(rl_meta.get("l2g_t", []), ref_meta.get("l2g_t", [])),
                "ego_fut_cmd_diff": array_diff(rl_meta.get("ego_fut_cmd", []), ref_meta.get("ego_fut_cmd", [])),
            }
        )

    temporal_reports = []
    for i, (rl_frame, ref_frame) in enumerate(zip(rl_rollout, ref_temporal)):
        frozen_diffs = head_output_diffs(
            agent,
            rl_frame["mlvl_feats"],
            rl_frame["img_metas"],
            rl_frame["prev_bev"],
            ref_frame["mlvl_feats"],
            ref_frame["img_metas"],
            ref_frame["prev_bev_in"],
        )
        temporal_reports.append(
            {
                "frame": i,
                "delta_can_bus_diff": array_diff(
                    rl_frame["delta_can_bus"],
                    ref_frame["img_metas"][0]["can_bus"],
                ),
                "prev_bev_input_diff": tensor_diff(
                    rl_frame["prev_bev"],
                    ref_frame["prev_bev_in"],
                ),
                "new_prev_bev_diff": tensor_diff(
                    rl_frame["new_prev_bev"],
                    ref_frame["new_prev_bev"],
                ),
                "frozen_head_max_diff": max_dict_value(frozen_diffs),
                "frozen_head_diffs": frozen_diffs,
            }
        )

    return {
        "preprocess_frames": preprocess_reports,
        "preprocess_summary": {
            "max_can_bus_diff": max(item["can_bus_diff"] for item in preprocess_reports),
            "max_lidar2img_diff": max(item["lidar2img_diff"] for item in preprocess_reports),
            "max_l2g_r_mat_diff": max(item["l2g_r_mat_diff"] for item in preprocess_reports),
            "max_l2g_t_diff": max(item["l2g_t_diff"] for item in preprocess_reports),
            "max_ego_fut_cmd_diff": max(item["ego_fut_cmd_diff"] for item in preprocess_reports),
        },
        "temporal_frames": temporal_reports,
        "temporal_summary": {
            "max_delta_can_bus_diff": max(item["delta_can_bus_diff"] for item in temporal_reports),
            "max_prev_bev_input_diff": max(item["prev_bev_input_diff"] for item in temporal_reports),
            "max_new_prev_bev_diff": max(item["new_prev_bev_diff"] for item in temporal_reports),
            "max_frozen_head_diff": max(item["frozen_head_max_diff"] for item in temporal_reports),
        },
        "rollout": rl_rollout,
    }


def build_update_report(agent, observations, rollout):
    transitions = [(0, 1), (1, 2), (2, 3), (3, 4)]

    obs_batch = batchify([observations[i] for i, _ in transitions], agent.device)
    next_obs_batch = batchify([observations[j] for _, j in transitions], agent.device)

    prev_bevs = []
    prev_bev_masks = []
    prev_can_buses = []
    prev_can_bus_masks = []
    for cur_idx, _ in transitions:
        prev_bev = rollout[cur_idx]["prev_bev"]
        prev_bevs.append(
            prev_bev.squeeze(0).cpu().numpy() if prev_bev is not None else torch.zeros(40000, 256).numpy()
        )
        prev_bev_masks.append(0.0 if prev_bev is None else 1.0)

        prev_idx = cur_idx - 1
        if prev_idx >= 0:
            prev_can_buses.append(observations[prev_idx]["can_bus"])
            prev_can_bus_masks.append(1.0)
        else:
            prev_can_buses.append(torch.zeros(18).numpy())
            prev_can_bus_masks.append(0.0)

    prev_bevs = torch.from_numpy(torch.tensor(prev_bevs).numpy()).float().to(agent.device)
    prev_bev_masks = torch.tensor(prev_bev_masks, dtype=torch.float32, device=agent.device)
    prev_can_buses = torch.from_numpy(torch.tensor(prev_can_buses).numpy()).float().to(agent.device)
    prev_can_bus_masks = torch.tensor(prev_can_bus_masks, dtype=torch.float32, device=agent.device)

    obs = agent._preprocess_batch(obs_batch)
    next_obs = agent._preprocess_batch(next_obs_batch)
    agent._apply_temporal_can_bus_delta(
        obs["img_metas"],
        obs_batch["can_bus"],
        prev_can_buses,
        prev_can_bus_masks > 0.5,
    )
    agent._apply_temporal_can_bus_delta(
        next_obs["img_metas"],
        next_obs_batch["can_bus"],
        obs_batch["can_bus"],
        torch.ones(len(transitions), dtype=torch.bool, device=agent.device),
    )

    current_prev_bevs_ref = prev_bevs.clone()
    with torch.no_grad():
        current_mlvl_feats, current_new_prev_bev = agent._backbone_with_prev_bev_mask(
            obs["rgb"], obs["img_metas"], prev_bevs, prev_bev_masks
        )
        next_mlvl_feats, next_new_prev_bev = agent._backbone_with_prev_bev_mask(
            next_obs["rgb"],
            next_obs["img_metas"],
            current_new_prev_bev.clone(),
            torch.ones(len(transitions), dtype=torch.float32, device=agent.device),
        )

    reports = []
    for batch_idx, (cur_idx, next_idx) in enumerate(transitions):
        current_prev_bev = current_prev_bevs_ref[batch_idx:batch_idx + 1] if prev_bev_masks[batch_idx] > 0.5 else None
        current_head_diffs = head_output_diffs(
            agent,
            [feat[batch_idx:batch_idx + 1] for feat in current_mlvl_feats],
            [copy.deepcopy(obs["img_metas"][batch_idx])],
            current_prev_bev,
            rollout[cur_idx]["mlvl_feats"],
            rollout[cur_idx]["img_metas"],
            rollout[cur_idx]["prev_bev"],
        )
        next_head_diffs = head_output_diffs(
            agent,
            [feat[batch_idx:batch_idx + 1] for feat in next_mlvl_feats],
            [copy.deepcopy(next_obs["img_metas"][batch_idx])],
            current_new_prev_bev[batch_idx:batch_idx + 1].clone(),
            rollout[next_idx]["mlvl_feats"],
            rollout[next_idx]["img_metas"],
            rollout[next_idx]["prev_bev"],
        )

        reports.append(
            {
                "transition": [cur_idx, next_idx],
                "current_prev_bev_input_diff": tensor_diff(current_prev_bev, rollout[cur_idx]["prev_bev"]),
                "current_delta_can_bus_diff": array_diff(
                    obs["img_metas"][batch_idx]["can_bus"],
                    rollout[cur_idx]["delta_can_bus"],
                ),
                "current_new_prev_bev_diff": tensor_diff(
                    current_new_prev_bev[batch_idx:batch_idx + 1],
                    rollout[cur_idx]["new_prev_bev"],
                ),
                "current_frozen_head_max_diff": max_dict_value(current_head_diffs),
                "current_frozen_head_diffs": current_head_diffs,
                "next_prev_bev_input_diff": tensor_diff(
                    current_new_prev_bev[batch_idx:batch_idx + 1],
                    rollout[next_idx]["prev_bev"],
                ),
                "next_delta_can_bus_diff": array_diff(
                    next_obs["img_metas"][batch_idx]["can_bus"],
                    rollout[next_idx]["delta_can_bus"],
                ),
                "next_new_prev_bev_diff": tensor_diff(
                    next_new_prev_bev[batch_idx:batch_idx + 1],
                    rollout[next_idx]["new_prev_bev"],
                ),
                "next_frozen_head_max_diff": max_dict_value(next_head_diffs),
                "next_frozen_head_diffs": next_head_diffs,
            }
        )

    return {
        "transitions": reports,
        "summary": {
            "max_current_prev_bev_input_diff": max(item["current_prev_bev_input_diff"] for item in reports),
            "max_current_delta_can_bus_diff": max(item["current_delta_can_bus_diff"] for item in reports),
            "max_current_new_prev_bev_diff": max(item["current_new_prev_bev_diff"] for item in reports),
            "max_current_frozen_head_diff": max(item["current_frozen_head_max_diff"] for item in reports),
            "max_next_prev_bev_input_diff": max(item["next_prev_bev_input_diff"] for item in reports),
            "max_next_delta_can_bus_diff": max(item["next_delta_can_bus_diff"] for item in reports),
            "max_next_new_prev_bev_diff": max(item["next_new_prev_bev_diff"] for item in reports),
            "max_next_frozen_head_diff": max(item["next_frozen_head_max_diff"] for item in reports),
        },
    }


def main():
    cfg = VADSACConfig()
    agent = VADSACAgentV2(cfg, device=torch.device("cuda"))
    observations = build_observations()

    inference = build_inference_report(agent, observations)
    update = build_update_report(agent, observations, inference["rollout"])

    report = {
        "num_frames": len(observations),
        "inference_stage": {
            "preprocess_frames": inference["preprocess_frames"],
            "preprocess_summary": inference["preprocess_summary"],
            "temporal_frames": inference["temporal_frames"],
            "temporal_summary": inference["temporal_summary"],
        },
        "update_stage": update,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
