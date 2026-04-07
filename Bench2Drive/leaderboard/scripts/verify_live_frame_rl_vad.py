#!/usr/bin/env python3
"""
Live same-frame RL vs VAD consistency verification on real CARLA observations.

Uses the current RL environment to fetch live frames, then compares:
- preprocess/img_metas equivalence against a reference builder that mirrors
  vad_b2d_agent.py field assembly
- temporal can_bus deltas
- prev_bev inputs
- frozen BEV outputs
"""

import copy
import argparse
import json
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = "/home/tmp2/Bench2Drive"
for path in [
    PROJECT_ROOT,
    os.path.join(PROJECT_ROOT, "leaderboard"),
    os.path.join(PROJECT_ROOT, "scenario_runner"),
    "/home/tmp2/Bench2DriveZoo",
]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rl.env import Bench2DriveSACEnv, RLEnvConfig  # noqa: E402
from rl.obs_builder import ObservationConfig  # noqa: E402
from rl.reward import RewardConfig  # noqa: E402
from rl.step_manager import StepManagerConfig  # noqa: E402
from rl.sim_backend import SimulationConfig  # noqa: E402
from rl.vad_sac_agent_v2 import (  # noqa: E402
    LIDAR2EGO,
    VADSACAgentV2,
    get_box_type,
    get_lidar2cam_matrix,
    get_lidar2img_matrix,
)
from rl.vad_sac_config import VADSACConfig  # noqa: E402


def extract_data(value):
    return value.data if hasattr(value, "data") else value


def unwrap_meta(meta):
    return meta[0] if isinstance(meta, list) else meta


def build_reference_processed(agent, obs):
    rgb = obs["rgb"]
    can_bus = obs["can_bus"].astype(np.float32).copy()
    yaw = can_bus[16]

    ego2world = np.eye(4, dtype=np.float32)
    ego2world[0, 0] = np.cos(yaw)
    ego2world[0, 1] = -np.sin(yaw)
    ego2world[1, 0] = np.sin(yaw)
    ego2world[1, 1] = np.cos(yaw)
    ego2world[0, 3] = can_bus[0]
    ego2world[1, 3] = can_bus[1]
    lidar2global = ego2world @ LIDAR2EGO

    ego_fut_cmd = np.zeros(6, dtype=np.float32)
    command_val = max(1, min(6, int(obs["command"])))
    ego_fut_cmd[command_val - 1] = 1.0
    cam_names = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]
    results = {
        "img": [rgb[i] for i in range(6)],
        "lidar2img": [get_lidar2img_matrix(cam) for cam in cam_names],
        "lidar2cam": [get_lidar2cam_matrix(cam) for cam in cam_names],
        "ego_fut_cmd": ego_fut_cmd,
        "can_bus": can_bus,
        "l2g_r_mat": lidar2global[0:3, 0:3],
        "l2g_t": lidar2global[0:3, 3],
        "folder": " ",
        "scene_token": obs.get("scene_token", " "),
        "frame_idx": 0,
        "timestamp": obs.get("timestamp", 0.0),
    }
    if get_box_type is not None:
        results["box_type_3d"], _ = get_box_type("LiDAR")

    results = agent.inference_pipeline(results)
    img_result = results["img"]
    if isinstance(img_result, list) and len(img_result) > 0:
        img = extract_data(img_result[0]).to(agent.device)
    else:
        img = extract_data(img_result).to(agent.device)
    if img.dim() == 4:
        img = img.unsqueeze(0)

    img_metas_data = results.get("img_metas", [{}])
    if isinstance(img_metas_data, list) and len(img_metas_data) > 0:
        img_metas = extract_data(img_metas_data[0])
    elif hasattr(img_metas_data, "data"):
        img_metas = img_metas_data.data
    else:
        img_metas = img_metas_data

    if "can_bus" in img_metas and isinstance(img_metas["can_bus"], np.ndarray):
        img_metas["can_bus"] = [float(x) for x in img_metas["can_bus"]]
    if "l2g_r_mat" not in img_metas or img_metas["l2g_r_mat"] is None:
        img_metas["l2g_r_mat"] = lidar2global[0:3, 0:3].tolist()
    if "l2g_t" not in img_metas or img_metas["l2g_t"] is None:
        img_metas["l2g_t"] = lidar2global[0:3, 3].tolist()
    if "ego_fut_cmd" not in img_metas or img_metas["ego_fut_cmd"] is None:
        img_metas["ego_fut_cmd"] = ego_fut_cmd.tolist()

    return {"rgb": img, "img_metas": img_metas}


def run_reference_temporal(agent, observations):
    prev = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    outputs = []
    for obs in observations:
        processed = build_reference_processed(agent, obs)
        img_metas = [copy.deepcopy(processed["img_metas"])]
        img_metas[0]["can_bus"] = np.asarray(img_metas[0]["can_bus"], dtype=np.float32)

        scene_token = obs.get("scene_token", "scene_0")
        if scene_token != prev["scene_token"]:
            prev["prev_bev"] = None
        prev["scene_token"] = scene_token

        prev_bev_in = prev["prev_bev"]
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
                "mlvl_feats": mlvl_feats,
                "prev_bev_in": prev_bev_in,
                "new_prev_bev": new_prev_bev,
            }
        )
    return outputs


def array_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")


def tensor_diff(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float((a.float() - b.float()).abs().max().item())


def compare_frozen_outputs(agent, rl_frame, ref_frame):
    """Compare frozen VAD outputs beyond BEV on one live frame."""
    zeros = torch.zeros(1, 10, 2, device=agent.device)
    with torch.no_grad():
        rl_out = agent.actor.vad_head(
            rl_frame[3],
            rl_frame[1],
            prev_bev=rl_frame[2],
            ego_his_trajs=zeros,
            ego_lcf_feat=None,
        )
        ref_out = agent.actor.vad_head(
            ref_frame["mlvl_feats"],
            ref_frame["img_metas"],
            prev_bev=ref_frame["prev_bev_in"],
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
        if key in rl_out and key in ref_out:
            diffs[key] = tensor_diff(rl_out[key], ref_out[key])
    return diffs


def make_env(host: str = "localhost", port: int = 30000, traffic_manager_port: int = 50000, launch_server: bool = False):
    simulation = SimulationConfig(
        host=host,
        port=port,
        traffic_manager_port=traffic_manager_port,
        timeout=600.0,
        launch_server=launch_server,
        carla_root=os.environ.get("CARLA_ROOT", ""),
    )
    observation = ObservationConfig(image_width=1600, image_height=900)
    reward = RewardConfig()
    step_manager = StepManagerConfig(timeout=600.0, max_tick_count=4000)
    return Bench2DriveSACEnv(
        RLEnvConfig(
            routes=os.path.join(PROJECT_ROOT, "leaderboard", "data", "bench2drive220.xml"),
            simulation=simulation,
            observation=observation,
            reward=reward,
            step_manager=step_manager,
            max_episode_steps=4000,
            random_routes=True,
            sensor_packet_grace_seconds=0.0,
            sensor_packet_max_lag_frames=0,
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Live same-frame RL vs VAD consistency verification")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", default=30000, type=int)
    parser.add_argument("--traffic-manager-port", default=50000, type=int)
    parser.add_argument("--launch-server", action="store_true")
    args = parser.parse_args()

    env = make_env(
        host=args.host,
        port=args.port,
        traffic_manager_port=args.traffic_manager_port,
        launch_server=bool(args.launch_server),
    )
    cfg = VADSACConfig()
    agent = VADSACAgentV2(cfg, device=torch.device("cuda"))

    observations = []
    observation, info = env.reset()
    observations.append(copy.deepcopy(observation))
    action = np.array([0.0, 0.25], dtype=np.float32)
    for _ in range(4):
        observation, _, terminated, truncated, info = env.step(action)
        observations.append(copy.deepcopy(observation))
        if terminated or truncated:
            break

    rl0 = agent.preprocess_observation(observations[0])
    rl0_meta = unwrap_meta(rl0["img_metas"])
    ref0 = build_reference_processed(agent, observations[0])
    ref0_meta = ref0["img_metas"]

    common_keys = sorted(set(rl0_meta.keys()) & set(ref0_meta.keys()))
    report = {
        "num_frames": len(observations),
        "frame0_preprocess": {
            "common_meta_keys": common_keys,
            "missing_in_rl": sorted(set(ref0_meta.keys()) - set(rl0_meta.keys())),
            "missing_in_ref": sorted(set(rl0_meta.keys()) - set(ref0_meta.keys())),
            "can_bus_max_abs_diff": array_diff(rl0_meta.get("can_bus", []), ref0_meta.get("can_bus", [])),
            "lidar2img_max_abs_diff": array_diff(rl0_meta.get("lidar2img", []), ref0_meta.get("lidar2img", [])),
            "l2g_r_mat_max_abs_diff": array_diff(rl0_meta.get("l2g_r_mat", []), ref0_meta.get("l2g_r_mat", [])),
            "l2g_t_max_abs_diff": array_diff(rl0_meta.get("l2g_t", []), ref0_meta.get("l2g_t", [])),
            "ego_fut_cmd_max_abs_diff": array_diff(
                rl0_meta.get("ego_fut_cmd", []), ref0_meta.get("ego_fut_cmd", [])
            ),
        },
    }

    agent.reset_temporal_state()
    rl_temporal = [agent._extract_temporal_features(obs) for obs in observations]
    agent.reset_temporal_state()
    ref_temporal = run_reference_temporal(agent, observations)

    temporal_frames = []
    for i, (rl_frame, ref_frame) in enumerate(zip(rl_temporal, ref_temporal)):
        frozen_output_diffs = compare_frozen_outputs(agent, rl_frame, ref_frame)
        temporal_frames.append(
            {
                "frame": i,
                "delta_can_bus_max_abs_diff": array_diff(
                    rl_frame[1][0]["can_bus"], ref_frame["img_metas"][0]["can_bus"]
                ),
                "prev_bev_input_diff": tensor_diff(rl_frame[2], ref_frame["prev_bev_in"]),
                "bev_embed_max_abs_diff": tensor_diff(rl_frame[4], ref_frame["new_prev_bev"]),
                "frozen_output_diffs": frozen_output_diffs,
            }
        )
    report["temporal_frames"] = temporal_frames
    report["temporal_summary"] = {
        "max_delta_can_bus_diff": max(item["delta_can_bus_max_abs_diff"] for item in temporal_frames),
        "max_prev_bev_input_diff": max(item["prev_bev_input_diff"] for item in temporal_frames),
        "max_bev_embed_diff": max(item["bev_embed_max_abs_diff"] for item in temporal_frames),
        "max_frozen_output_diff": max(
            max(item["frozen_output_diffs"].values()) if item["frozen_output_diffs"] else 0.0
            for item in temporal_frames
        ),
    }

    print(json.dumps(report, indent=2))
    env.close()


if __name__ == "__main__":
    main()
