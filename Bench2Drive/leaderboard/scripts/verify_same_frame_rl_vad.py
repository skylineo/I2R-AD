#!/usr/bin/env python3
"""
Offline same-frame RL vs VAD consistency verification.

Compares the current RL preprocessing/temporal path against a reference path
that mirrors vad_b2d_agent.py field assembly on the same synthetic frames.
"""

import copy
import json
import math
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

from rl.vad_sac_agent_v2 import (  # noqa: E402
    LIDAR2EGO,
    VADSACAgentV2,
    get_box_type,
    get_lidar2cam_matrix,
    get_lidar2img_matrix,
)
from rl.vad_sac_config import VADSACConfig  # noqa: E402

LAT_REF = 42.0
LON_REF = 2.0


def unwrap_meta(meta):
    return meta[0] if isinstance(meta, list) else meta


def location_to_gps(x, y, z=0.0, lat_ref=LAT_REF, lon_ref=LON_REF):
    earth_radius = 6378137.0
    scale = math.cos(lat_ref * math.pi / 180.0)
    mx = scale * lon_ref * math.pi * earth_radius / 180.0
    my = scale * earth_radius * math.log(math.tan((90.0 + lat_ref) * math.pi / 360.0))
    mx += x
    my -= y
    lon = mx * 180.0 / (math.pi * earth_radius * scale)
    lat = 360.0 * math.atan(math.exp(my / (earth_radius * scale))) / math.pi - 90.0
    return np.array([lat, lon, z], dtype=np.float32)


def make_observation(seed, pos_xy, compass, speed, accel_xy, yaw_rate, scene_token, timestamp, command=3):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, size=(6, 900, 1600, 3), dtype=np.uint8)
    gps = location_to_gps(pos_xy[0], pos_xy[1], 0.5)
    ego_theta = -compass + np.pi / 2

    can_bus = np.zeros(18, dtype=np.float32)
    can_bus[0] = pos_xy[0]
    can_bus[1] = -pos_xy[1]
    can_bus[2] = 0.5
    can_bus[3] = np.cos(ego_theta / 2)
    can_bus[6] = np.sin(ego_theta / 2)
    can_bus[7] = speed
    can_bus[10] = accel_xy[0]
    can_bus[11] = -accel_xy[1]
    can_bus[15] = -yaw_rate
    can_bus[16] = ego_theta
    can_bus[17] = ego_theta / np.pi * 180.0

    state = np.zeros(21, dtype=np.float32)
    state[0] = speed
    state[9] = yaw_rate
    state[10] = accel_xy[0]
    state[11] = accel_xy[1]
    state[13] = pos_xy[0]
    state[14] = pos_xy[1]
    state[15] = 0.5
    state[18] = np.degrees(ego_theta)

    return {
        "rgb": rgb,
        "state": state,
        "gps": gps,
        "compass": np.float32(compass),
        "can_bus": can_bus,
        "command": command,
        "target_point": np.array([5.0, 20.0], dtype=np.float32),
        "scene_token": scene_token,
        "timestamp": timestamp,
    }


def extract_data(value):
    return value.data if hasattr(value, "data") else value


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
            _, new_prev_bev = agent.backbone(processed["rgb"], img_metas, prev_bev_in)

        prev["prev_pos"] = tmp_pos
        prev["prev_angle"] = tmp_angle
        prev["prev_bev"] = new_prev_bev
        outputs.append(
            {
                "img_metas": img_metas,
                "prev_bev_in": prev_bev_in,
                "new_prev_bev": new_prev_bev,
            }
        )
    return outputs


def tensor_diff(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float((a.float() - b.float()).abs().max().item())


def array_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")


def main():
    cfg = VADSACConfig()
    agent = VADSACAgentV2(cfg, device=torch.device("cuda"))

    observations = []
    base_pos = np.array([100.0, 200.0], dtype=np.float32)
    base_compass = 0.30
    base_speed = 5.0
    base_accel = np.array([0.2, -0.1], dtype=np.float32)
    base_yaw_rate = 0.03
    scene_token = "RouteScenario_test__ep000001"
    num_frames = 5

    for i in range(num_frames):
        pos = base_pos + np.array([0.4 * i, -0.3 * i], dtype=np.float32)
        compass = base_compass + 0.02 * i
        speed = base_speed + 0.2 * i
        accel = base_accel + np.array([-0.02 * i, 0.01 * i], dtype=np.float32)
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

    rl0 = agent.preprocess_observation(observations[0])
    rl0_meta = unwrap_meta(rl0["img_metas"])
    ref0 = build_reference_processed(agent, observations[0])
    ref0_meta = ref0["img_metas"]

    common_keys = sorted(set(rl0_meta.keys()) & set(ref0_meta.keys()))
    report = {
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
        }
    }

    agent.reset_temporal_state()
    rl_temporal = [agent._extract_temporal_features(obs) for obs in observations]
    agent.reset_temporal_state()
    ref_temporal = run_reference_temporal(agent, observations)

    temporal_report = []
    for i, (rl_frame, ref_frame) in enumerate(zip(rl_temporal, ref_temporal)):
        temporal_report.append(
            {
                "frame": i,
                "delta_can_bus_max_abs_diff": array_diff(
                    rl_frame[1][0]["can_bus"], ref_frame["img_metas"][0]["can_bus"]
                ),
                "prev_bev_input_diff": tensor_diff(rl_frame[2], ref_frame["prev_bev_in"]),
                "bev_embed_max_abs_diff": tensor_diff(rl_frame[4], ref_frame["new_prev_bev"]),
            }
        )
    report["temporal_frames"] = temporal_report
    report["temporal_summary"] = {
        "num_frames": num_frames,
        "max_delta_can_bus_diff": max(item["delta_can_bus_max_abs_diff"] for item in temporal_report),
        "max_prev_bev_input_diff": max(item["prev_bev_input_diff"] for item in temporal_report),
        "max_bev_embed_diff": max(item["bev_embed_max_abs_diff"] for item in temporal_report),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
