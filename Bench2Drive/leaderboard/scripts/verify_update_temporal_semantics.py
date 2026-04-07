#!/usr/bin/env python3
"""
Verify SAC update-time frozen-network input semantics against rollout semantics.

This is an offline check that does not touch CARLA. It builds a synthetic
sequence with a scene boundary, constructs replay-like transitions, and checks
that the update-time preprocessing/backbone path matches the rollout-time path
for the frozen VAD stack.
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

from rl.vad_sac_agent_v2 import VADSACAgentV2  # noqa: E402
from rl.vad_sac_config import VADSACConfig  # noqa: E402

LAT_REF = 42.0
LON_REF = 2.0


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


def tensor_diff(a, b):
    return float((a.float() - b.float()).abs().max().item())


def array_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")


def batchify(observations, device):
    batch = {"rgb": [], "state": [], "can_bus": [], "target_point": [], "command": [], "scene_token": [], "timestamp": []}
    for obs in observations:
        batch["rgb"].append(obs["rgb"])
        batch["state"].append(obs["state"])
        batch["can_bus"].append(obs["can_bus"])
        batch["target_point"].append(obs["target_point"])
        batch["command"].append(obs["command"])
        batch["scene_token"].append(obs["scene_token"])
        batch["timestamp"].append(obs["timestamp"])
    batch["rgb"] = torch.from_numpy(np.stack(batch["rgb"], axis=0)).float().to(device)
    batch["state"] = torch.from_numpy(np.stack(batch["state"], axis=0)).float().to(device)
    batch["can_bus"] = torch.from_numpy(np.stack(batch["can_bus"], axis=0)).float().to(device)
    batch["target_point"] = torch.from_numpy(np.stack(batch["target_point"], axis=0)).float().to(device)
    batch["command"] = torch.tensor(batch["command"], dtype=torch.long, device=device)
    batch["timestamp"] = torch.tensor(batch["timestamp"], dtype=torch.float32, device=device)
    return batch


def main():
    cfg = VADSACConfig()
    agent = VADSACAgentV2(cfg, device=torch.device("cuda"))

    observations = [
        make_observation(0, np.array([100.0, 200.0], dtype=np.float32), 0.30, 5.0, np.array([0.2, -0.1], dtype=np.float32), 0.03, "scene_A", 0.00),
        make_observation(1, np.array([100.4, 199.7], dtype=np.float32), 0.32, 5.2, np.array([0.1, -0.05], dtype=np.float32), 0.02, "scene_A", 0.05),
        make_observation(2, np.array([100.8, 199.4], dtype=np.float32), 0.34, 5.3, np.array([0.05, -0.02], dtype=np.float32), 0.02, "scene_A", 0.10),
        make_observation(3, np.array([200.0, 300.0], dtype=np.float32), 0.10, 3.0, np.array([0.0, 0.0], dtype=np.float32), 0.00, "scene_B", 0.00),
        make_observation(4, np.array([200.2, 300.1], dtype=np.float32), 0.11, 3.2, np.array([0.01, 0.0], dtype=np.float32), 0.01, "scene_B", 0.05),
    ]

    # Rollout reference on the exact same sequence.
    # Clone temporal tensors immediately because the frozen VAD temporal path
    # mutates prev_bev in-place on later frames.
    agent.reset_temporal_state()
    rollout = []
    for obs in observations:
        scene_token = obs.get("scene_token", "scene_0")
        if scene_token != agent.prev_frame_info["scene_token"]:
            prev_bev_before = None
        else:
            prev_bev_before = agent.prev_frame_info["prev_bev"]
            prev_bev_before = None if prev_bev_before is None else prev_bev_before.detach().clone()
        _, img_metas, _, _, new_prev_bev = agent._extract_temporal_features(obs)
        rollout.append(
            {
                "delta_can_bus": copy.deepcopy(img_metas[0]["can_bus"]),
                "prev_bev": prev_bev_before,
                "new_prev_bev": new_prev_bev.detach().clone(),
            }
        )

    transitions = [
        (0, 1, False),
        (1, 2, False),
        (2, 3, True),   # episode boundary
        (3, 4, False),
    ]

    obs_batch = batchify([observations[i] for i, _, _ in transitions], agent.device)
    next_obs_batch = batchify([observations[j] for _, j, _ in transitions], agent.device)
    prev_bevs = []
    prev_bev_masks = []
    prev_can_buses = []
    prev_can_bus_masks = []
    for i, _, _ in transitions:
        prev_bev = rollout[i]["prev_bev"]
        prev_bevs.append(
            prev_bev.squeeze(0).cpu().numpy() if prev_bev is not None else np.zeros((40000, 256), dtype=np.float32)
        )
        prev_bev_masks.append(0.0 if prev_bev is None else 1.0)

        scene_token = observations[i]["scene_token"]
        prev_idx = i - 1
        if prev_idx >= 0 and observations[prev_idx]["scene_token"] == scene_token:
            prev_can_buses.append(observations[prev_idx]["can_bus"])
            prev_can_bus_masks.append(1.0)
        else:
            prev_can_buses.append(np.zeros(18, dtype=np.float32))
            prev_can_bus_masks.append(0.0)

    prev_bevs = torch.from_numpy(np.stack(prev_bevs, axis=0)).float().to(agent.device)
    prev_bev_masks = torch.tensor(prev_bev_masks, dtype=torch.float32, device=agent.device)
    prev_can_buses = torch.from_numpy(np.stack(prev_can_buses, axis=0)).float().to(agent.device)
    prev_can_bus_masks = torch.tensor(prev_can_bus_masks, dtype=torch.float32, device=agent.device)
    dones = torch.tensor([done for _, _, done in transitions], dtype=torch.float32, device=agent.device).unsqueeze(1)

    obs = agent._preprocess_batch(obs_batch)
    next_obs = agent._preprocess_batch(next_obs_batch)
    agent._apply_temporal_can_bus_delta(obs["img_metas"], obs_batch["can_bus"], prev_can_buses, prev_can_bus_masks > 0.5)
    agent._apply_temporal_can_bus_delta(next_obs["img_metas"], next_obs_batch["can_bus"], obs_batch["can_bus"], ~dones.squeeze(1).bool())

    with torch.no_grad():
        mlvl_feats, new_prev_bev = agent._backbone_with_prev_bev_mask(
            obs["rgb"], obs["img_metas"], prev_bevs, prev_bev_masks
        )
        current_new_prev_bev = new_prev_bev.clone()
        nonterminal_mask = ~dones.squeeze(1).bool()
        next_mlvl_feats, next_new_prev_bev = agent._backbone_with_prev_bev_mask(
            next_obs["rgb"], next_obs["img_metas"], current_new_prev_bev.clone(), nonterminal_mask.float()
        )

    report = {"samples": []}
    for batch_idx, (cur_idx, next_idx, done) in enumerate(transitions):
        sample_report = {
            "transition": [cur_idx, next_idx],
            "done": done,
            "current_delta_can_bus_diff": array_diff(
                obs["img_metas"][batch_idx]["can_bus"],
                rollout[cur_idx]["delta_can_bus"],
            ),
            "current_new_prev_bev_diff": tensor_diff(
                current_new_prev_bev[batch_idx:batch_idx + 1],
                rollout[cur_idx]["new_prev_bev"],
            ),
        }

        if not done:
            sample_report["next_prev_bev_input_diff"] = tensor_diff(
                current_new_prev_bev[batch_idx:batch_idx + 1],
                rollout[next_idx]["prev_bev"],
            )
            sample_report["next_delta_can_bus_diff"] = array_diff(
                next_obs["img_metas"][batch_idx]["can_bus"],
                rollout[next_idx]["delta_can_bus"],
            )
            sample_report["next_new_prev_bev_diff"] = tensor_diff(
                next_new_prev_bev[batch_idx:batch_idx + 1],
                rollout[next_idx]["new_prev_bev"],
            )
        report["samples"].append(sample_report)

    report["summary"] = {
        "max_current_delta_can_bus_diff": max(s["current_delta_can_bus_diff"] for s in report["samples"]),
        "max_current_new_prev_bev_diff": max(s["current_new_prev_bev_diff"] for s in report["samples"]),
        "max_next_delta_can_bus_diff_nonterminal": max(
            s.get("next_delta_can_bus_diff", 0.0) for s in report["samples"]
        ),
        "max_next_prev_bev_input_diff_nonterminal": max(
            s.get("next_prev_bev_input_diff", 0.0) for s in report["samples"]
        ),
        "max_next_new_prev_bev_diff_nonterminal": max(
            s.get("next_new_prev_bev_diff", 0.0) for s in report["samples"]
        ),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
