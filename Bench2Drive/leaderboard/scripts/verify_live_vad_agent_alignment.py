#!/usr/bin/env python3
"""
Live same-route original VAD-agent vs RL frozen-stack alignment verification.

Checks, on real CARLA observations from the same route:
- original vad_b2d_agent preprocessing inputs vs RL frozen-VAD preprocessing
- frozen temporal BEV / head outputs driven by the original VAD-agent inputs
  vs RL rollout-time frozen stack outputs

This intentionally compares the overlap between:
- original VAD agent's actual runtime input path
- RL policy/Q's shared frozen VAD stack input/output path
"""

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from mmcv.core.bbox import get_box_type


PROJECT_ROOT = Path("/home/tmp2/Bench2Drive")
BENCH2DRIVE_ZOO_ROOT = Path("/home/tmp2/Bench2DriveZoo")
CARLA_ROOT = Path("/home/tmp2/carla")

for path in [
    str(PROJECT_ROOT),
    str(PROJECT_ROOT / "leaderboard"),
    str(PROJECT_ROOT / "scenario_runner"),
    str(BENCH2DRIVE_ZOO_ROOT),
]:
    if path not in sys.path:
        sys.path.insert(0, path)

from rl.env import Bench2DriveSACEnv, RLEnvConfig  # noqa: E402
from rl.obs_builder import ObservationConfig  # noqa: E402
from rl.reward import RewardConfig  # noqa: E402
from rl.sim_backend import SimulationConfig  # noqa: E402
from rl.step_manager import StepManagerConfig  # noqa: E402
from rl.vad_sac_agent_v2 import VADSACAgentV2  # noqa: E402
from rl.vad_sac_config import VADSACConfig  # noqa: E402


VAD_CONFIG_PATH = "/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py"
VAD_CHECKPOINT_PATH = "/home/tmp2/vad_b2d_base.pth"
OBS_CAMERA_NAMES = [
    "front",
    "front_left",
    "front_right",
    "rear",
    "rear_left",
    "rear_right",
]
VAD_CAMERA_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def _import_vad_agent():
    module_path = PROJECT_ROOT / "leaderboard" / "team_code" / "vad_b2d_agent.py"
    spec = importlib.util.spec_from_file_location("vad_b2d_agent_live_compare", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load VAD agent module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VadAgent


def _resolve_route(route_configs, selector: str):
    if not route_configs:
        raise ValueError("No route configs available")
    if not selector:
        return route_configs[0]
    selector = str(selector).strip()
    if selector.isdigit():
        route_index = int(selector)
        if 0 <= route_index < len(route_configs):
            return route_configs[route_index]
    for route_config in route_configs:
        if selector in {str(route_config.get("id", "")), str(route_config.get("name", ""))}:
            return route_config
    raise ValueError(f"Unknown route selector: {selector}")


def make_env(route_selector: str, port: int, tm_port: int):
    simulation = SimulationConfig(
        host="localhost",
        port=port,
        traffic_manager_port=tm_port,
        timeout=600.0,
        launch_server=True,
        carla_root=str(CARLA_ROOT),
    )
    observation = ObservationConfig(image_width=1600, image_height=900)
    reward = RewardConfig()
    step_manager = StepManagerConfig(timeout=600.0, max_tick_count=4000)
    config = RLEnvConfig(
        routes=str(PROJECT_ROOT / "leaderboard" / "data" / "bench2drive220.xml"),
        simulation=simulation,
        observation=observation,
        reward=reward,
        step_manager=step_manager,
        max_episode_steps=4000,
        random_routes=True,
        sensor_packet_grace_seconds=0.0,
        sensor_packet_max_lag_frames=0,
    )
    env = Bench2DriveSACEnv(config)
    route_config = _resolve_route(env.route_configs, route_selector)
    env.route_configs = [route_config]
    env.set_route_switch_interval(1)
    env.current_route_idx = 0
    env._current_route_config = None
    env.episodes_on_current_route = 0
    return env, route_config


def build_input_data_from_packet(packet: Dict, observation: Dict) -> Dict:
    frame = int(observation.get("sensor_frame", 0))
    state = np.asarray(observation["state"], dtype=np.float32)
    imu = np.array(
        [
            float(state[10]) if state.size > 10 else 0.0,
            float(state[11]) if state.size > 11 else 0.0,
            float(state[12]) if state.size > 12 else 0.0,
            float(state[7]) if state.size > 7 else 0.0,
            float(state[8]) if state.size > 8 else 0.0,
            float(state[9]) if state.size > 9 else 0.0,
            float(observation.get("compass", 0.0)),
        ],
        dtype=np.float32,
    )
    input_data = {}
    for obs_cam, vad_cam in zip(OBS_CAMERA_NAMES, VAD_CAMERA_NAMES):
        input_data[vad_cam] = (frame, np.asarray(packet[f"raw_{obs_cam}"], dtype=np.uint8))
    input_data["bev"] = (frame, np.asarray(packet["raw_bev"], dtype=np.uint8))
    input_data["GPS"] = (frame, np.asarray(packet["gps"], dtype=np.float32))
    input_data["IMU"] = (frame, imu)
    input_data["SPEED"] = (frame, {"speed": float(state[0]) if state.size > 0 else 0.0})
    return input_data


def _extract_data(value):
    return value.data if hasattr(value, "data") else value


def _unwrap_img_meta(prepared: Dict) -> Dict:
    img_metas = prepared.get("img_metas")
    if isinstance(img_metas, list) and img_metas:
        first = img_metas[0]
        if hasattr(first, "data"):
            data = first.data
            if isinstance(data, list) and data:
                return data[0]
            return data
        if isinstance(first, list) and first:
            return first[0]
        if isinstance(first, dict):
            return first
    if hasattr(img_metas, "data"):
        data = img_metas.data
        if isinstance(data, list) and data:
            return data[0]
        return data
    return img_metas if isinstance(img_metas, dict) else {}


def _prepared_tensor(value):
    if isinstance(value, list) and value:
        value = value[0]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _rgb_tensor(value):
    arr = _prepared_tensor(value)
    if arr.ndim == 4:
        arr = arr[None]
    return arr


def _normalize_bev(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[0] != 1:
        arr = np.transpose(arr, (1, 0, 2))
    return arr


def compare_array(name: str, ref, cur) -> Dict:
    if ref is None and cur is None:
        return {"name": name, "max_abs_diff": 0.0, "mean_abs_diff": 0.0}
    if ref is None or cur is None:
        return {"name": name, "one_side_missing": True}
    ref_arr = np.asarray(ref)
    cur_arr = np.asarray(cur)
    result = {"name": name, "ref_shape": list(ref_arr.shape), "cur_shape": list(cur_arr.shape)}
    if ref_arr.shape != cur_arr.shape:
        result["shape_mismatch"] = True
        return result
    diff = ref_arr.astype(np.float64) - cur_arr.astype(np.float64)
    result["max_abs_diff"] = float(np.max(np.abs(diff))) if diff.size else 0.0
    result["mean_abs_diff"] = float(np.mean(np.abs(diff))) if diff.size else 0.0
    if diff.size:
        flat_idx = int(np.argmax(np.abs(diff)))
        multi_idx = np.unravel_index(flat_idx, diff.shape)
        result["argmax_index"] = [int(x) for x in multi_idx] if isinstance(multi_idx, tuple) else [int(multi_idx)]
        result["ref_at_argmax"] = float(ref_arr[multi_idx])
        result["cur_at_argmax"] = float(cur_arr[multi_idx])
    return result


def compare_scalar(name: str, ref, cur) -> Dict:
    return {"name": name, "ref": ref, "cur": cur, "match": bool(ref == cur)}


def max_dict_value(values: Dict[str, float]) -> float:
    return max(values.values()) if values else 0.0


def run_original_vad_prepare(agent, input_data: Dict):
    if not agent.initialized:
        agent._init()
    tick_data = agent.tick(input_data)
    results = {}
    results["lidar2img"] = []
    results["lidar2cam"] = []
    results["img"] = []
    results["folder"] = " "
    results["scene_token"] = " "
    results["frame_idx"] = 0
    results["timestamp"] = agent.step / 20.0
    results["box_type_3d"], _ = get_box_type("LiDAR")

    for cam in VAD_CAMERA_NAMES:
        results["lidar2img"].append(agent.lidar2img[cam])
        results["lidar2cam"].append(agent.lidar2cam[cam])
        results["img"].append(tick_data["imgs"][cam])
    results["lidar2img"] = np.stack(results["lidar2img"], axis=0)
    results["lidar2cam"] = np.stack(results["lidar2cam"], axis=0)

    raw_theta = tick_data["compass"] if not math.isnan(tick_data["compass"]) else 0.0
    ego_theta = -raw_theta + np.pi / 2
    from pyquaternion import Quaternion

    rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
    can_bus = np.zeros(18, dtype=np.float32)
    can_bus[0] = tick_data["pos"][0]
    can_bus[1] = -tick_data["pos"][1]
    can_bus[3:7] = rotation
    can_bus[7] = tick_data["speed"]
    can_bus[10:13] = tick_data["acceleration"]
    can_bus[11] *= -1
    can_bus[13:16] = -tick_data["angular_velocity"]
    can_bus[16] = ego_theta
    can_bus[17] = ego_theta / np.pi * 180.0
    results["can_bus"] = can_bus

    command = tick_data["command_near"]
    if command < 0:
        command = 4
    command -= 1
    command_onehot = np.zeros(6, dtype=np.float32)
    command_onehot[command] = 1.0
    results["ego_fut_cmd"] = command_onehot

    ego2world = np.eye(4, dtype=np.float32)
    ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
    ego2world[0:2, 3] = can_bus[0:2]
    lidar2global = ego2world @ agent.lidar2ego
    results["l2g_r_mat"] = lidar2global[0:3, 0:3]
    results["l2g_t"] = lidar2global[0:3, 3]

    stacked_imgs = np.stack(results["img"], axis=-1)
    results["img_shape"] = stacked_imgs.shape
    results["ori_shape"] = stacked_imgs.shape
    results["pad_shape"] = stacked_imgs.shape

    raw_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            raw_results[key] = value.copy()
        elif isinstance(value, list):
            raw_results[key] = [item.copy() if isinstance(item, np.ndarray) else item for item in value]
        else:
            raw_results[key] = value

    processed = agent.inference_only_pipeline(results)
    from mmcv.parallel.collate import collate as mm_collate_to_batch_form

    prepared = mm_collate_to_batch_form([processed], samples_per_gpu=1)
    for key, data in prepared.items():
        if key != "img_metas" and torch.is_tensor(data[0]):
            data[0] = data[0].to("cuda")

    return {
        "tick_data": tick_data,
        "raw_inputs": raw_results,
        "prepared": prepared,
    }


def run_rl_forward(agent: VADSACAgentV2, observation: Dict):
    obs, img_metas, prev_bev, mlvl_feats, new_prev_bev = agent._extract_temporal_features(observation)
    zeros = torch.zeros(1, 10, 2, device=agent.device)
    outs = agent.actor.vad_head(
        mlvl_feats,
        img_metas,
        prev_bev=prev_bev,
        ego_his_trajs=zeros,
        ego_lcf_feat=None,
    )
    return {
        "obs": obs,
        "img_metas": img_metas,
        "prev_bev": prev_bev,
        "mlvl_feats": mlvl_feats,
        "new_prev_bev": new_prev_bev,
        "outs": outs,
    }


def build_original_vad_frozen_forward(original_agent, original_prepared: Dict, prev_state: Dict, scene_token: str):
    img_tensor = _prepared_tensor(original_prepared["img"])
    img_tensor = torch.from_numpy(np.asarray(img_tensor)).to("cuda")
    if img_tensor.dim() == 4:
        img_tensor = img_tensor.unsqueeze(0)

    img_meta = copy.deepcopy(_unwrap_img_meta(original_prepared))
    if "can_bus" in img_meta:
        img_meta["can_bus"] = np.asarray(img_meta["can_bus"], dtype=np.float32)
    img_metas = [img_meta]

    if scene_token != prev_state["scene_token"]:
        prev_state["prev_bev"] = None
    prev_state["scene_token"] = scene_token

    prev_bev = prev_state["prev_bev"]
    prev_bev_ref = None if prev_bev is None else prev_bev.detach().clone()
    tmp_pos = copy.deepcopy(img_metas[0]["can_bus"][:3])
    tmp_angle = copy.deepcopy(img_metas[0]["can_bus"][-1])

    if prev_bev is not None:
        img_metas[0]["can_bus"][:3] -= prev_state["prev_pos"]
        img_metas[0]["can_bus"][-1] -= prev_state["prev_angle"]
    else:
        img_metas[0]["can_bus"][:3] = 0
        img_metas[0]["can_bus"][-1] = 0
    img_metas[0]["can_bus"] = [float(x) for x in img_metas[0]["can_bus"]]

    with torch.no_grad():
        mlvl_feats = original_agent.model.extract_feat(img=img_tensor, img_metas=img_metas)
        zeros = torch.zeros(1, 10, 2, device=img_tensor.device)
        outs = original_agent.model.pts_bbox_head(
            mlvl_feats,
            img_metas,
            prev_bev=prev_bev_ref,
            ego_his_trajs=zeros,
            ego_lcf_feat=None,
        )
        new_prev_bev = outs["bev_embed"]

    prev_state["prev_pos"] = tmp_pos
    prev_state["prev_angle"] = tmp_angle
    prev_state["prev_bev"] = new_prev_bev

    return {
        "img_metas": img_metas,
        "prev_bev": prev_bev_ref,
        "mlvl_feats": mlvl_feats,
        "new_prev_bev": new_prev_bev,
        "outs": outs,
    }


def compare_head_outputs(rl_outs: Dict, ref_outs: Dict) -> Dict[str, float]:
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
        if key in rl_outs and key in ref_outs:
            diffs[key] = float((rl_outs[key].float() - ref_outs[key].float()).abs().max().item())
    return diffs


def main():
    parser = argparse.ArgumentParser(description="Live same-route original VAD-agent vs RL frozen alignment")
    parser.add_argument("--route", default="0")
    parser.add_argument("--steps", default=2, type=int)
    parser.add_argument("--skip-initial-steps", default=1, type=int)
    parser.add_argument("--port", default=30310, type=int)
    parser.add_argument("--traffic-manager-port", default=52110, type=int)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "agent_comparison" / "vad_agent_live"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.pop("SAVE_PATH", None)
    os.environ.setdefault("IS_BENCH2DRIVE", "1")

    env, route_config = make_env(args.route, args.port, args.traffic_manager_port)
    route_name = route_config["name"]
    results = []
    try:
        observation, _ = env.reset(force_new_route=True)
        VadAgent = _import_vad_agent()
        original_agent = VadAgent(env.config.simulation.host, env.config.simulation.port, debug=False)
        original_agent.setup(f"{VAD_CONFIG_PATH}+{VAD_CHECKPOINT_PATH}+live_compare")
        original_agent.set_global_plan(env.route_scenario.gps_route, env.route_scenario.route)

        rl_agent = VADSACAgentV2(VADSACConfig(), device=torch.device("cuda"))

        prev_ref_state = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}

        for step_idx in range(args.steps):
            packet = env.obs_builder.get_sensor_packet(int(observation["sensor_frame"]))
            input_data = build_input_data_from_packet(packet, observation)
            original_prepared = run_original_vad_prepare(original_agent, input_data)
            rl_result = run_rl_forward(rl_agent, observation)
            ref_result = build_original_vad_frozen_forward(
                original_agent,
                original_prepared["prepared"],
                prev_ref_state,
                observation.get("scene_token", "scene_0"),
            )

            rl_pre_meta = rl_result["obs"]["img_metas"]
            if isinstance(rl_pre_meta, list):
                rl_pre_meta = rl_pre_meta[0]
            rl_temporal_meta = rl_result["img_metas"][0]
            ref_meta = ref_result["img_metas"][0]

            comparison = {
                "step": step_idx,
                "route_name": route_name,
                "scene_token": observation.get("scene_token"),
                "input_diffs": {
                    "raw_can_bus": compare_array("raw_can_bus", original_prepared["raw_inputs"]["can_bus"], observation.get("can_bus")),
                    "ego_fut_cmd": compare_array("ego_fut_cmd", original_prepared["raw_inputs"]["ego_fut_cmd"], rl_pre_meta.get("ego_fut_cmd")),
                    "l2g_r_mat": compare_array("l2g_r_mat", original_prepared["raw_inputs"]["l2g_r_mat"], rl_pre_meta.get("l2g_r_mat")),
                    "l2g_t": compare_array("l2g_t", original_prepared["raw_inputs"]["l2g_t"], rl_pre_meta.get("l2g_t")),
                    "cam_front": compare_array("cam_front", original_prepared["raw_inputs"]["img"][0], observation["rgb"][0]),
                    "command_match": compare_scalar("command_match", int(original_prepared["tick_data"]["command_near"]), int(observation.get("command", -1))),
                },
                "prepared_diffs": {
                    "img": compare_array("img", _prepared_tensor(original_prepared["prepared"]["img"]), _rgb_tensor(rl_result["obs"]["rgb"])),
                    "projection_mat": compare_array("projection_mat", ref_meta.get("lidar2img"), rl_pre_meta.get("lidar2img")),
                    "img_meta_can_bus": compare_array("img_meta_can_bus", _unwrap_img_meta(original_prepared["prepared"]).get("can_bus"), rl_pre_meta.get("can_bus")),
                },
                "temporal_diffs": {
                    "can_bus_delta": compare_array("can_bus_delta", ref_meta.get("can_bus"), rl_temporal_meta.get("can_bus")),
                    "prev_bev": compare_array(
                        "prev_bev",
                        _normalize_bev(ref_result["prev_bev"]),
                        _normalize_bev(rl_result["prev_bev"]),
                    ),
                    "new_prev_bev": compare_array(
                        "new_prev_bev",
                        _normalize_bev(ref_result["new_prev_bev"]),
                        _normalize_bev(rl_result["new_prev_bev"]),
                    ),
                },
                "frozen_diffs": {
                    "head_outputs": compare_head_outputs(rl_result["outs"], ref_result["outs"]),
                },
            }
            results.append(comparison)

            action = np.array([0.0, 0.25], dtype=np.float32)
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        summary = {
            "route_name": route_name,
            "num_steps": len(results),
            "skip_initial_steps": int(args.skip_initial_steps),
            "steady_state_frozen_head_max": 0.0,
        }
        steady_results = results[int(args.skip_initial_steps):]
        summary["steady_state_frozen_head_max"] = max(
            max_dict_value(step["frozen_diffs"]["head_outputs"]) for step in steady_results
        ) if steady_results else None

        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        for idx, comparison in enumerate(results):
            with open(output_dir / f"step_{idx:04d}.json", "w") as f:
                json.dump(comparison, f, indent=2)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
