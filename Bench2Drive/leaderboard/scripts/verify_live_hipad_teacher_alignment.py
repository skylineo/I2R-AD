#!/usr/bin/env python3
"""
Live same-route HiPAD-agent vs RL-teacher-wrapper alignment verification.

This script:
- runs a real CARLA route in the current Bench2Drive teacher environment
- feeds the exact same live observation into:
  1. the original HiPAD agent input/output path
  2. the current RL teacher wrapper input/output path
- compares input fields and model outputs step by step
- saves front-camera / BEV visualizations plus JSON summaries
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import carla
import cv2
import numpy as np
import torch


PROJECT_ROOT = Path("/home/tmp2/Bench2Drive")
BENCH2DRIVE_ZOO_ROOT = Path("/home/tmp2/Bench2DriveZoo")
HIPAD_ROOT = Path("/home/tmp2/HiP-AD")
CARLA_ROOT = Path("/home/tmp2/carla")

for path in [
    str(PROJECT_ROOT),
    str(PROJECT_ROOT / "leaderboard"),
    str(PROJECT_ROOT / "scenario_runner"),
    str(BENCH2DRIVE_ZOO_ROOT),
]:
    if path not in sys.path:
        sys.path.insert(0, path)

import rl.env as env_module  # noqa: E402
from rl.env import RLEnvConfig  # noqa: E402
from rl.env_teacher_experiment import TeacherExperimentBench2DriveSACEnv  # noqa: E402
from rl.hipad_teacher_wrapper_experiment import CAMERA_NAMES, HiPADTeacherWrapper, LIDAR2EGO  # noqa: E402
from rl.obs_builder import ObservationConfig  # noqa: E402
from rl.reward import RewardConfig  # noqa: E402
from rl.route_scenario_teacher_experiment import TeacherExperimentRouteScenario  # noqa: E402
from rl.sim_backend import SimulationConfig  # noqa: E402
from rl.step_manager import StepManagerConfig  # noqa: E402

env_module.RouteScenario = TeacherExperimentRouteScenario

OBS_CAMERA_NAMES = [
    "front",
    "front_left",
    "front_right",
    "rear",
    "rear_left",
    "rear_right",
]


def _import_sparse_agent():
    for path in [str(HIPAD_ROOT), str(HIPAD_ROOT / "projects")]:
        if path not in sys.path:
            sys.path.insert(0, path)
    hipad_bench2drive = str(HIPAD_ROOT / "bench2drive")
    if hipad_bench2drive not in sys.path:
        sys.path.insert(0, hipad_bench2drive)
    module_path = HIPAD_ROOT / "bench2drive" / "leaderboard" / "team_code" / "hipad_b2d_agent.py"
    spec = importlib.util.spec_from_file_location("hipad_b2d_agent_live_compare", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load HiPAD agent module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SparseAgent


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
        save_path=str(PROJECT_ROOT / "alignment_results"),
        runtime_dir=os.environ.get("XDG_RUNTIME_DIR", ""),
        vk_icd_filenames=os.environ.get("VK_ICD_FILENAMES", ""),
    )
    observation = ObservationConfig(image_width=1600, image_height=900)
    reward = RewardConfig()
    step_manager = StepManagerConfig(timeout=600.0, max_tick_count=4000, tick_interval=0.05)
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
    env = TeacherExperimentBench2DriveSACEnv(config)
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
    for obs_cam, hipad_cam in zip(OBS_CAMERA_NAMES, CAMERA_NAMES):
        input_data[hipad_cam] = (frame, np.asarray(packet[f"raw_{obs_cam}"], dtype=np.uint8))
    input_data["bev"] = (frame, np.asarray(packet["raw_bev"], dtype=np.uint8))
    input_data["GPS"] = (frame, np.asarray(packet["gps"], dtype=np.float32))
    input_data["IMU"] = (frame, imu)
    input_data["SPEED"] = (frame, {"speed": float(state[0]) if state.size > 0 else 0.0})
    return input_data


def _extract_data(value):
    return value.data if hasattr(value, "data") else value


@torch.no_grad()
def run_original_hipad_forward(agent, input_data: Dict):
    if not agent.initialized:
        agent.init()

    tick_data = agent.tick(input_data)
    inputs = {}
    inputs["img"] = []
    inputs["folder"] = ""
    inputs["scene_token"] = ""
    inputs["lidar2img"] = []
    inputs["lidar2cam"] = []
    inputs["frame_idx"] = 0
    inputs["timestamp"] = agent.step / agent.frame_rate
    for cam in CAMERA_NAMES:
        inputs["lidar2img"].append(agent.lidar2img[cam])
        inputs["lidar2cam"].append(agent.lidar2cam[cam])
        img = tick_data["imgs"][cam]
        if agent.use_bgr_img:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        inputs["img"].append(img)
    inputs["lidar2img"] = np.stack(inputs["lidar2img"], axis=0)
    inputs["lidar2cam"] = np.stack(inputs["lidar2cam"], axis=0)
    inputs["aug_config"] = agent.get_augmentation()

    ego_pos = [tick_data["pos"][0], -tick_data["pos"][1]]
    target_xy = [tick_data["target_xy"][0], -tick_data["target_xy"][1]]
    target_xy_next = [tick_data["target_xy_next"][0], -tick_data["target_xy_next"][1]]
    raw_theta = tick_data["compass"] if not math.isnan(tick_data["compass"]) else 0.0
    ego_speed = tick_data["speed"]
    acceleration = tick_data["acceleration"]
    ego_accel = [acceleration[0], -acceleration[1], acceleration[2]]
    angular_velocity = -tick_data["angular_velocity"]

    custom_status = np.zeros(6, dtype=np.float32)
    custom_status[0] = ego_speed
    custom_status[1:3] = ego_accel[:2]
    custom_status[3:5] = angular_velocity[:2]
    custom_status[5] = agent.pid_metadata["steer"] if hasattr(agent, "pid_metadata") else 0.0
    inputs["custom_status"] = np.array(custom_status, np.float32)

    command = tick_data["command"]
    if command < 0:
        command = 4
    command -= 1
    command_onehot = np.zeros(6, np.float32)
    command_onehot[command] = 1
    inputs["command"] = command
    inputs["gt_ego_fut_cmd"] = command_onehot

    target_xy = np.array([target_xy[0] - ego_pos[0], target_xy[1] - ego_pos[1]], dtype=np.float32)
    target_xy_next = np.array([target_xy_next[0] - ego_pos[0], target_xy_next[1] - ego_pos[1]], dtype=np.float32)
    rotation_matrix = np.array(
        [
            [np.cos(raw_theta), -np.sin(raw_theta)],
            [np.sin(raw_theta), np.cos(raw_theta)],
        ],
        dtype=np.float32,
    )
    target_point = np.array(rotation_matrix @ target_xy, dtype=np.float32)
    target_point_next = np.array(rotation_matrix @ target_xy_next, dtype=np.float32)
    inputs["target_point"] = target_point
    inputs["target_point_next"] = target_point_next

    ego_theta = -raw_theta + np.pi / 2
    ego2world = np.eye(4)
    from pyquaternion import Quaternion

    ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
    ego2world[0:2, 3] = ego_pos
    lidar2global = ego2world @ agent.lidar2ego
    inputs["l2g_r_mat"] = lidar2global[0:3, 0:3]
    inputs["l2g_t"] = lidar2global[0:3, 3]
    inputs["lidar2global"] = lidar2global
    image_h, image_w = agent.data_aug_conf["final_dim"]
    inputs["image_wh"] = np.array([[image_w, image_h] for _ in CAMERA_NAMES], dtype=np.float32)

    raw_inputs = {
        key: (value.copy() if isinstance(value, np.ndarray) else value)
        for key, value in inputs.items()
        if key not in {"img"}
    }
    raw_inputs["img"] = [img.copy() for img in inputs["img"]]

    prepared = agent.inference_only_pipeline(inputs)
    from mmcv.parallel import DataContainer
    from mmcv.parallel.collate import collate as mm_collate_to_batch_form

    prepared = mm_collate_to_batch_form([prepared], samples_per_gpu=1)
    for key, value in prepared.items():
        if isinstance(value, DataContainer):
            prepared[key] = value.data[0]
        elif isinstance(value[0], DataContainer):
            prepared[key] = value[0].data
        else:
            prepared[key] = value
        if isinstance(prepared[key], torch.Tensor):
            prepared[key] = prepared[key].to(agent.device)

    outputs = agent.model(
        img=prepared["img"],
        img_metas=prepared["img_metas"],
        projection_mat=prepared["projection_mat"],
        gt_ego_fut_cmd=prepared["gt_ego_fut_cmd"],
        image_wh=prepared["image_wh"],
        timestamp=prepared["timestamp"],
        target_point=prepared["target_point"],
        rescale=True,
        return_loss=False,
    )
    img_bbox = outputs[0].get("img_bbox", {})
    plan_temp = img_bbox.get("plan_speed_5hz", img_bbox.get("plan_temp_5hz"))
    plan_spat = img_bbox.get("plan_spat_2m")
    plan_temp = None if plan_temp is None else np.asarray(plan_temp.detach().cpu().numpy(), dtype=np.float32)
    plan_spat = None if plan_spat is None else np.asarray(plan_spat.detach().cpu().numpy(), dtype=np.float32)

    control_traj = plan_temp if plan_temp is not None else plan_spat
    steer_traj, throttle_traj, brake_traj, metadata_traj = agent.pidcontroller.control_pid(
        control_traj, None, np.asarray(ego_speed, dtype=np.float32), target_point
    )
    control = carla.VehicleControl()
    control.steer = np.clip(float(steer_traj), -1.0, 1.0)
    control.throttle = np.clip(float(throttle_traj), 0.0, 0.75)
    control.brake = np.clip(float(brake_traj), 0.0, 1.0 if throttle_traj <= brake_traj else 0.0)
    agent.pid_metadata = metadata_traj
    agent.pid_metadata["steer"] = control.steer

    return {
        "tick_data": tick_data,
        "raw_inputs": raw_inputs,
        "prepared": prepared,
        "plan_temp": plan_temp,
        "plan_spat": plan_spat,
        "control": control,
    }


@torch.no_grad()
def run_wrapper_forward(wrapper: HiPADTeacherWrapper, observation: Dict):
    raw_inputs = wrapper._prepare_inputs(observation)
    prepared = wrapper._batchify(dict(raw_inputs))
    outputs = wrapper._model(
        img=prepared["img"],
        img_metas=prepared["img_metas"],
        projection_mat=prepared["projection_mat"],
        gt_ego_fut_cmd=prepared["gt_ego_fut_cmd"],
        image_wh=prepared["image_wh"],
        timestamp=prepared["timestamp"],
        target_point=prepared["target_point"],
        rescale=True,
        return_loss=False,
    )
    img_bbox = outputs[0].get("img_bbox", {})
    plan_temp = img_bbox.get("plan_speed_5hz", img_bbox.get("plan_temp_5hz"))
    plan_spat = img_bbox.get("plan_spat_2m")
    plan_temp = None if plan_temp is None else np.asarray(plan_temp.detach().cpu().numpy(), dtype=np.float32)
    plan_spat = None if plan_spat is None else np.asarray(plan_spat.detach().cpu().numpy(), dtype=np.float32)
    return {
        "raw_inputs": raw_inputs,
        "prepared": prepared,
        "plan_temp": plan_temp,
        "plan_spat": plan_spat,
    }


def compare_array(name: str, ref, cur) -> Dict:
    if ref is None and cur is None:
        return {"name": name, "ref_shape": None, "cur_shape": None, "max_abs_diff": 0.0, "mean_abs_diff": 0.0}
    if ref is None or cur is None:
        return {
            "name": name,
            "ref_shape": None if ref is None else list(np.asarray(ref).shape),
            "cur_shape": None if cur is None else list(np.asarray(cur).shape),
            "one_side_missing": True,
        }
    ref_arr = np.asarray(ref)
    cur_arr = np.asarray(cur)
    result = {
        "name": name,
        "ref_shape": list(ref_arr.shape),
        "cur_shape": list(cur_arr.shape),
    }
    if ref_arr.shape != cur_arr.shape:
        result["shape_mismatch"] = True
        return result
    diff = ref_arr.astype(np.float64) - cur_arr.astype(np.float64)
    result["max_abs_diff"] = float(np.max(np.abs(diff))) if diff.size else 0.0
    result["mean_abs_diff"] = float(np.mean(np.abs(diff))) if diff.size else 0.0
    return result


def compare_scalar(name: str, ref, cur) -> Dict:
    return {"name": name, "ref": ref, "cur": cur, "match": bool(ref == cur)}


def _prepared_array(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_prepared_array(item) for item in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _unwrap_img_meta(prepared: Dict) -> Dict:
    img_metas = prepared.get("img_metas")
    if img_metas is None:
        return {}
    if isinstance(img_metas, list) and img_metas:
        if isinstance(img_metas[0], list) and img_metas[0]:
            return img_metas[0][0]
        if isinstance(img_metas[0], dict):
            return img_metas[0]
    if isinstance(img_metas, dict):
        return img_metas
    return {}


def trajectory_to_bev_points(trajectory: np.ndarray, canvas_shape: Tuple[int, int, int]) -> np.ndarray:
    if trajectory is None:
        return None
    traj = np.asarray(trajectory, dtype=np.float32)
    if traj.ndim != 2 or traj.shape[-1] != 2 or traj.shape[0] == 0:
        return None
    topdown_intrinsics = np.array(
        [[548.993771650447, 0.0, 256.0, 0.0], [0.0, 548.993771650447, 256.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    coor2topdown = topdown_intrinsics @ np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 50.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    traj = np.concatenate([np.zeros((1, 2), dtype=np.float32), traj], axis=0)
    pts_4d = np.stack([traj[:, 0], traj[:, 1], np.zeros((traj.shape[0],), dtype=np.float32), np.ones((traj.shape[0],), dtype=np.float32)])
    pts_2d = (coor2topdown @ pts_4d).T
    valid = pts_2d[:, 2] > 1e-6
    pts_2d = pts_2d[valid]
    if len(pts_2d) < 2:
        return None
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    points = np.round(pts_2d[:, :2]).astype(np.int32)
    h, w = canvas_shape[:2]
    mask = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    points = points[mask]
    if len(points) < 2:
        return None
    return points.reshape(-1, 1, 2)


def draw_bev_overlay(bev_rgb: np.ndarray, ref_traj: np.ndarray, wrapper_traj: np.ndarray, output_path: Path):
    canvas = bev_rgb.copy()
    for traj, color in ((ref_traj, (0, 255, 255)), (wrapper_traj, (255, 96, 32))):
        points = trajectory_to_bev_points(traj, canvas.shape)
        if points is None:
            continue
        cv2.polylines(canvas, [points], False, color, 4, lineType=cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[0, 0]), 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[-1, 0]), 4, color, -1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def draw_single_bev_overlay(bev_rgb: np.ndarray, trajectory: np.ndarray, color, output_path: Path):
    canvas = bev_rgb.copy()
    points = trajectory_to_bev_points(trajectory, canvas.shape)
    if points is not None:
        cv2.polylines(canvas, [points], False, color, 4, lineType=cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[0, 0]), 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[-1, 0]), 4, color, -1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def save_step_artifacts(step_dir: Path, observation: Dict, ref_result: Dict, wrapper_result: Dict, comparison: Dict):
    step_dir.mkdir(parents=True, exist_ok=True)
    bev_rgb = np.asarray(observation["bev"], dtype=np.uint8)
    cv2.imwrite(str(step_dir / "bev.png"), cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR))
    draw_single_bev_overlay(bev_rgb, ref_result["plan_temp"], (0, 255, 255), step_dir / "hipad_plan_temp.png")
    draw_single_bev_overlay(bev_rgb, wrapper_result["plan_temp"], (255, 96, 32), step_dir / "teacher_plan_temp.png")
    draw_bev_overlay(bev_rgb, ref_result["plan_temp"], wrapper_result["plan_temp"], step_dir / "bev_overlay_plan_temp.png")
    draw_single_bev_overlay(bev_rgb, ref_result["plan_spat"], (0, 255, 255), step_dir / "hipad_plan_spat.png")
    draw_single_bev_overlay(bev_rgb, wrapper_result["plan_spat"], (255, 96, 32), step_dir / "teacher_plan_spat.png")
    draw_bev_overlay(bev_rgb, ref_result["plan_spat"], wrapper_result["plan_spat"], step_dir / "bev_overlay_plan_spat.png")
    with open(step_dir / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Live same-route HiPAD-vs-wrapper alignment verification")
    parser.add_argument("--route", default="0", help="Route index/id/name")
    parser.add_argument("--steps", default=0, type=int, help="<=0 means run until the episode terminates or truncates")
    parser.add_argument("--skip-initial-steps", default=1, type=int, help="Ignore the first N compared steps in steady-state summaries")
    parser.add_argument("--port", default=30200, type=int)
    parser.add_argument("--traffic-manager-port", default=52000, type=int)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "agent_comparison" / "hipad_teacher_live"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SAVE_PATH", str(output_dir / "hipad_agent_runtime"))
    os.environ.setdefault("IS_BENCH2DRIVE", "1")

    env, route_config = make_env(args.route, args.port, args.traffic_manager_port)
    route_name = route_config["name"]
    results = []
    try:
        observation, info = env.reset(force_new_route=True)
        SparseAgent = _import_sparse_agent()
        original_agent = SparseAgent(env.config.simulation.host, env.config.simulation.port, debug=False)
        config_path = "/home/tmp2/HiP-AD/projects/configs/hipad_b2d_stage2.py"
        checkpoint_path = "/home/tmp2/HiP-AD/hipad_stage2.pth"
        original_agent.setup(f"{config_path}+{checkpoint_path}+live_compare")
        original_agent.set_global_plan(env.route_scenario.gps_route, env.route_scenario.route)

        wrapper = HiPADTeacherWrapper(
            project_root=str(HIPAD_ROOT),
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            enabled=True,
        )
        wrapper.set_global_plan(env.route_scenario.gps_route, env.route_scenario.route)
        wrapper._lazy_init()
        warmup_observations = env.get_reset_warmup_observations() if hasattr(env, "get_reset_warmup_observations") else []
        if not warmup_observations and hasattr(env, "get_reset_warmup_observation"):
            warmup_observation = env.get_reset_warmup_observation()
            if warmup_observation is not None:
                warmup_observations = [warmup_observation]
        for warmup_observation in warmup_observations:
            warmup_packet = env.obs_builder.get_sensor_packet(int(warmup_observation["sensor_frame"]))
            warmup_input_data = build_input_data_from_packet(warmup_packet, warmup_observation)
            run_original_hipad_forward(original_agent, warmup_input_data)
            wrapper.prime(warmup_observation)

        max_steps = int(args.steps) if int(args.steps) > 0 else int(getattr(env.config, "max_episode_steps", 4000))
        for step_idx in range(max_steps):
            packet = env.obs_builder.get_sensor_packet(int(observation["sensor_frame"]))
            input_data = build_input_data_from_packet(packet, observation)
            ref_result = run_original_hipad_forward(original_agent, input_data)
            wrapper_result = run_wrapper_forward(wrapper, observation)
            ref_meta = _unwrap_img_meta(ref_result["prepared"])
            wrapper_meta = _unwrap_img_meta(wrapper_result["prepared"])

            comparison = {
                "step": step_idx,
                "route_name": route_name,
                "scene_token": observation.get("scene_token"),
                "input_diffs": {
                    "command": compare_scalar("command", ref_result["raw_inputs"]["command"], wrapper_result["raw_inputs"]["command"]),
                    "target_point": compare_array("target_point", ref_result["raw_inputs"]["target_point"], wrapper_result["raw_inputs"]["target_point"]),
                    "target_point_next": compare_array("target_point_next", ref_result["raw_inputs"]["target_point_next"], wrapper_result["raw_inputs"]["target_point_next"]),
                    "custom_status": compare_array("custom_status", ref_result["raw_inputs"]["custom_status"], wrapper_result["raw_inputs"]["custom_status"]),
                    "gt_ego_fut_cmd": compare_array("gt_ego_fut_cmd", ref_result["raw_inputs"]["gt_ego_fut_cmd"], wrapper_result["raw_inputs"]["gt_ego_fut_cmd"]),
                    "l2g_r_mat": compare_array("l2g_r_mat", ref_result["raw_inputs"]["l2g_r_mat"], wrapper_result["raw_inputs"]["l2g_r_mat"]),
                    "l2g_t": compare_array("l2g_t", ref_result["raw_inputs"]["l2g_t"], wrapper_result["raw_inputs"]["l2g_t"]),
                    "image_wh": compare_array("image_wh", ref_result["raw_inputs"]["image_wh"], wrapper_result["raw_inputs"]["image_wh"]),
                    "cam_front": compare_array("cam_front", ref_result["raw_inputs"]["img"][0], wrapper_result["raw_inputs"]["img"][0]),
                    "cam_front_left": compare_array("cam_front_left", ref_result["raw_inputs"]["img"][1], wrapper_result["raw_inputs"]["img"][1]),
                    "cam_front_right": compare_array("cam_front_right", ref_result["raw_inputs"]["img"][2], wrapper_result["raw_inputs"]["img"][2]),
                    "cam_back": compare_array("cam_back", ref_result["raw_inputs"]["img"][3], wrapper_result["raw_inputs"]["img"][3]),
                    "cam_back_left": compare_array("cam_back_left", ref_result["raw_inputs"]["img"][4], wrapper_result["raw_inputs"]["img"][4]),
                    "cam_back_right": compare_array("cam_back_right", ref_result["raw_inputs"]["img"][5], wrapper_result["raw_inputs"]["img"][5]),
                },
                "prepared_diffs": {
                    "img": compare_array("img", _prepared_array(ref_result["prepared"]["img"]), _prepared_array(wrapper_result["prepared"]["img"])),
                    "img_cam_front": compare_array(
                        "img_cam_front",
                        _prepared_array(ref_result["prepared"]["img"])[0, 0],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 0],
                    ),
                    "img_cam_front_left": compare_array(
                        "img_cam_front_left",
                        _prepared_array(ref_result["prepared"]["img"])[0, 1],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 1],
                    ),
                    "img_cam_front_right": compare_array(
                        "img_cam_front_right",
                        _prepared_array(ref_result["prepared"]["img"])[0, 2],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 2],
                    ),
                    "img_cam_back": compare_array(
                        "img_cam_back",
                        _prepared_array(ref_result["prepared"]["img"])[0, 3],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 3],
                    ),
                    "img_cam_back_left": compare_array(
                        "img_cam_back_left",
                        _prepared_array(ref_result["prepared"]["img"])[0, 4],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 4],
                    ),
                    "img_cam_back_right": compare_array(
                        "img_cam_back_right",
                        _prepared_array(ref_result["prepared"]["img"])[0, 5],
                        _prepared_array(wrapper_result["prepared"]["img"])[0, 5],
                    ),
                    "projection_mat": compare_array(
                        "projection_mat",
                        _prepared_array(ref_result["prepared"]["projection_mat"]),
                        _prepared_array(wrapper_result["prepared"]["projection_mat"]),
                    ),
                    "target_point": compare_array(
                        "target_point",
                        _prepared_array(ref_result["prepared"]["target_point"]),
                        _prepared_array(wrapper_result["prepared"]["target_point"]),
                    ),
                    "gt_ego_fut_cmd": compare_array(
                        "gt_ego_fut_cmd",
                        _prepared_array(ref_result["prepared"]["gt_ego_fut_cmd"]),
                        _prepared_array(wrapper_result["prepared"]["gt_ego_fut_cmd"]),
                    ),
                    "image_wh": compare_array(
                        "image_wh",
                        _prepared_array(ref_result["prepared"]["image_wh"]),
                        _prepared_array(wrapper_result["prepared"]["image_wh"]),
                    ),
                    "meta_timestamp": compare_array(
                        "meta_timestamp",
                        ref_meta.get("timestamp"),
                        wrapper_meta.get("timestamp"),
                    ),
                    "meta_scene_token": compare_scalar(
                        "meta_scene_token",
                        ref_meta.get("scene_token"),
                        wrapper_meta.get("scene_token"),
                    ),
                    "meta_T_global": compare_array(
                        "meta_T_global",
                        ref_meta.get("T_global"),
                        wrapper_meta.get("T_global"),
                    ),
                    "meta_T_global_inv": compare_array(
                        "meta_T_global_inv",
                        ref_meta.get("T_global_inv"),
                        wrapper_meta.get("T_global_inv"),
                    ),
                },
                "output_diffs": {
                    "plan_temp": compare_array("plan_temp", ref_result["plan_temp"], wrapper_result["plan_temp"]),
                    "plan_spat": compare_array("plan_spat", ref_result["plan_spat"], wrapper_result["plan_spat"]),
                },
                "plans": {
                    "hipad_plan_temp": None if ref_result["plan_temp"] is None else np.asarray(ref_result["plan_temp"]).tolist(),
                    "teacher_plan_temp": None if wrapper_result["plan_temp"] is None else np.asarray(wrapper_result["plan_temp"]).tolist(),
                    "hipad_plan_spat": None if ref_result["plan_spat"] is None else np.asarray(ref_result["plan_spat"]).tolist(),
                    "teacher_plan_spat": None if wrapper_result["plan_spat"] is None else np.asarray(wrapper_result["plan_spat"]).tolist(),
                },
            }
            results.append(comparison)
            save_step_artifacts(output_dir / f"step_{step_idx:04d}", observation, ref_result, wrapper_result, comparison)

            control = ref_result["control"]
            action = np.array(
                [
                    float(control.steer),
                    -float(control.brake) if float(control.brake) > 0.0 else float(control.throttle),
                ],
                dtype=np.float32,
            )
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        summary = {
            "route_name": route_name,
            "num_steps": len(results),
            "skip_initial_steps": int(args.skip_initial_steps),
            "input_max_abs": {},
            "prepared_max_abs": {},
            "output_max_abs": {},
            "steady_state_input_max_abs": {},
            "steady_state_prepared_max_abs": {},
            "steady_state_output_max_abs": {},
        }
        steady_results = results[int(args.skip_initial_steps):]
        for field in [
            "target_point",
            "target_point_next",
            "custom_status",
            "gt_ego_fut_cmd",
            "l2g_r_mat",
            "l2g_t",
            "image_wh",
            "cam_front",
            "cam_front_left",
            "cam_front_right",
            "cam_back",
            "cam_back_left",
            "cam_back_right",
        ]:
            values = [
                step["input_diffs"][field].get("max_abs_diff")
                for step in results
                if "max_abs_diff" in step["input_diffs"][field]
            ]
            summary["input_max_abs"][field] = None if not values else float(max(values))
            steady_values = [
                step["input_diffs"][field].get("max_abs_diff")
                for step in steady_results
                if "max_abs_diff" in step["input_diffs"][field]
            ]
            summary["steady_state_input_max_abs"][field] = None if not steady_values else float(max(steady_values))
        for field in [
            "img",
            "img_cam_front",
            "img_cam_front_left",
            "img_cam_front_right",
            "img_cam_back",
            "img_cam_back_left",
            "img_cam_back_right",
            "projection_mat",
            "target_point",
            "gt_ego_fut_cmd",
            "image_wh",
            "meta_timestamp",
            "meta_T_global",
            "meta_T_global_inv",
        ]:
            values = [
                step["prepared_diffs"][field].get("max_abs_diff")
                for step in results
                if "max_abs_diff" in step["prepared_diffs"][field]
            ]
            summary["prepared_max_abs"][field] = None if not values else float(max(values))
            steady_values = [
                step["prepared_diffs"][field].get("max_abs_diff")
                for step in steady_results
                if "max_abs_diff" in step["prepared_diffs"][field]
            ]
            summary["steady_state_prepared_max_abs"][field] = None if not steady_values else float(max(steady_values))
        for field in ["plan_temp", "plan_spat"]:
            values = [
                step["output_diffs"][field].get("max_abs_diff")
                for step in results
                if "max_abs_diff" in step["output_diffs"][field]
            ]
            summary["output_max_abs"][field] = None if not values else float(max(values))
            steady_values = [
                step["output_diffs"][field].get("max_abs_diff")
                for step in steady_results
                if "max_abs_diff" in step["output_diffs"][field]
            ]
            summary["steady_state_output_max_abs"][field] = None if not steady_values else float(max(steady_values))

        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
