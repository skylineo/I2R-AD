#!/usr/bin/env python3
"""Standalone teacher-distillation VAD-SAC trainer with auto-restart."""

import argparse
import hashlib
import os
import sys
import time
import threading
import signal
import subprocess
import json
import shutil
import traceback
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import cv2

# Add paths
_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'leaderboard'))
sys.path.insert(0, str(_PROJECT_ROOT / 'scenario_runner'))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

_CARLA_ROOT = Path('/home/tmp2/carla')
_CARLA_EGG = _CARLA_ROOT / 'PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg'
if _CARLA_EGG.exists():
    sys.path.insert(0, str(_CARLA_EGG))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI/carla'))
sys.path.insert(0, str(_CARLA_ROOT / 'PythonAPI'))

import rl.env as env_module
from rl.env import RLEnvConfig
from rl.env_teacher_experiment import TeacherExperimentBench2DriveSACEnv
from rl.replay import ReplayBuffer
from rl.replay_teacher_experiment import TeacherFeatureReplayBuffer
from rl.route_scenario_teacher_experiment import TeacherExperimentRouteScenario
from rl.vad_sac_agent_teacher_experiment import TeacherDistillVADSACAgent
from rl.teacher_phase_scheduler import (
    TeacherPhaseController,
    TeacherPhaseControllerConfig,
    TeacherPhaseDecision,
    TeacherPhaseWindowStats,
)
from Bench2DriveZoo.team_code.pid_controller import PIDController

from rl.vad_sac_config_teacher_experiment import TeacherExperimentVADSACConfig
from rl.obs_builder import ObservationConfig
from rl.reward import RewardConfig
from rl.roach_reward import RoachRewardMonitor
from rl.sim_backend import SimulationConfig
from rl.step_manager import StepManagerConfig


_TEACHER_DEFAULTS = TeacherExperimentVADSACConfig()
_TEACHER_DEFAULT_PORT = 30100
_TEACHER_DEFAULT_TM_PORT = 51000
_TEACHER_DEFAULT_BEV_DIR = str(_PROJECT_ROOT / 'results_teacher_experiment' / 'bev_debug')
_TRAJ_CANDIDATES_PATH = Path(_TEACHER_DEFAULTS.paired_traj_bank_path)

Bench2DriveSACEnv = TeacherExperimentBench2DriveSACEnv
FeatureReplayBuffer = TeacherFeatureReplayBuffer
VADSACAgent = TeacherDistillVADSACAgent
VADSACConfig = TeacherExperimentVADSACConfig
env_module.RouteScenario = TeacherExperimentRouteScenario


class StableLogger:
    """Logger with crash recovery tracking."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = self.log_dir / f'stable_train_{timestamp}.log'
        self.crash_count = 0
        self.restart_count = 0

    def log(self, message: str, level='INFO'):
        """Log message to file and console."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{timestamp}] [{level}] {message}'
        print(line)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_file, 'a') as f:
            f.write(line + '\n')

    def log_crash(self, error_msg: str):
        """Log crash information."""
        self.crash_count += 1
        self.log(f'Crash #{self.crash_count}: {error_msg}', level='CRASH')

    def log_restart(self, reason: str):
        """Log restart information."""
        self.restart_count += 1
        self.log(f'Restart #{self.restart_count}: {reason}', level='RESTART')


class WallclockHeartbeat:
    """Background watchdog that logs trainer liveness on wallclock time."""

    def __init__(self, logger: StableLogger, interval_seconds: float = 60.0):
        self.logger = logger
        self.interval_seconds = max(1.0, float(interval_seconds))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        now = time.time()
        self._state = {
            'phase': 'init',
            'total_step': 0,
            'total_episode': 0,
            'episode_length': 0,
            'episode_reward': 0.0,
            'route_name': '',
            'replay_size': 0,
            'sensor_frame_exact': None,
            'replay_transition_skipped': None,
            'last_progress_time': now,
            'last_update_time': now,
        }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name='wallclock-heartbeat', daemon=True)
        self._thread.start()

    def update(self, **kwargs) -> None:
        with self._lock:
            prev_step = int(self._state.get('total_step', 0))
            self._state.update(kwargs)
            now = time.time()
            if int(self._state.get('total_step', 0)) != prev_step:
                self._state['last_progress_time'] = now
            self._state['last_update_time'] = now

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            snapshot = self._snapshot()
            now = time.time()
            stalled_for = now - float(snapshot.get('last_progress_time', now))
            idle_for = now - float(snapshot.get('last_update_time', now))
            level = 'WARNING' if stalled_for >= self.interval_seconds * 2.0 else 'INFO'
            self.logger.log(
                f'[Watchdog] phase={snapshot.get("phase")} '
                f'step={snapshot.get("total_step")} '
                f'episode={snapshot.get("total_episode", 0) + 1} '
                f'episode_length={snapshot.get("episode_length")} '
                f'episode_return={snapshot.get("episode_reward", 0.0):.3f} '
                f'route={snapshot.get("route_name")} '
                f'replay={snapshot.get("replay_size")} '
                f'sensor_exact={snapshot.get("sensor_frame_exact")} '
                f'replay_skip={snapshot.get("replay_transition_skipped")} '
                f'stalled_for={stalled_for:.1f}s '
                f'idle_for={idle_for:.1f}s',
                level=level,
            )


class TeacherPhaseMonitor:
    """Collect rolling-window metrics for teacher phase promotion."""

    def __init__(self, check_interval_steps: int = 1000):
        self.check_interval_steps = max(1, int(check_interval_steps))
        self._last_check_step = -1
        self._critic_q_loss_history = deque(maxlen=64)
        self._q_value_history = deque(maxlen=64)
        self._actor_rollout_history = deque(maxlen=32)
        self._route_progress_history = deque(maxlen=32)
        self._collision_history = deque(maxlen=32)
        self._stuck_history = deque(maxlen=32)
        self._gap_count_history = deque(maxlen=64)
        self._gap_median_history = deque(maxlen=64)
        self._gap_positive_rate_history = deque(maxlen=64)
        self._critic_q_loss_ema = None

    def record_update(self, metrics: dict) -> None:
        critic_q_loss = float(metrics.get('critic_q_loss', 0.0))
        self._critic_q_loss_history.append(critic_q_loss)
        if self._critic_q_loss_ema is None:
            self._critic_q_loss_ema = critic_q_loss
        else:
            self._critic_q_loss_ema = 0.9 * float(self._critic_q_loss_ema) + 0.1 * critic_q_loss

        self._q_value_history.append(float(metrics.get('q_value', 0.0)))
        self._gap_count_history.append(int(metrics.get('teacher_gap_sample_count', 0)))
        self._gap_median_history.append(float(metrics.get('median_q_gap_high_conf', 0.0)))
        self._gap_positive_rate_history.append(float(metrics.get('positive_q_gap_rate_high_conf', 0.0)))

    def record_episode_end(self, rollout_source: str, info: dict) -> None:
        rollout_source = str(rollout_source or '')
        actor_dominated = 1.0 if rollout_source.startswith('policy') else 0.0
        self._actor_rollout_history.append(actor_dominated)
        self._route_progress_history.append(float((info or {}).get('route_progress', 0.0)))
        reasons = (info or {}).get('termination_reasons', []) or []
        if isinstance(reasons, str):
            reasons = [reasons]
        reasons = {str(reason) for reason in reasons}
        self._collision_history.append(1.0 if 'collision' in reasons else 0.0)
        self._stuck_history.append(1.0 if 'vehicle_stuck' in reasons else 0.0)

    def should_check(self, total_step: int) -> bool:
        total_step = int(total_step)
        if total_step <= 0 or total_step == self._last_check_step:
            return False
        if total_step % self.check_interval_steps != 0:
            return False
        self._last_check_step = total_step
        return True

    @staticmethod
    def _cv(values: deque) -> float:
        if not values:
            return 1e9
        arr = np.asarray(values, dtype=np.float32)
        mean = float(np.mean(arr))
        if abs(mean) < 1e-6:
            return 1e9
        return float(np.std(arr) / abs(mean))

    @staticmethod
    def _mean(values: deque) -> float:
        if not values:
            return 0.0
        return float(np.mean(np.asarray(values, dtype=np.float32)))

    @staticmethod
    def _median(values: deque) -> float:
        if not values:
            return 0.0
        return float(np.median(np.asarray(values, dtype=np.float32)))

    def build_stats(self, total_step: int, replay_size: int) -> TeacherPhaseWindowStats:
        return TeacherPhaseWindowStats(
            total_step=int(total_step),
            replay_size=int(replay_size),
            critic_q_loss_ema=float(self._critic_q_loss_ema if self._critic_q_loss_ema is not None else 1e9),
            critic_q_loss_cv=self._cv(self._critic_q_loss_history),
            q_value_cv=self._cv(self._q_value_history),
            actor_rollout_ratio_recent=self._mean(self._actor_rollout_history),
            median_route_progress_recent=self._median(self._route_progress_history),
            collision_rate_recent=self._mean(self._collision_history),
            stuck_rate_recent=self._mean(self._stuck_history),
            teacher_gap_sample_count=int(sum(self._gap_count_history)),
            median_q_gap_high_conf=self._median(self._gap_median_history),
            positive_q_gap_rate_high_conf=self._mean(self._gap_positive_rate_history),
        )


class BEVDebugSaver:
    """Save BEV frames with candidate and executed trajectory overlays."""

    def __init__(self, save_dir: str, max_steps: int):
        self.max_steps = max_steps
        self.root = Path(save_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.root / 'images'
        self.stable_images_dir = self.root / 'images_stable'
        self.raw_images_dir = self.root / 'images_raw'
        self.meta_dir = self.root / 'meta'
        self.eval_images_dir = self.root / 'eval_images'
        self.eval_stable_images_dir = self.root / 'eval_images_stable'
        self.eval_raw_images_dir = self.root / 'eval_images_raw'
        self.eval_meta_dir = self.root / 'eval_meta'
        self.teacher_rollout_plans_path = self.root / 'teacher_rollout_plans.jsonl'
        self.traj_candidates = None
        self._candidate_overlay_cache = {}
        self._train_episode_key = None
        self._eval_episode_key = None
        if self.max_steps > 0:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self.stable_images_dir.mkdir(parents=True, exist_ok=True)
            self.raw_images_dir.mkdir(parents=True, exist_ok=True)
            self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.eval_images_dir.mkdir(parents=True, exist_ok=True)
        self.eval_stable_images_dir.mkdir(parents=True, exist_ok=True)
        self.eval_raw_images_dir.mkdir(parents=True, exist_ok=True)
        self.eval_meta_dir.mkdir(parents=True, exist_ok=True)

        topdown_intrinsics = np.array([
            [548.993771650447, 0.0, 256.0, 0.0],
            [0.0, 548.993771650447, 256.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)
        self.coor2topdown = topdown_intrinsics @ np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 50.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)

    def set_candidate_trajectories(self, traj_candidates):
        self.traj_candidates = None if traj_candidates is None else np.asarray(traj_candidates, dtype=np.float32)
        self._candidate_overlay_cache.clear()

    @staticmethod
    def _clear_visualization_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except FileNotFoundError:
                    pass

    def _activate_train_episode(self, episode_key: int) -> None:
        episode_key = int(episode_key)
        if self._train_episode_key == episode_key:
            return
        for path in (self.raw_images_dir, self.images_dir, self.stable_images_dir, self.meta_dir):
            self._clear_visualization_dir(path)
        self._train_episode_key = episode_key

    def _activate_eval_episode(self, episode_key: int) -> None:
        episode_key = int(episode_key)
        if self._eval_episode_key == episode_key:
            return
        for path in (self.eval_raw_images_dir, self.eval_images_dir, self.eval_stable_images_dir, self.eval_meta_dir):
            self._clear_visualization_dir(path)
        self._eval_episode_key = episode_key

    def append_teacher_rollout_plan(
        self,
        step: int,
        observation,
        info,
        annotation: dict,
        interaction_trajectory: np.ndarray,
    ) -> None:
        if not annotation:
            return
        payload = {
            'step': int(step),
            'scene_token': observation.get('scene_token'),
            'route_name': info.get('route_name') if info else None,
            'town': info.get('town') if info else None,
            'sensor_frame': int(observation.get('sensor_frame', -1)),
            'timestamp': float(observation.get('timestamp', 0.0)),
            'rollout_source': annotation.get('rollout_source'),
            'mode_idx': int(annotation.get('mode_idx', -1)),
            'teacher_valid_mask': float(annotation.get('teacher_valid_mask', 0.0)),
            'temp_valid_mask': float(annotation.get('temp_valid_mask', 0.0)),
            'spat_valid_mask': float(annotation.get('spat_valid_mask', 0.0)),
            'teacher_speed_bin': int(annotation.get('teacher_speed_bin', -1)),
            'teacher_progress_bin': int(annotation.get('teacher_progress_bin', -1)),
            'interaction_trajectory': np.asarray(interaction_trajectory, dtype=np.float32).tolist(),
            'trajectory_temp': None if annotation.get('trajectory_temp') is None else np.asarray(annotation['trajectory_temp'], dtype=np.float32).tolist(),
            'trajectory_spat': None if annotation.get('trajectory_spat') is None else np.asarray(annotation['trajectory_spat'], dtype=np.float32).tolist(),
            'teacher_topk_idx': None if annotation.get('teacher_topk_idx') is None else np.asarray(annotation['teacher_topk_idx'], dtype=np.int32).tolist(),
            'teacher_topk_weight': None if annotation.get('teacher_topk_weight') is None else np.asarray(annotation['teacher_topk_weight'], dtype=np.float32).tolist(),
        }
        self.teacher_rollout_plans_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.teacher_rollout_plans_path, 'a') as f:
            f.write(json.dumps(payload) + '\n')

    def _prepare_bev_image(self, bev):
        bev_img = np.asarray(bev)
        if bev_img.dtype != np.uint8:
            bev_img = (bev_img * 255).astype(np.uint8) if bev_img.max() <= 1.0 else bev_img.astype(np.uint8)
        return bev_img.copy()

    def _enhance_bev_for_debug(self, bev_img: np.ndarray) -> np.ndarray:
        """Enhance dark BEV camera frames for human inspection only."""
        lab = cv2.cvtColor(bev_img, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        enhanced = cv2.merge((l_channel, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

        # Lift very dark night frames further so actors remain visible.
        mean_luma = float(np.mean(cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)))
        if mean_luma < 70.0:
            alpha = 1.8
            beta = 28
        else:
            alpha = 1.35
            beta = 12
        enhanced = cv2.convertScaleAbs(enhanced, alpha=alpha, beta=beta)
        return enhanced

    def _make_debug_canvas(self, canvas_shape):
        height, width = canvas_shape[:2]
        canvas = np.full((height, width, 3), 248, dtype=np.uint8)

        # Light grid for stable ego-centric debugging.
        for offset in range(0, width, 64):
            cv2.line(canvas, (offset, 0), (offset, height - 1), (228, 228, 228), 1, lineType=cv2.LINE_AA)
        for offset in range(0, height, 64):
            cv2.line(canvas, (0, offset), (width - 1, offset), (228, 228, 228), 1, lineType=cv2.LINE_AA)

        center = (width // 2, height // 2)
        cv2.line(canvas, (center[0], 0), (center[0], height - 1), (190, 190, 190), 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (0, center[1]), (width - 1, center[1]), (190, 190, 190), 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, center, 8, (30, 30, 30), 2, lineType=cv2.LINE_AA)
        cv2.circle(canvas, center, 3, (30, 30, 30), -1, lineType=cv2.LINE_AA)
        return canvas

    def _trajectory_to_bev_points(self, trajectory: np.ndarray, canvas_size) -> np.ndarray:
        if trajectory is None:
            return None

        line = np.asarray(trajectory, dtype=np.float32)
        if line.ndim != 2 or line.shape[0] == 0 or line.shape[1] != 2:
            return None

        line = np.concatenate([np.zeros((1, 2), dtype=np.float32), line], axis=0)
        pts_4d = np.stack([
            line[:, 0],
            line[:, 1],
            np.zeros((line.shape[0],), dtype=np.float32),
            np.ones((line.shape[0],), dtype=np.float32),
        ])
        pts_2d = (self.coor2topdown @ pts_4d).T
        valid = pts_2d[:, 2] > 1e-6
        pts_2d = pts_2d[valid]
        if len(pts_2d) < 2:
            return None

        pts_2d[:, 0] /= pts_2d[:, 2]
        pts_2d[:, 1] /= pts_2d[:, 2]
        points = np.round(pts_2d[:, :2]).astype(np.int32)
        height, width = canvas_size
        mask = (
            (points[:, 0] >= 0) & (points[:, 0] < width) &
            (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        points = points[mask]
        if len(points) < 2:
            return None
        return points.reshape(-1, 1, 2)

    def _draw_bev_trajectory(self, img: np.ndarray, trajectory: np.ndarray, color, thickness: int, outline_color=None, outline_thickness: int = 0):
        points = self._trajectory_to_bev_points(trajectory, img.shape[:2])
        if points is None:
            return img

        if outline_color is not None and outline_thickness > thickness:
            cv2.polylines(img, [points], False, outline_color, outline_thickness, lineType=cv2.LINE_AA)
        cv2.polylines(img, [points], False, color, thickness, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(points[0, 0]), max(2, thickness), color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(points[-1, 0]), max(2, thickness), color, -1, lineType=cv2.LINE_AA)
        return img

    def _save_visualization(
        self,
        stem: str,
        observation,
        trajectory,
        action,
        reward,
        info,
        executed_trajectory=None,
        route_trajectory=None,
        raw_dir: Optional[Path] = None,
        images_dir: Optional[Path] = None,
        stable_images_dir: Optional[Path] = None,
        meta_dir: Optional[Path] = None,
    ):
        raw_dir = raw_dir or self.raw_images_dir
        images_dir = images_dir or self.images_dir
        stable_images_dir = stable_images_dir or self.stable_images_dir
        meta_dir = meta_dir or self.meta_dir

        bev = observation.get('bev')
        if bev is not None:
            bev_img = self._prepare_bev_image(bev)
            cv2.imwrite(str(raw_dir / f'{stem}.png'), cv2.cvtColor(bev_img, cv2.COLOR_RGB2BGR))

            vis_img = self._enhance_bev_for_debug(bev_img)
            stable_vis_img = self._make_debug_canvas(bev_img.shape)
            candidate_overlay = self._build_candidate_overlay(vis_img.shape)
            if candidate_overlay is not None:
                vis_img = cv2.addWeighted(vis_img, 1.0, candidate_overlay, 0.18, 0.0)
                stable_vis_img = cv2.addWeighted(stable_vis_img, 1.0, candidate_overlay, 0.18, 0.0)

            if route_trajectory is not None:
                self._draw_bev_trajectory(
                    vis_img,
                    route_trajectory,
                    color=(32, 160, 255),
                    thickness=3,
                    outline_color=(255, 255, 255),
                    outline_thickness=5,
                )
                self._draw_bev_trajectory(
                    stable_vis_img,
                    route_trajectory,
                    color=(32, 160, 255),
                    thickness=3,
                    outline_color=(255, 255, 255),
                    outline_thickness=5,
                )

            self._draw_bev_trajectory(
                vis_img,
                trajectory,
                color=(255, 96, 32),
                thickness=3,
                outline_color=(255, 255, 255),
                outline_thickness=5,
            )
            self._draw_bev_trajectory(
                stable_vis_img,
                trajectory,
                color=(255, 96, 32),
                thickness=3,
                outline_color=(255, 255, 255),
                outline_thickness=5,
            )
            if executed_trajectory is not None:
                self._draw_bev_trajectory(
                    vis_img,
                    executed_trajectory,
                    color=(0, 255, 255),
                    thickness=5,
                    outline_color=(0, 0, 0),
                    outline_thickness=9,
                )
                self._draw_bev_trajectory(
                    stable_vis_img,
                    executed_trajectory,
                    color=(0, 255, 255),
                    thickness=5,
                    outline_color=(0, 0, 0),
                    outline_thickness=9,
                )
            cv2.imwrite(str(images_dir / f'{stem}.png'), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(stable_images_dir / f'{stem}.png'), cv2.cvtColor(stable_vis_img, cv2.COLOR_RGB2BGR))

        meta = {
            'step': stem,
            'reward': float(reward),
            'action': action.tolist(),
            'trajectory': trajectory.tolist(),
            'executed_trajectory': [] if executed_trajectory is None else np.asarray(executed_trajectory).tolist(),
            'route_trajectory': [] if route_trajectory is None else np.asarray(route_trajectory).tolist(),
            'candidate_count': 0 if self.traj_candidates is None else int(len(self.traj_candidates)),
            'route_name': info.get('route_name'),
            'scene_token': info.get('scene_token'),
            'town': info.get('town'),
            'speed': float(info.get('speed', 0.0)),
            'desired_speed': float(info.get('desired_speed', 0.0)),
            'mean_speed': float(info.get('mean_speed', 0.0)),
            'lateral_distance': float(info.get('lateral_distance', 0.0)),
            'light_state': info.get('light_state'),
            'r_speed': float(info.get('r_speed', 0.0)),
            'r_position': float(info.get('r_position', 0.0)),
            'r_rotation': float(info.get('r_rotation', 0.0)),
            'r_action': float(info.get('r_action', 0.0)),
            'r_terminal': float(info.get('r_terminal', 0.0)),
            'r_success': float(info.get('r_success', 0.0)),
            'scenario_running': info.get('scenario_running'),
            'world_vehicle_count': info.get('world_vehicle_count'),
            'nearby_vehicle_count': info.get('nearby_vehicle_count'),
            'nearby_vehicle_speeds': info.get('nearby_vehicle_speeds'),
            'termination': info.get('termination'),
            'termination_reasons': info.get('termination_reasons'),
            'truncation_reason': info.get('truncation_reason'),
        }
        with open(meta_dir / f'{stem}.json', 'w') as f:
            json.dump(meta, f, indent=2)

    def _build_candidate_overlay(self, canvas_shape):
        if self.traj_candidates is None or len(self.traj_candidates) == 0:
            return None

        cache_key = tuple(canvas_shape)
        if cache_key in self._candidate_overlay_cache:
            return self._candidate_overlay_cache[cache_key]

        overlay = np.zeros(canvas_shape, dtype=np.uint8)
        for candidate in self.traj_candidates:
            self._draw_bev_trajectory(overlay, candidate, color=(180, 180, 180), thickness=1)
        self._candidate_overlay_cache[cache_key] = overlay
        return overlay

    def save(self, episode_index: int, episode_step: int, observation, trajectory, action, reward, info, executed_trajectory=None):
        if self.max_steps <= 0 or episode_step > self.max_steps:
            return
        self._activate_train_episode(episode_index)
        self._save_visualization(
            f'ep{int(episode_index):04d}_{int(episode_step):04d}',
            observation,
            trajectory,
            action,
            reward,
            info,
            executed_trajectory=executed_trajectory,
        )

    def save_eval(
        self,
        total_step: int,
        eval_step: int,
        observation,
        trajectory,
        action,
        reward,
        info,
        executed_trajectory=None,
        route_trajectory=None,
    ):
        self._activate_eval_episode(total_step)
        stem = f'eval_{int(eval_step):04d}'
        self._save_visualization(
            stem,
            observation,
            trajectory,
            action,
            reward,
            info,
            executed_trajectory=executed_trajectory,
            route_trajectory=route_trajectory,
            raw_dir=self.eval_raw_images_dir,
            images_dir=self.eval_images_dir,
            stable_images_dir=self.eval_stable_images_dir,
            meta_dir=self.eval_meta_dir,
        )


def extract_pose(info):
    if info is None:
        return None
    if 'ego_x' not in info or 'ego_y' not in info or 'ego_yaw' not in info:
        return None
    return (
        float(info['ego_x']),
        float(info['ego_y']),
        float(info['ego_yaw']),
    )


def world_history_to_local_trajectory(pose_history, current_pose):
    if not pose_history or current_pose is None:
        return None

    cur_x, cur_y, cur_yaw_deg = current_pose
    yaw = np.radians(cur_yaw_deg)
    rotation_matrix = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)],
    ], dtype=np.float32)

    local_points = []
    for hist_x, hist_y, _ in pose_history:
        delta = np.array([hist_x - cur_x, hist_y - cur_y], dtype=np.float32)
        forward_left = rotation_matrix.T @ delta
        # Match the planner/PID trajectory convention used by VAD:
        # [lateral(right+), longitudinal(forward+)].
        lateral_forward = np.array(
            [-forward_left[1], forward_left[0]],
            dtype=np.float32,
        )
        local_points.append(lateral_forward)

    local_points = np.asarray(local_points, dtype=np.float32)
    if len(local_points) <= 1:
        return None

    # Drop current ego origin at the tail, then reverse the history so the
    # polyline starts from the most recent past point and extends backward.
    local_points = local_points[:-1][::-1]
    if len(local_points) == 0:
        return None
    return local_points


def world_route_to_local_trajectory(route_waypoints, current_pose, max_points: int = 120, stride: int = 2):
    """Project future route waypoints into the current ego-local top-down frame."""
    if not route_waypoints or current_pose is None:
        return None

    cur_x, cur_y, cur_yaw_deg = current_pose
    yaw = np.radians(cur_yaw_deg)
    rotation_matrix = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)],
    ], dtype=np.float32)

    local_points = []
    for waypoint in route_waypoints[::max(1, stride)]:
        transform = waypoint.transform if hasattr(waypoint, 'transform') else waypoint
        delta = np.array(
            [transform.location.x - cur_x, transform.location.y - cur_y],
            dtype=np.float32,
        )
        forward_left = rotation_matrix.T @ delta
        lateral_forward = np.array(
            [-forward_left[1], forward_left[0]],
            dtype=np.float32,
        )
        if lateral_forward[1] < -5.0:
            continue
        local_points.append(lateral_forward)
        if len(local_points) >= max_points:
            break

    if len(local_points) < 2:
        return None
    return np.asarray(local_points, dtype=np.float32)


def pack_pid_summary(action: np.ndarray, pid_metadata: dict) -> np.ndarray:
    """Compact controller summary stored in replay as a proxy for PID hidden state."""
    action = np.asarray(action, dtype=np.float32)
    return np.array(
        [
            float(action[0]),
            float(action[1]),
            float(pid_metadata.get('desired_speed', 0.0)),
            float(pid_metadata.get('angle_final', 0.0)),
            float(pid_metadata.get('angle_target', 0.0)),
            float(pid_metadata.get('delta', 0.0)),
            float(pid_metadata.get('brake', 0.0)),
        ],
        dtype=np.float32,
    )


REWARD_COMPONENT_KEYS = (
    'r_progress',
    'r_speed',
    'r_position',
    'r_rotation',
    'r_action',
    'r_stuck_soft',
    'r_terminal',
    'r_stuck_terminal',
    'r_success',
)

ROACH_REWARD_COMPONENT_KEYS = (
    'roach_reward',
    'roach_r_speed',
    'roach_r_position',
    'roach_r_rotation',
    'roach_r_action',
    'roach_r_terminal',
)


def init_reward_component_totals() -> dict:
    """Initialize per-episode reward-component accumulators."""
    return {key: 0.0 for key in REWARD_COMPONENT_KEYS}


def init_roach_reward_component_totals() -> dict:
    return {key: 0.0 for key in ROACH_REWARD_COMPONENT_KEYS}


def accumulate_reward_components(totals: dict, info: dict) -> None:
    """Accumulate step-wise reward components into episode totals."""
    if info is None:
        return
    for key in REWARD_COMPONENT_KEYS:
        totals[key] += float(info.get(key, 0.0))


def accumulate_roach_reward_components(totals: dict, info: dict) -> None:
    if info is None:
        return
    for key in ROACH_REWARD_COMPONENT_KEYS:
        totals[key] += float(info.get(key, 0.0))


def format_reward_component_totals(totals: dict, reward_total: Optional[float] = None, route_progress: Optional[float] = None) -> str:
    """Format episode reward totals for logging."""
    parts = [f'{key}={totals.get(key, 0.0):.3f}' for key in REWARD_COMPONENT_KEYS]
    if reward_total is not None:
        parts.append(f'reward_total={float(reward_total):.3f}')
    if route_progress is not None:
        parts.append(f'route_progress={float(route_progress):.4f}')
    return ' '.join(parts)


def format_roach_reward_component_totals(totals: dict) -> str:
    return ' '.join(f'{key}={totals.get(key, 0.0):.3f}' for key in ROACH_REWARD_COMPONENT_KEYS)


def commit_feature_transition(
    replay,
    transition: dict,
    next_actor_base_features: np.ndarray,
    next_critic_bev_features: np.ndarray,
    terminal_mask: bool,
) -> None:
    """Write one finalized frozen-feature transition into teacher replay."""
    agent = TeacherDistillVADSACAgent.current_instance()
    annotation = agent.pop_pending_teacher_annotation() if agent is not None else None
    annotation = annotation or {}
    replay.add(
        transition['observation'],
        transition['actor_base_features'],
        transition['critic_bev_features'],
        transition['trajectory'],
        transition['pid_summary'],
        transition['reward'],
        transition['next_observation'],
        next_actor_base_features,
        next_critic_bev_features,
        terminal_mask,
        prev_pid_summary=transition['prev_pid_summary'],
        trajectory_temp=annotation.get('trajectory_temp', transition['trajectory']),
        trajectory_spat=annotation.get('trajectory_spat', transition['trajectory']),
        mode_idx=int(annotation.get('mode_idx', -1)),
        teacher_topk_idx=annotation.get('teacher_topk_idx'),
        teacher_topk_weight=annotation.get('teacher_topk_weight'),
        temp_valid_mask=float(annotation.get('temp_valid_mask', 0.0)),
        spat_valid_mask=float(annotation.get('spat_valid_mask', 0.0)),
        teacher_speed_bin=int(annotation.get('teacher_speed_bin', -1)),
        teacher_progress_bin=int(annotation.get('teacher_progress_bin', -1)),
    )


class CarlaProcessManager:
    """Manage CARLA process with auto-restart capability."""

    def __init__(self, carla_root: str, port: int = 30000, gpu_id: int = 0):
        self.carla_root = Path(carla_root)
        self.port = port
        self.gpu_id = gpu_id
        self.process = None
        self.start_time = None

    def _runtime_dir(self) -> Path:
        """Give each trainer-owned CARLA instance a distinct runtime directory."""
        return Path(f'/tmp/carla-runtime-gpu{self.gpu_id}-port{self.port}')

    def start(self) -> bool:
        """Start CARLA server."""
        # Kill any existing CARLA processes
        self._kill_existing()
        time.sleep(2)

        carla_exe = self.carla_root / 'CarlaUE4.sh'
        if not carla_exe.exists():
            return False

        # Environment variables for GPU offscreen rendering
        env = os.environ.copy()
        env['XDG_RUNTIME_DIR'] = str(self._runtime_dir())
        env['SDL_AUDIODRIVER'] = 'dummy'
        env['CUDA_VISIBLE_DEVICES'] = str(self.gpu_id)
        env['VK_ICD_FILENAMES'] = str(self.carla_root / 'nvidia_egl_icd.json')

        # Create runtime directory
        Path(env['XDG_RUNTIME_DIR']).mkdir(parents=True, exist_ok=True)

        cmd = [
            str(carla_exe),
            '-RenderOffScreen',
            f'-carla-rpc-port={self.port}',
        ]

        try:
            self.process = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid
            )
            self.start_time = time.time()

            # Wait for CARLA to be ready (longer wait for stability)
            time.sleep(20)
            if not self.is_running():
                return False

            # Wait for CARLA to actually accept connections
            # Try to connect multiple times before giving up
            for attempt in range(30):
                time.sleep(2)
                if not self.is_running():
                    return False
                try:
                    import carla
                    client = carla.Client('localhost', self.port)
                    client.set_timeout(5.0)
                    client.get_server_version()
                    print(f"[CarlaProcessManager] CARLA ready after {20 + (attempt+1)*2}s")
                    return True
                except Exception:
                    continue

            print("[CarlaProcessManager] CARLA started but not responding to connections")
            return False
        except Exception as e:
            print(f"Failed to start CARLA: {e}")
            return False

    def stop(self):
        """Stop CARLA server."""
        if self.process:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.wait(timeout=10)
            except:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                except:
                    pass
            self.process = None

    def is_running(self) -> bool:
        """Check if CARLA is still running."""
        if self.process is None:
            return False
        return self.process.poll() is None

    def get_uptime(self) -> float:
        """Get CARLA uptime in seconds."""
        if self.start_time is None:
            return 0
        return time.time() - self.start_time

    def _kill_existing(self):
        """Kill only lingering CARLA processes bound to this trainer's RPC port."""
        try:
            pattern = f'CarlaUE4-Linux-Shipping.*carla-rpc-port={self.port}'
            result = subprocess.run(
                ['pgrep', '-f', pattern],
                capture_output=True,
                text=True,
            )
            if result.returncode not in (0, 1):
                return
            pids = [int(pid) for pid in result.stdout.split() if pid.strip()]
            for pid in pids:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except Exception:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except Exception:
                        pass
            time.sleep(2)
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description='Teacher-distillation VAD-SAC experiment with auto-restart')

    # Mode
    parser.add_argument('--quick', action='store_true', help='Quick test mode')
    parser.add_argument('--resume-from', default='', help='Resume from checkpoint')
    parser.add_argument(
        '--allow-incompatible-resume',
        action='store_true',
        help=(
            'On training-signature mismatch, clear old replay/checkpoints but keep agent '
            'weights and step counters from the provided checkpoint'
        ),
    )

    # Environment
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', default=_TEACHER_DEFAULT_PORT, type=int)
    parser.add_argument('--traffic-manager-port', default=_TEACHER_DEFAULT_TM_PORT, type=int)
    parser.add_argument('--gpu-id', default=0, type=int, help='GPU ID for CARLA')

    # Training
    parser.add_argument('--max-train-steps', default=1000000, type=int)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--eval-every', default=5000, type=int)
    parser.add_argument('--learning-starts', default=None, type=int)
    parser.add_argument('--exploration-steps', default=None, type=int)
    parser.add_argument('--train-every-n-steps', default=None, type=int)
    parser.add_argument('--gradient-steps', default=None, type=int)
    parser.add_argument('--eval-fixed-route', default='')
    parser.add_argument('--save-bev-steps', default=5000, type=int)
    parser.add_argument('--save-bev-dir', default=_TEACHER_DEFAULT_BEV_DIR)

    # Stability settings
    parser.add_argument('--max-crashes', default=100, type=int)
    parser.add_argument('--exclude-towns', default='')
    parser.add_argument('--crash-cooldown', default=30, type=int)

    # VAD-specific
    parser.add_argument('--num-modes', default=4096, type=int)
    parser.add_argument('--vad-checkpoint', default='/home/tmp2/vad_b2d_base.pth')
    parser.add_argument('--checkpoint-dir', default=_TEACHER_DEFAULTS.checkpoint_dir)
    parser.add_argument('--replay-mmap-dir', default=_TEACHER_DEFAULTS.replay_mmap_dir)
    parser.add_argument('--log-dir', default=_TEACHER_DEFAULTS.log_dir)

    parser.add_argument('--paired-traj-bank-path', default=_TEACHER_DEFAULTS.paired_traj_bank_path)
    parser.add_argument('--teacher-project-root', default=_TEACHER_DEFAULTS.teacher_project_root)
    parser.add_argument('--teacher-config-path', default=_TEACHER_DEFAULTS.teacher_config_path)
    parser.add_argument('--teacher-checkpoint-path', default=_TEACHER_DEFAULTS.teacher_checkpoint_path)
    parser.add_argument('--teacher-enabled', action='store_true', default=True)
    parser.add_argument('--teacher-disabled', action='store_false', dest='teacher_enabled')
    parser.add_argument('--teacher-topk', default=8, type=int)
    parser.add_argument('--teacher-temperature', default=0.35, type=float)
    parser.add_argument('--teacher-distill-weight', default=1.0, type=float)
    parser.add_argument('--teacher-distill-decay-steps', default=250000, type=int)
    parser.add_argument('--teacher-rollout-mix-init', default=0.20, type=float)
    parser.add_argument('--teacher-rollout-mix-final', default=0.0, type=float)
    parser.add_argument('--teacher-rollout-mix-decay-steps', default=150000, type=int)
    parser.add_argument('--teacher-match-abs-threshold', default=_TEACHER_DEFAULTS.teacher_match_abs_threshold, type=float)
    parser.add_argument('--teacher-match-w-temp', default=1.0, type=float)
    parser.add_argument('--teacher-match-w-spat', default=1.0, type=float)
    parser.add_argument('--teacher-match-w-end', default=0.5, type=float)
    parser.add_argument('--teacher-temp-abs-threshold', default=_TEACHER_DEFAULTS.teacher_temp_abs_threshold, type=float)
    parser.add_argument('--teacher-spat-abs-threshold', default=_TEACHER_DEFAULTS.teacher_spat_abs_threshold, type=float)
    parser.add_argument('--teacher-temp-confidence-tau', default=_TEACHER_DEFAULTS.teacher_temp_confidence_tau, type=float)
    parser.add_argument('--teacher-spat-confidence-tau', default=_TEACHER_DEFAULTS.teacher_spat_confidence_tau, type=float)
    parser.add_argument('--teacher-distill-temp-weight', default=_TEACHER_DEFAULTS.teacher_distill_temp_weight, type=float)
    parser.add_argument('--teacher-distill-spat-weight', default=_TEACHER_DEFAULTS.teacher_distill_spat_weight, type=float)
    parser.add_argument('--teacher-spat-to-temp-alpha', default=_TEACHER_DEFAULTS.teacher_spat_to_temp_alpha, type=float)
    parser.add_argument('--teacher-spat-reg-weight', default=_TEACHER_DEFAULTS.teacher_spat_reg_weight, type=float)
    parser.add_argument('--teacher-spat-reg-end-weight', default=_TEACHER_DEFAULTS.teacher_spat_reg_end_weight, type=float)
    parser.add_argument('--teacher-spat-reg-shape-weight', default=_TEACHER_DEFAULTS.teacher_spat_reg_shape_weight, type=float)
    parser.add_argument('--aux-group-weight', default=0.20, type=float)
    parser.add_argument('--aux-speed-weight', default=0.10, type=float)
    parser.add_argument('--aux-progress-weight', default=0.10, type=float)

    return parser.parse_args()


def make_env_config(args, traffic_manager_port: int = None) -> RLEnvConfig:
    """Create environment configuration."""
    # Use dynamic port if not specified (to avoid bind errors on CARLA restart)
    if traffic_manager_port is None:
        traffic_manager_port = args.traffic_manager_port

    simulation = SimulationConfig(
        host=args.host,
        port=args.port,
        traffic_manager_port=traffic_manager_port,
        timeout=600.0,
        launch_server=False,
        carla_root=os.environ.get('CARLA_ROOT', ''),
    )

    observation = ObservationConfig(image_width=1600, image_height=900)
    reward = RewardConfig()
    step_manager = StepManagerConfig(timeout=600.0, max_tick_count=4000)

    return RLEnvConfig(
        routes=os.path.join(os.path.dirname(__file__), 'leaderboard', 'data', 'bench2drive220.xml'),
        simulation=simulation,
        observation=observation,
        reward=reward,
        step_manager=step_manager,
        max_episode_steps=4000,
        random_routes=True,
    )


def make_vad_config(args) -> VADSACConfig:
    """Create teacher-distillation VAD-SAC configuration."""
    global _TRAJ_CANDIDATES_PATH
    config = VADSACConfig()

    if args.quick:
        config.max_train_steps = 1000000
        config.learning_starts = 5000
        config.exploration_steps = 15000
        config.eval_every = 50000
        config.train_every_n_steps = 100
        config.gradient_steps = 50
    else:
        config.max_train_steps = args.max_train_steps
        config.eval_every = args.eval_every

    if args.learning_starts is not None:
        config.learning_starts = int(args.learning_starts)
    if args.exploration_steps is not None:
        config.exploration_steps = int(args.exploration_steps)
    if args.train_every_n_steps is not None:
        config.train_every_n_steps = int(args.train_every_n_steps)
    if args.gradient_steps is not None:
        config.gradient_steps = int(args.gradient_steps)

    config.batch_size = args.batch_size
    config.num_modes = args.num_modes
    config.num_modes_eval = args.num_modes
    config.vad_checkpoint_path = args.vad_checkpoint
    config.checkpoint_dir = args.checkpoint_dir
    config.replay_mmap_dir = args.replay_mmap_dir
    config.log_dir = args.log_dir
    config.paired_traj_bank_path = args.paired_traj_bank_path
    config.teacher_project_root = args.teacher_project_root
    config.teacher_config_path = args.teacher_config_path
    config.teacher_checkpoint_path = args.teacher_checkpoint_path
    config.teacher_enabled = bool(args.teacher_enabled)
    config.teacher_topk = int(args.teacher_topk)
    config.teacher_temperature = float(args.teacher_temperature)
    config.teacher_distill_weight = float(args.teacher_distill_weight)
    config.teacher_distill_decay_steps = int(args.teacher_distill_decay_steps)
    config.teacher_rollout_mix_init = float(args.teacher_rollout_mix_init)
    config.teacher_rollout_mix_final = float(args.teacher_rollout_mix_final)
    config.teacher_rollout_mix_decay_steps = int(args.teacher_rollout_mix_decay_steps)
    config.teacher_match_abs_threshold = float(args.teacher_match_abs_threshold)
    config.teacher_match_w_temp = float(args.teacher_match_w_temp)
    config.teacher_match_w_spat = float(args.teacher_match_w_spat)
    config.teacher_match_w_end = float(args.teacher_match_w_end)
    config.teacher_temp_abs_threshold = float(args.teacher_temp_abs_threshold)
    config.teacher_spat_abs_threshold = float(args.teacher_spat_abs_threshold)
    config.teacher_temp_confidence_tau = float(args.teacher_temp_confidence_tau)
    config.teacher_spat_confidence_tau = float(args.teacher_spat_confidence_tau)
    config.teacher_distill_temp_weight = float(args.teacher_distill_temp_weight)
    config.teacher_distill_spat_weight = float(args.teacher_distill_spat_weight)
    config.teacher_spat_to_temp_alpha = float(args.teacher_spat_to_temp_alpha)
    config.teacher_spat_reg_weight = float(args.teacher_spat_reg_weight)
    config.teacher_spat_reg_end_weight = float(args.teacher_spat_reg_end_weight)
    config.teacher_spat_reg_shape_weight = float(args.teacher_spat_reg_shape_weight)
    config.aux_group_weight = float(args.aux_group_weight)
    config.aux_speed_weight = float(args.aux_speed_weight)
    config.aux_progress_weight = float(args.aux_progress_weight)

    _TRAJ_CANDIDATES_PATH = Path(config.paired_traj_bank_path)

    return config


def filter_routes_by_town(route_configs, excluded_towns):
    """Filter out routes in excluded towns."""
    filtered = []
    for config in route_configs:
        if config['town'] not in excluded_towns:
            filtered.append(config)
    return filtered


def resolve_fixed_eval_route(route_configs, route_selector: str):
    """Resolve a single fixed eval route by index, route id, or route name."""
    if not route_configs:
        return None

    if not route_selector:
        return route_configs[0]

    route_selector = str(route_selector).strip()
    if route_selector.isdigit():
        route_index = int(route_selector)
        if 0 <= route_index < len(route_configs):
            return route_configs[route_index]

    for route_config in route_configs:
        if route_selector in {
            str(route_config.get('id', '')),
            str(route_config.get('name', '')),
        }:
            return route_config

    raise ValueError(f'Unknown eval route selector: {route_selector}')


def prime_teacher_after_reset(env, agent, logger: Optional[StableLogger] = None) -> None:
    teacher = getattr(agent, 'teacher', None)
    if teacher is None or not getattr(teacher, 'enabled', False):
        return
    warmup_observations = None
    if hasattr(env, 'get_reset_warmup_observations'):
        warmup_observations = env.get_reset_warmup_observations()
    elif hasattr(env, 'get_reset_warmup_observation'):
        warmup_observation = env.get_reset_warmup_observation()
        warmup_observations = [] if warmup_observation is None else [warmup_observation]
    if not warmup_observations:
        return
    for warmup_observation in warmup_observations:
        prediction = teacher.prime(warmup_observation)
        if logger is not None and not prediction.valid and prediction.error not in {'no_observation', ''}:
            logger.log(f'[Teacher Warmup] non-fatal prime failure: {prediction.error}', level='WARNING')


def run_fixed_route_evaluation(env, agent, pid_controller, route_config, total_step: int, logger: StableLogger, bev_saver: BEVDebugSaver):
    """Run one deterministic evaluation episode on a single fixed route."""
    original_route_configs = env.route_configs
    original_route_switch_interval = env.route_switch_interval

    try:
        env.route_configs = [route_config]
        env.set_route_switch_interval(1)
        env.current_route_idx = 0
        env._current_route_config = None
        env.episodes_on_current_route = 0
        agent.reset_temporal_state()
        pid_controller.reset()

        observation, info = env.reset(force_new_route=True)
        episode_return = 0.0
        episode_length = 0
        reward_component_totals = init_reward_component_totals()
        current_pose = extract_pose(info)
        current_prev_pid_summary = None
        current_prev_pid_mask = 0.0
        current_feature_cache = agent.extract_feature_cache(observation)

        while True:
            current_observation = observation
            observation['scene_token'] = observation.get(
                'scene_token',
                info.get('scene_token', info.get('route_name', 'scene_eval'))
            )
            trajectory = agent.act_from_feature_cache(
                current_observation,
                current_feature_cache,
                deterministic=True,
                prev_pid_summary=current_prev_pid_summary,
                prev_pid_mask=current_prev_pid_mask,
            )

            speed = info.get('speed', 0.0)
            trajectory = np.clip(trajectory, -30.0, 30.0)
            target = trajectory[1] if len(trajectory) > 1 else trajectory[0]
            target = np.clip(target, -30.0, 30.0)

            steer, throttle, brake, pid_metadata = pid_controller.control_pid(trajectory, np.array(speed), target)
            action = np.array([steer, -float(brake) if brake else throttle], dtype=np.float32)
            current_pid_summary = pack_pid_summary(action, pid_metadata)

            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            episode_length += 1
            accumulate_reward_components(reward_component_totals, info)
            route_trajectory = world_route_to_local_trajectory(
                env.route_waypoints[env.current_waypoint_idx:],
                current_pose,
            )
            bev_saver.save_eval(
                total_step,
                episode_length,
                current_observation,
                trajectory,
                action,
                reward,
                info,
                route_trajectory=route_trajectory,
            )
            current_pose = extract_pose(info)

            if terminated or truncated:
                break
            current_prev_pid_summary = current_pid_summary
            current_prev_pid_mask = 1.0
            current_feature_cache = agent.extract_feature_cache(observation)

        logger.log(
            f'[Eval Step {total_step}] route={info.get("route_name")} '
            f'return={episode_return:.3f} length={episode_length} '
            f'termination={info.get("termination", info.get("termination_reasons"))} '
            f'truncation={info.get("truncation_reason")}'
        )
        logger.log(
            f'[Eval Step {total_step} Reward Parts] '
            f'{format_reward_component_totals(reward_component_totals, reward_total=episode_return, route_progress=info.get("route_progress", 0.0))}'
        )
    finally:
        env.route_configs = original_route_configs
        env.set_route_switch_interval(original_route_switch_interval)
        env.current_route_idx = 0
        env._current_route_config = None
        env.episodes_on_current_route = 0
        agent.reset_temporal_state()

    return env.reset(force_new_route=True)


def build_training_checkpoint(agent, replay, total_step: int, total_episode: int, training_signature: str):
    """Collect all state needed for a resume-capable training checkpoint."""
    return {
        'checkpoint_version': 2,
        'training_signature': training_signature,
        'step': int(total_step),
        'episode': int(total_episode),
        'agent': agent.state_dict(),
        'replay_size': len(replay),
        'replay_state': replay.state_dict(),
        'saved_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
    }


def hash_file(path: str) -> str:
    """Stable SHA256 hash for a file path, or empty string when missing."""
    if not path or not os.path.exists(path):
        return ''

    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_base_training_signature(env_config, vad_config, excluded_towns) -> str:
    """Fingerprint shared replay/checkpoint semantics for the teacher trainer."""
    project_root = Path(__file__).parent
    pid_controller_path = Path('/home/tmp2/Bench2DriveZoo/team_code/pid_controller.py')
    traj_candidates_path = _TRAJ_CANDIDATES_PATH
    vad_checkpoint_path = Path(vad_config.vad_checkpoint_path)
    vad_config_path = Path(vad_config.vad_config_path)
    semantic_files = [
        project_root / 'leaderboard' / 'rl' / 'reward.py',
        project_root / 'leaderboard' / 'rl' / 'env.py',
        project_root / 'leaderboard' / 'rl' / 'env_teacher_experiment.py',
        project_root / 'leaderboard' / 'rl' / 'obs_builder.py',
        project_root / 'leaderboard' / 'rl' / 'replay.py',
        project_root / 'leaderboard' / 'rl' / 'replay_teacher_experiment.py',
        project_root / 'leaderboard' / 'rl' / 'step_manager.py',
        project_root / 'leaderboard' / 'rl' / 'vad_sac_agent_v2.py',
        project_root / 'leaderboard' / 'rl' / 'vad_sac_agent_teacher_experiment.py',
        project_root / 'leaderboard' / 'rl' / 'route_scenario_teacher_experiment.py',
        project_root / 'stable_train_vad_sac_teacher_experiment.py',
        pid_controller_path,
        vad_config_path,
    ]

    def _semantic_file_key(path: Path) -> str:
        try:
            return str(path.relative_to(project_root))
        except ValueError:
            return str(path)

    payload = {
        'routes_path': os.path.abspath(env_config.routes),
        'routes_sha256': hash_file(env_config.routes),
        'excluded_towns': sorted(excluded_towns),
        'observation_config': asdict(env_config.observation),
        'reward_config': asdict(env_config.reward),
        'step_manager_config': asdict(env_config.step_manager),
        'env_max_episode_steps': env_config.max_episode_steps,
        'vad_config': asdict(vad_config),
        'route_switch_interval': 5,
        'traj_candidates_path': str(traj_candidates_path),
        'traj_candidates_sha256': hash_file(str(traj_candidates_path)),
        'vad_checkpoint_path': str(vad_checkpoint_path),
        'vad_checkpoint_sha256': hash_file(str(vad_checkpoint_path)),
        'vad_config_path': str(vad_config_path),
        'vad_config_sha256': hash_file(str(vad_config_path)),
        'semantic_file_hashes': {
            _semantic_file_key(path): hash_file(str(path))
            for path in semantic_files
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


def compute_training_signature(env_config, vad_config, excluded_towns) -> str:
    """Fingerprint teacher-specific replay/checkpoint semantics that must match on resume."""
    project_root = Path(__file__).parent
    payload = {
        'base_signature': _compute_base_training_signature(env_config, vad_config, excluded_towns),
        'paired_traj_bank_path': vad_config.paired_traj_bank_path,
        'paired_traj_bank_sha256': hash_file(vad_config.paired_traj_bank_path),
        'teacher_project_root': vad_config.teacher_project_root,
        'teacher_config_path': vad_config.teacher_config_path,
        'teacher_config_sha256': hash_file(vad_config.teacher_config_path),
        'teacher_checkpoint_path': vad_config.teacher_checkpoint_path,
        'teacher_checkpoint_sha256': hash_file(vad_config.teacher_checkpoint_path),
        'teacher_settings': {
            'teacher_enabled': vad_config.teacher_enabled,
            'teacher_topk': vad_config.teacher_topk,
            'teacher_temperature': vad_config.teacher_temperature,
            'teacher_distill_weight': vad_config.teacher_distill_weight,
            'teacher_distill_decay_steps': vad_config.teacher_distill_decay_steps,
            'teacher_rollout_mix_init': vad_config.teacher_rollout_mix_init,
            'teacher_rollout_mix_final': vad_config.teacher_rollout_mix_final,
            'teacher_rollout_mix_decay_steps': vad_config.teacher_rollout_mix_decay_steps,
            'teacher_match_abs_threshold': vad_config.teacher_match_abs_threshold,
            'teacher_match_w_temp': vad_config.teacher_match_w_temp,
            'teacher_match_w_spat': vad_config.teacher_match_w_spat,
            'teacher_match_w_end': vad_config.teacher_match_w_end,
            'teacher_temp_abs_threshold': vad_config.teacher_temp_abs_threshold,
            'teacher_spat_abs_threshold': vad_config.teacher_spat_abs_threshold,
            'teacher_temp_confidence_tau': vad_config.teacher_temp_confidence_tau,
            'teacher_spat_confidence_tau': vad_config.teacher_spat_confidence_tau,
            'teacher_distill_temp_weight': vad_config.teacher_distill_temp_weight,
            'teacher_distill_spat_weight': vad_config.teacher_distill_spat_weight,
            'teacher_spat_to_temp_alpha': vad_config.teacher_spat_to_temp_alpha,
            'teacher_spat_reg_weight': vad_config.teacher_spat_reg_weight,
            'teacher_spat_reg_end_weight': vad_config.teacher_spat_reg_end_weight,
            'teacher_spat_reg_shape_weight': vad_config.teacher_spat_reg_shape_weight,
            'aux_group_weight': vad_config.aux_group_weight,
            'aux_speed_weight': vad_config.aux_speed_weight,
            'aux_progress_weight': vad_config.aux_progress_weight,
        },
        'teacher_experiment_files': {
            'trainer': hash_file(str(Path(__file__))),
            'config': hash_file(str(project_root / 'leaderboard' / 'rl' / 'vad_sac_config_teacher_experiment.py')),
            'bank': hash_file(str(project_root / 'leaderboard' / 'rl' / 'paired_traj_bank_experiment.py')),
            'teacher_wrapper': hash_file(str(project_root / 'leaderboard' / 'rl' / 'hipad_teacher_wrapper_experiment.py')),
            'replay': hash_file(str(project_root / 'leaderboard' / 'rl' / 'replay_teacher_experiment.py')),
            'agent': hash_file(str(project_root / 'leaderboard' / 'rl' / 'vad_sac_agent_teacher_experiment.py')),
            'route_scenario': hash_file(str(project_root / 'leaderboard' / 'rl' / 'route_scenario_teacher_experiment.py')),
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode('utf-8')
    ).hexdigest()


def clear_incompatible_training_state(checkpoint_dir: Path, replay_mmap_dir: str, logger: StableLogger, reason: str) -> None:
    """Archive old replay/checkpoint state when semantics no longer match."""
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    logger.log(f'Clearing incompatible training state: {reason}', level='WARNING')

    replay_path = Path(replay_mmap_dir)
    if replay_path.exists():
        replay_archive = replay_path.parent / f'{replay_path.name}__incompatible_{timestamp}'
        shutil.move(str(replay_path), str(replay_archive))
        logger.log(f'Archived incompatible replay state to {replay_archive}', level='WARNING')
    replay_path.mkdir(parents=True, exist_ok=True)

    if checkpoint_dir.exists():
        checkpoint_archive = checkpoint_dir.parent / f'{checkpoint_dir.name}__incompatible_{timestamp}'
        shutil.move(str(checkpoint_dir), str(checkpoint_archive))
        logger.log(f'Archived incompatible checkpoints to {checkpoint_archive}', level='WARNING')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)


def load_replay_state_metadata(buffer_state_path: Path):
    """Read serialized replay bookkeeping metadata without opening the memmaps."""
    if not buffer_state_path.exists():
        return None
    try:
        return np.load(buffer_state_path, allow_pickle=True).item()
    except Exception:
        return None


def save_training_checkpoint(
    agent,
    replay,
    total_step: int,
    total_episode: int,
    checkpoint_path: Path,
    latest_path: Path,
    buffer_state_path: Path,
    logger: StableLogger,
    training_signature: str,
    label: str = 'Checkpoint',
):
    """Save a checkpoint plus replay bookkeeping for reliable resume."""
    checkpoint = build_training_checkpoint(agent, replay, total_step, total_episode, training_signature)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, checkpoint_path)
    if latest_path != checkpoint_path:
        torch.save(checkpoint, latest_path)
    replay.save_state(str(buffer_state_path))

    logger.log(f'{label} saved: {checkpoint_path}')
    return checkpoint


def restore_replay_state(
    replay: ReplayBuffer,
    buffer_state_path: Path,
    checkpoint: dict,
    logger: StableLogger,
) -> bool:
    """Restore replay bookkeeping from disk, with checkpoint metadata fallback."""
    if buffer_state_path.exists() and replay.load_state(str(buffer_state_path)):
        logger.log(f'Restored replay buffer with {len(replay)} samples from {buffer_state_path}')
        return True

    replay_state = checkpoint.get('replay_state') if checkpoint else None
    if replay.load_state_dict(replay_state):
        logger.log(f'Restored replay buffer with {len(replay)} samples from checkpoint metadata')
        return True

    logger.log('Replay buffer state not found or schema-mismatched; starting with empty buffer')
    return False


def train_with_restart(args, logger: StableLogger):
    """Main training loop with crash recovery."""
    carla_manager = CarlaProcessManager(
        carla_root='/home/tmp2/carla',
        port=args.port,
        gpu_id=args.gpu_id
    )

    # Parse excluded towns from CLI only. By default, keep the full
    # Bench2Drive 220-route set available for random sampling.
    excluded_towns = set(args.exclude_towns.split(',')) if args.exclude_towns else set()
    logger.log(f'Excluded towns: {excluded_towns}')

    # Create configurations
    env_config = make_env_config(args)
    vad_config = make_vad_config(args)
    training_signature = compute_training_signature(env_config, vad_config, excluded_towns)

    logger.log('=' * 70)
    logger.log('Stable VAD-SAC Training with Auto-Restart')
    logger.log('=' * 70)
    logger.log(f'Settings: Max {args.max_crashes} crashes before giving up')
    logger.log(f'Settings: Crash cooldown {args.crash_cooldown}s')
    logger.log(
        f'Settings: SAC updates start at step {vad_config.learning_starts}, '
        f'rollout warmup ends at step {vad_config.exploration_steps}'
    )
    logger.log('=' * 70)

    bev_debug_dir = args.save_bev_dir or os.path.join(os.getcwd(), 'results', 'bev_debug')
    bev_saver = BEVDebugSaver(bev_debug_dir, args.save_bev_steps)
    if args.save_bev_steps > 0:
        logger.log(f'Settings: Save BEV debug for first {args.save_bev_steps} steps to {bev_debug_dir}')

    # Training state (persists across restarts)
    total_step = 0
    total_episode = 0
    start_time = time.time()
    checkpoint_dir = Path(vad_config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_checkpoint_path = checkpoint_dir / 'checkpoint_latest.pt'
    replay_mmap_dir = vad_config.replay_mmap_dir
    buffer_state_path = Path(replay_mmap_dir) / 'buffer_state.npy'
    resume_checkpoint_path = Path(args.resume_from) if args.resume_from else None
    bootstrap_resume_checkpoint = None
    if resume_checkpoint_path is not None and not resume_checkpoint_path.exists():
        logger.log(f'Resume checkpoint not found: {resume_checkpoint_path}', level='WARNING')
        resume_checkpoint_path = None

    # Load checkpoint if resuming
    if resume_checkpoint_path is not None:
        checkpoint = torch.load(resume_checkpoint_path, map_location='cpu')
        saved_signature = checkpoint.get('training_signature')
        if saved_signature != training_signature:
            mismatch_reason = (
                f'checkpoint signature mismatch (found {saved_signature}, '
                f'expected {training_signature})'
            )
            clear_incompatible_training_state(
                checkpoint_dir,
                replay_mmap_dir,
                logger,
                reason=mismatch_reason,
            )
            if args.allow_incompatible_resume:
                bootstrap_resume_checkpoint = checkpoint
                resume_checkpoint_path = latest_checkpoint_path
                total_step = int(checkpoint.get('step', 0))
                total_episode = int(checkpoint.get('episode', 0))
                logger.log(
                    'Continuing from incompatible checkpoint with agent state only; '
                    'replay/checkpoints were reset and optimizer state will not be reused. '
                    f'step={total_step}, episode={total_episode}',
                    level='WARNING',
                )
            else:
                checkpoint = None
                resume_checkpoint_path = None
                total_step = 0
                total_episode = 0
        else:
            total_step = checkpoint.get('step', 0)
            total_episode = checkpoint.get('episode', 0)
            logger.log(f'Resuming from checkpoint {resume_checkpoint_path} at step {total_step}, episode {total_episode}')

    replay_state_metadata = load_replay_state_metadata(buffer_state_path)
    if replay_state_metadata is not None and replay_state_metadata.get('training_signature') != training_signature:
        clear_incompatible_training_state(
            checkpoint_dir,
            replay_mmap_dir,
            logger,
            reason=(
                f'replay signature mismatch (found {replay_state_metadata.get("training_signature")}, '
                f'expected {training_signature})'
            ),
        )
        resume_checkpoint_path = None
        checkpoint = None
        total_step = 0
        total_episode = 0

    # Track episode count within current CARLA session
    episodes_in_session = 0
    crashes_in_session = 0
    teacher_phase_controller = TeacherPhaseController(TeacherPhaseControllerConfig())
    teacher_phase_monitor = TeacherPhaseMonitor(
        check_interval_steps=teacher_phase_controller.config.thresholds.check_interval_steps
    )

    while crashes_in_session < args.max_crashes:
        # Start CARLA
        logger.log('Starting CARLA server...')
        if not carla_manager.start():
            logger.log('Failed to start CARLA, retrying...', level='ERROR')
            time.sleep(args.crash_cooldown)
            crashes_in_session += 1
            continue

        logger.log(f'CARLA started on port {args.port}')
        episodes_in_session = 0

        env = None
        replay = None
        agent = None
        roach_reward_monitor = None
        checkpoint = None
        watchdog = None
        try:
            # Create environment with retry
            logger.log('Creating environment...')
            max_env_retries = 3
            for env_retry in range(max_env_retries):
                try:
                    env = Bench2DriveSACEnv(env_config)
                    roach_reward_monitor = RoachRewardMonitor(eval_mode=False)
                    break
                except Exception as env_e:
                    if env_retry < max_env_retries - 1:
                        logger.log(f'Environment creation failed (attempt {env_retry+1}/{max_env_retries}): {env_e}', level='WARNING')
                        time.sleep(10)
                    else:
                        raise

            # Set route switch interval: stay on same route for 5 episodes
            # Reduced from 10 to 5 to avoid spawn failures at problematic positions
            env.set_route_switch_interval(5)

            # Filter out excluded towns
            if excluded_towns:
                original_route_count = len(env.route_configs)
                env.route_configs = filter_routes_by_town(env.route_configs, excluded_towns)
                filtered_route_count = len(env.route_configs)
                logger.log(f'Routes: {filtered_route_count}/{original_route_count} (excluded {excluded_towns})')

            eval_route_config = None
            next_eval_step = None
            if vad_config.eval_every > 0:
                eval_route_config = resolve_fixed_eval_route(env.route_configs, args.eval_fixed_route)
                next_eval_step = ((total_step // vad_config.eval_every) + 1) * vad_config.eval_every
                logger.log(
                    f'Fixed-route eval: every {vad_config.eval_every} steps on '
                    f'{eval_route_config["name"]} (town={eval_route_config["town"]}, id={eval_route_config["id"]})'
                )

            # Create agent
            logger.log('Creating VAD-SAC agent...')
            agent = VADSACAgent(vad_config)
            initial_phase_decision = TeacherPhaseDecision(
                phase=teacher_phase_controller.phase,
                changed=False,
                reasons=['initial_phase'],
                overrides=teacher_phase_controller.current_overrides(),
            )
            agent.set_teacher_phase_overrides(
                phase=initial_phase_decision.phase.value,
                rollout_teacher_mix_force=initial_phase_decision.overrides.rollout_teacher_mix_force,
                distill_temp_multiplier=initial_phase_decision.overrides.distill_temp_multiplier,
                distill_spat_multiplier=initial_phase_decision.overrides.distill_spat_multiplier,
                enable_q_teacher_advantage=initial_phase_decision.overrides.enable_q_teacher_advantage,
            )
            logger.log(
                f'[TeacherPhase] phase={initial_phase_decision.phase.value} '
                f'rollout_force={initial_phase_decision.overrides.rollout_teacher_mix_force} '
                f'distill_temp_mult={initial_phase_decision.overrides.distill_temp_multiplier:.3f} '
                f'distill_spat_mult={initial_phase_decision.overrides.distill_spat_multiplier:.3f} '
                f'teacher_adv_flag={int(initial_phase_decision.overrides.enable_q_teacher_advantage)}'
            )
            if hasattr(agent, 'paired_bank'):
                paired_bank = agent.paired_bank
                log_level = 'INFO' if paired_bank.paired_explicit else 'WARNING'
                logger.log(paired_bank.describe_source(), level=log_level)
                logger.log(
                    f'Paired bank config: path={vad_config.paired_traj_bank_path} '
                    f'modes={paired_bank.size} fut_ts={paired_bank.fut_ts} '
                    f'teacher_topk={int(vad_config.teacher_topk)}',
                    level=log_level,
                )

            # Load checkpoint
            if resume_checkpoint_path is not None and resume_checkpoint_path.exists():
                checkpoint = torch.load(resume_checkpoint_path, map_location='cpu')
                agent.load_state_dict(checkpoint['agent'])
                total_step = int(checkpoint.get('step', total_step))
                total_episode = int(checkpoint.get('episode', total_episode))
                logger.log(
                    f'Loaded training state from checkpoint: '
                    f'step={total_step}, episode={total_episode}'
                )
            elif bootstrap_resume_checkpoint is not None:
                agent.load_state_dict(bootstrap_resume_checkpoint['agent'], load_optimizers=False)
                total_step = int(bootstrap_resume_checkpoint.get('step', total_step))
                total_episode = int(bootstrap_resume_checkpoint.get('episode', total_episode))
                logger.log(
                    'Loaded agent state from incompatible checkpoint after replay reset: '
                    f'step={total_step}, episode={total_episode}',
                    level='WARNING',
                )

            # Initialize
            pid_controller = PIDController()
            logger.log('Initialized PID controller')

            # Load trajectory candidates for BEV debugging. Explicit paired banks
            # should visualize the spatial branch because that is the current
            # discrete action space exposed to teacher-side selection.
            traj_candidates_path = str(_TRAJ_CANDIDATES_PATH)
            if os.path.exists(traj_candidates_path):
                loaded_candidates = np.load(traj_candidates_path, allow_pickle=True)
                if isinstance(loaded_candidates, np.lib.npyio.NpzFile):
                    if 'traj_spat' in loaded_candidates.files:
                        traj_candidates = np.asarray(loaded_candidates['traj_spat'], dtype=np.float32)
                        logger.log(
                            f'Loaded {len(traj_candidates)} spatial trajectory candidates '
                            f'from explicit paired bank {traj_candidates_path}'
                        )
                    elif 'traj_temp' in loaded_candidates.files:
                        traj_candidates = np.asarray(loaded_candidates['traj_temp'], dtype=np.float32)
                        logger.log(
                            f'Loaded {len(traj_candidates)} temporal trajectory candidates '
                            f'from explicit paired bank {traj_candidates_path}',
                            level='WARNING',
                        )
                    else:
                        traj_candidates = None
                        logger.log(
                            f'Warning: Explicit paired bank {traj_candidates_path} '
                            f'does not contain traj_spat/traj_temp arrays',
                            level='WARNING',
                        )
                    loaded_candidates.close()
                else:
                    traj_candidates = np.asarray(loaded_candidates, dtype=np.float32)
                    logger.log(f'Loaded {len(traj_candidates)} trajectory candidates')
            else:
                traj_candidates = None
                logger.log('Warning: Trajectory candidates not found')
            bev_saver.set_candidate_trajectories(traj_candidates)

            # Reset environment with retry
            max_reset_retries = 3
            for reset_retry in range(max_reset_retries):
                try:
                    observation, info = env.reset()
                    prime_teacher_after_reset(env, agent, logger)
                    if roach_reward_monitor is not None:
                        roach_reward_monitor.reset(env)
                    break
                except Exception as reset_e:
                    if reset_retry < max_reset_retries - 1:
                        logger.log(f'Environment reset failed (attempt {reset_retry+1}/{max_reset_retries}): {reset_e}', level='WARNING')
                        time.sleep(10)
                    else:
                        raise

            # Initialize feature replay buffer. The frozen VAD perception stack
            # is cached at rollout time so replay no longer stores raw images.
            replay_capacity_budget_bytes = int(vad_config.replay_max_storage_gb * (1024 ** 3))
            teacher_topk = int(getattr(vad_config, 'teacher_topk', 8))
            replay_capacity_by_budget = FeatureReplayBuffer.capacity_for_storage_budget(
                replay_capacity_budget_bytes,
                state_shape=observation['state'].shape,
                actor_base_shape=(agent.actor.ego_feat_dim,),
                critic_bev_shape=(vad_config.bev_dim,),
                trajectory_shape=(vad_config.fut_ts, 2),
                teacher_topk=teacher_topk,
            )
            replay_capacity = min(vad_config.replay_capacity, replay_capacity_by_budget)
            replay_estimated_gb = FeatureReplayBuffer.estimate_storage_bytes(
                replay_capacity,
                state_shape=observation['state'].shape,
                actor_base_shape=(agent.actor.ego_feat_dim,),
                critic_bev_shape=(vad_config.bev_dim,),
                trajectory_shape=(vad_config.fut_ts, 2),
                teacher_topk=teacher_topk,
            ) / (1024 ** 3)
            logger.log(
                f'Creating feature replay buffer (capacity={replay_capacity}, '
                f'budget={vad_config.replay_max_storage_gb:.1f} GB, '
                f'estimated={replay_estimated_gb:.2f} GB, '
                f'teacher_topk={teacher_topk})...'
            )
            replay = FeatureReplayBuffer(
                replay_capacity,
                state_shape=observation['state'].shape,
                actor_base_shape=(agent.actor.ego_feat_dim,),
                critic_bev_shape=(vad_config.bev_dim,),
                trajectory_shape=(vad_config.fut_ts, 2),
                teacher_topk=teacher_topk,
                mmap_dir=replay_mmap_dir,
            )
            replay.training_signature = training_signature
            restored_replay = False
            if checkpoint is not None:
                restored_replay = restore_replay_state(replay, buffer_state_path, checkpoint, logger)
                checkpoint_replay_size = checkpoint.get('replay_size', len(replay))
                logger.log(f'Checkpoint replay size: {checkpoint_replay_size}')
                if not restored_replay:
                    total_step = 0
                    total_episode = 0
            if not restored_replay and checkpoint is None:
                logger.log('Replay buffer state not found or schema-mismatched; starting with empty buffer')

            current_prev_pid_summary = None
            current_prev_pid_mask = 0.0
            episode_reward = 0.0
            episode_length = 0
            episode_reward_components = init_reward_component_totals()
            episode_roach_reward_components = init_roach_reward_component_totals()
            current_pose = extract_pose(info)
            pose_history = [] if current_pose is None else [current_pose]
            current_feature_cache = agent.extract_feature_cache(observation)
            agent.begin_rollout_episode(observation, total_step=total_step, episode_index=total_episode + 1)
            current_rollout_source = agent.current_rollout_source_label()
            logger.log(
                f'[Episode {total_episode + 1} Rollout Source] '
                f'{current_rollout_source} warmup={int(total_step < vad_config.exploration_steps)}'
            )
            watchdog = WallclockHeartbeat(logger, interval_seconds=60.0)
            watchdog.update(
                phase='startup_complete',
                total_step=total_step,
                total_episode=total_episode,
                episode_length=episode_length,
                episode_reward=episode_reward,
                route_name=info.get('route_name', ''),
                replay_size=len(replay),
                sensor_frame_exact=info.get('sensor_frame_exact'),
                replay_transition_skipped=info.get('replay_transition_skipped'),
            )
            watchdog.start()

            logger.log('Starting training loop...')

            # Training loop
            while True:
                current_observation = observation
                current_info = info
                if watchdog is not None:
                    watchdog.update(
                        phase='policy_sample',
                        total_step=total_step,
                        total_episode=total_episode,
                        episode_length=episode_length,
                        episode_reward=episode_reward,
                        route_name=current_info.get('route_name', ''),
                        replay_size=len(replay),
                        sensor_frame_exact=current_info.get('sensor_frame_exact'),
                        replay_transition_skipped=current_info.get('replay_transition_skipped'),
                    )

                # Note: CARLA will only be restarted if it actually crashes
                # The old forced restart every N episodes has been removed as requested
                # This allows training to run continuously as long as CARLA is stable

                # Sample actions directly from the actor distribution during rollout,
                # matching SAC's usual "policy.sample()" interaction pattern.
                current_observation['scene_token'] = current_observation.get(
                    'scene_token',
                    current_info.get('scene_token', current_info.get('route_name', 'scene_0'))
                )
                trajectory = agent.act_from_feature_cache(
                    current_observation,
                    current_feature_cache,
                    deterministic=False,
                    prev_pid_summary=current_prev_pid_summary,
                    prev_pid_mask=current_prev_pid_mask,
                )
                teacher_annotation_snapshot = agent.peek_pending_teacher_annotation()

                # Convert trajectory to control
                speed = current_info.get('speed', 0.0)
                trajectory = np.clip(trajectory, -30.0, 30.0)
                target = trajectory[1] if len(trajectory) > 1 else trajectory[0]
                target = np.clip(target, -30.0, 30.0)

                if str(teacher_annotation_snapshot.get('rollout_source', '')).startswith('teacher'):
                    bev_saver.append_teacher_rollout_plan(
                        total_step + 1,
                        current_observation,
                        current_info,
                        teacher_annotation_snapshot,
                        trajectory,
                    )

                steer, throttle, brake, pid_metadata = pid_controller.control_pid(trajectory, np.array(speed), target)
                action = np.array([steer, -float(brake) if brake else throttle], dtype=np.float32)
                current_pid_summary = pack_pid_summary(action, pid_metadata)

                # Environment step
                if watchdog is not None:
                    watchdog.update(phase='env_step')
                next_observation, reward, terminated, truncated, next_info = env.step(action)
                if roach_reward_monitor is not None:
                    next_info.update(roach_reward_monitor.compute(next_info))
                done = terminated or truncated
                transition_terminal = bool(terminated)
                executed_trajectory = world_history_to_local_trajectory(pose_history, current_pose)

                transition_record = {
                    'observation': {
                        'state': np.asarray(current_observation['state'], dtype=np.float32).copy(),
                        'target_point': np.asarray(
                            current_observation.get('target_point', np.zeros(2, dtype=np.float32)),
                            dtype=np.float32,
                        ).copy(),
                        'command': int(current_observation.get('command', 3)),
                    },
                    'actor_base_features': np.asarray(current_feature_cache['actor_base_features'], dtype=np.float32).copy(),
                    'critic_bev_features': np.asarray(current_feature_cache['critic_bev_pooled'], dtype=np.float32).copy(),
                    'trajectory': np.asarray(trajectory, dtype=np.float32).copy(),
                    'pid_summary': current_pid_summary.copy(),
                    'prev_pid_summary': None if current_prev_pid_summary is None else current_prev_pid_summary.copy(),
                    'reward': float(reward),
                    'next_observation': {
                        'state': np.asarray(next_observation['state'], dtype=np.float32).copy(),
                        'target_point': np.asarray(
                            next_observation.get('target_point', np.zeros(2, dtype=np.float32)),
                            dtype=np.float32,
                        ).copy(),
                        'command': int(next_observation.get('command', 3)),
                    },
                }

                if transition_terminal:
                    next_actor_base_features = np.zeros_like(
                        transition_record['actor_base_features'],
                        dtype=np.float32,
                    )
                    next_critic_bev_features = np.zeros((vad_config.bev_dim,), dtype=np.float32)
                    terminal_mask = True
                    next_feature_cache = None
                else:
                    if watchdog is not None:
                        watchdog.update(phase='next_feature_cache')
                    next_feature_cache = agent.extract_feature_cache(next_observation)
                    next_actor_base_features = np.asarray(
                        next_feature_cache['actor_base_features'],
                        dtype=np.float32,
                    ).copy()
                    next_critic_bev_features = np.asarray(
                        next_feature_cache['critic_bev_pooled'],
                        dtype=np.float32,
                    ).copy()
                    terminal_mask = False

                current_sensor_frame_exact = bool(current_info.get('sensor_frame_exact', True))
                next_sensor_frame_exact = bool(next_info.get('sensor_frame_exact', True))
                invalid_terminal_reasons = {'wrong_world', 'timeout'}
                replay_skip_reason = None
                if transition_terminal and next_info.get('termination') in invalid_terminal_reasons:
                    replay_skip_reason = f'invalid_terminal:{next_info.get("termination")}'
                elif not current_sensor_frame_exact or not next_sensor_frame_exact:
                    replay_skip_reason = 'sensor_packet_mismatch'
                should_store_transition = replay_skip_reason is None
                next_info['replay_transition_stored'] = bool(should_store_transition)
                next_info['replay_transition_skipped'] = bool(not should_store_transition)
                next_info['replay_skip_reason'] = replay_skip_reason
                next_info['current_sensor_frame_exact'] = current_sensor_frame_exact
                next_info['next_sensor_frame_exact'] = next_sensor_frame_exact

                if should_store_transition:
                    if watchdog is not None:
                        watchdog.update(phase='replay_write')
                    commit_feature_transition(
                        replay,
                        transition_record,
                        next_actor_base_features,
                        next_critic_bev_features,
                        terminal_mask=terminal_mask,
                    )
                elif total_step % 100 == 0:
                    logger.log(
                        f'[Replay Skip] step={total_step + 1} '
                        f'reason={replay_skip_reason} '
                        f'current_exact={current_sensor_frame_exact} '
                        f'next_exact={next_sensor_frame_exact} '
                        f'current_frame={current_info.get("sensor_frame_used")} '
                        f'next_frame={next_info.get("sensor_frame_used")} '
                        f'requested_next={next_info.get("sensor_frame_requested")}',
                        level='WARNING',
                    )
                bev_saver.save(
                    total_episode + 1,
                    episode_length,
                    current_observation,
                    trajectory,
                    action,
                    reward,
                    next_info,
                    executed_trajectory=executed_trajectory,
                )
                observation = next_observation
                info = next_info
                if next_feature_cache is not None:
                    current_feature_cache = next_feature_cache
                current_prev_pid_summary = current_pid_summary
                current_prev_pid_mask = 1.0
                episode_reward += reward
                accumulate_reward_components(episode_reward_components, next_info)
                accumulate_roach_reward_components(episode_roach_reward_components, next_info)
                episode_length += 1
                total_step += 1
                current_pose = extract_pose(info)
                if current_pose is not None:
                    pose_history.append(current_pose)
                if watchdog is not None:
                    watchdog.update(
                        phase='post_step',
                        total_step=total_step,
                        total_episode=total_episode,
                        episode_length=episode_length,
                        episode_reward=episode_reward,
                        route_name=info.get('route_name', ''),
                        replay_size=len(replay),
                        sensor_frame_exact=info.get('sensor_frame_exact'),
                        replay_transition_skipped=info.get('replay_transition_skipped'),
                    )

                if total_step % 100 == 0:
                    logger.log(
                        f'[Heartbeat] step={total_step} episode={total_episode + 1} '
                        f'episode_return={episode_reward:.3f} episode_length={episode_length} '
                        f'rollout_source={current_rollout_source} '
                        f'route={info.get("route_name")} progress={info.get("route_progress", 0.0):.4f} '
                        f'speed={info.get("speed", 0.0):.3f} '
                        f'replay={len(replay)} '
                        f'roach={info.get("roach_reward", 0.0):.3f}'
                    )

                # Episode end
                if done:
                    total_episode += 1
                    episodes_in_session += 1
                    teacher_phase_monitor.record_episode_end(current_rollout_source, info)
                    logger.log(
                        f'[Episode {total_episode}] Step {total_step}: '
                        f'return={episode_reward:.3f} length={episode_length} '
                        f'rollout_source={current_rollout_source} '
                        f'route={info.get("route_name")} town={info.get("town")} '
                        f'route_progress={info.get("route_progress", 0.0):.4f} '
                        f'termination={info.get("termination_reasons", info.get("termination"))} '
                        f'truncation={info.get("truncation_reason")}'
                    )
                    logger.log(
                        f'[Episode {total_episode} Reward Parts] '
                        f'{format_reward_component_totals(episode_reward_components, reward_total=episode_reward, route_progress=info.get("route_progress", 0.0))}'
                    )
                    logger.log(
                        f'[Episode {total_episode} Roach Reward Parts] '
                        f'{format_roach_reward_component_totals(episode_roach_reward_components)}'
                    )

                    # Reset with retry on failure
                    try:
                        if watchdog is not None:
                            watchdog.update(phase='episode_reset')
                        if eval_route_config is not None and next_eval_step is not None and total_step >= next_eval_step:
                            observation, info = run_fixed_route_evaluation(
                                env,
                                agent,
                                pid_controller,
                                eval_route_config,
                                total_step,
                                logger,
                                bev_saver,
                            )
                            if roach_reward_monitor is not None:
                                roach_reward_monitor.reset(env)
                            while next_eval_step is not None and total_step >= next_eval_step:
                                next_eval_step += vad_config.eval_every
                        else:
                            observation, info = env.reset()
                            prime_teacher_after_reset(env, agent, logger)
                            if roach_reward_monitor is not None:
                                roach_reward_monitor.reset(env)
                    except Exception as reset_e:
                        logger.log(f'Episode reset failed: {reset_e}, saving checkpoint and ending session', level='WARNING')
                        reset_failure_checkpoint_path = checkpoint_dir / f'checkpoint_reset_failure_{total_step:08d}.pt'
                        save_training_checkpoint(
                            agent,
                            replay,
                            total_step,
                            total_episode,
                            reset_failure_checkpoint_path,
                        latest_checkpoint_path,
                        buffer_state_path,
                        logger,
                        training_signature,
                        label='Reset failure checkpoint',
                    )
                        resume_checkpoint_path = latest_checkpoint_path
                        break  # Break to outer loop for CARLA restart

                    current_prev_pid_summary = None
                    current_prev_pid_mask = 0.0
                    agent.reset_temporal_state()
                    pid_controller.reset()
                    episode_reward = 0.0
                    episode_length = 0
                    episode_reward_components = init_reward_component_totals()
                    episode_roach_reward_components = init_roach_reward_component_totals()
                    current_pose = extract_pose(info)
                    pose_history = [] if current_pose is None else [current_pose]
                    if watchdog is not None:
                        watchdog.update(phase='reset_feature_cache')
                    current_feature_cache = agent.extract_feature_cache(observation)
                    agent.begin_rollout_episode(observation, total_step=total_step, episode_index=total_episode + 1)
                    current_rollout_source = agent.current_rollout_source_label()
                    logger.log(
                        f'[Episode {total_episode + 1} Rollout Source] '
                        f'{current_rollout_source} warmup={int(total_step < vad_config.exploration_steps)}'
                    )

                # Update agent
                if len(replay) >= max(vad_config.learning_starts, vad_config.batch_size):
                    if total_step % vad_config.train_every_n_steps == 0:
                        if watchdog is not None:
                            watchdog.update(phase='agent_update')
                        metrics = None
                        skipped_batches = 0
                        for _ in range(vad_config.gradient_steps):
                            try:
                                batch = replay.sample(vad_config.batch_size, device=agent.device)
                                metrics = agent.update_from_feature_batch(batch)
                            except RuntimeError as e:
                                if "im2col_step" in str(e):
                                    skipped_batches += 1
                                    logger.log(f'Warning: Skipping batch due to im2col_step error')
                                    continue
                                raise

                        if metrics is not None:
                            teacher_phase_monitor.record_update(metrics)
                            teacher_metrics = ''
                            if 'distill_loss' in metrics:
                                teacher_metrics = (
                                    f' distill_loss={metrics["distill_loss"]:.4f} '
                                    f' distill_temp={metrics.get("distill_temp_loss", 0.0):.4f} '
                                    f' distill_spat={metrics.get("distill_spat_loss", 0.0):.4f} '
                                    f' spat_reg={metrics.get("spat_reg_loss", 0.0):.4f} '
                                    f'teacher_valid={metrics["teacher_valid_rate"]:.3f} '
                                    f' temp_valid={metrics.get("temp_valid_rate", 0.0):.3f} '
                                    f' spat_valid={metrics.get("spat_valid_rate", 0.0):.3f} '
                                    f' active_mode_ratio={metrics.get("active_mode_ratio", 0.0):.3f} '
                                    f' phase={metrics.get("teacher_phase", "unknown")} '
                                    f' teacher_adv_flag={int(metrics.get("teacher_advantage_enabled", 0.0))} '
                                    f' temp_conf={metrics.get("temp_confidence", 0.0):.3f} '
                                    f' spat_conf={metrics.get("spat_confidence", 0.0):.3f} '
                                    f' spat2temp_gate={metrics.get("spat_to_temp_gate", 0.0):.3f} '
                                    f'mix_prob={metrics["teacher_rollout_mix_prob"]:.3f} '
                                    f'distill_scale={metrics["teacher_distill_scale"]:.3f} '
                                    f'distill_temp_mult={metrics.get("teacher_distill_temp_multiplier", 1.0):.3f} '
                                    f'distill_spat_mult={metrics.get("teacher_distill_spat_multiplier", 1.0):.3f} '
                                    f'speed_aux={metrics["speed_aux_loss"]:.4f} '
                                    f'progress_aux={metrics["progress_aux_loss"]:.4f}'
                                )
                            logger.log(
                                f'[Step {total_step}] replay={len(replay)} '
                                f'q_loss={metrics.get("critic_q_loss", 0):.4f} '
                                f'v_loss={metrics.get("critic_v_loss", 0):.4f} '
                                f'actor_loss={metrics["actor_loss"]:.4f} '
                                f'alpha={metrics["alpha"]:.4f}'
                                f'{teacher_metrics}'
                            )
                            if teacher_phase_monitor.should_check(total_step):
                                phase_stats = teacher_phase_monitor.build_stats(
                                    total_step=total_step,
                                    replay_size=len(replay),
                                )
                                phase_decision = teacher_phase_controller.maybe_advance(phase_stats)
                                agent.set_teacher_phase_overrides(
                                    phase=phase_decision.phase.value,
                                    rollout_teacher_mix_force=phase_decision.overrides.rollout_teacher_mix_force,
                                    distill_temp_multiplier=phase_decision.overrides.distill_temp_multiplier,
                                    distill_spat_multiplier=phase_decision.overrides.distill_spat_multiplier,
                                    enable_q_teacher_advantage=phase_decision.overrides.enable_q_teacher_advantage,
                                )
                                reason_text = ','.join(phase_decision.reasons)
                                logger.log(
                                    f'[TeacherPhase] phase={phase_decision.phase.value} '
                                    f'changed={int(phase_decision.changed)} '
                                    f'rollout_force={phase_decision.overrides.rollout_teacher_mix_force} '
                                    f'distill_temp_mult={phase_decision.overrides.distill_temp_multiplier:.3f} '
                                    f'distill_spat_mult={phase_decision.overrides.distill_spat_multiplier:.3f} '
                                    f'teacher_adv_flag={int(phase_decision.overrides.enable_q_teacher_advantage)} '
                                    f'critic_q_loss_ema={phase_stats.critic_q_loss_ema:.4f} '
                                    f'critic_q_loss_cv={phase_stats.critic_q_loss_cv:.4f} '
                                    f'q_value_cv={phase_stats.q_value_cv:.4f} '
                                    f'actor_rollout_ratio={phase_stats.actor_rollout_ratio_recent:.3f} '
                                    f'median_route_progress={phase_stats.median_route_progress_recent:.3f} '
                                    f'collision_rate={phase_stats.collision_rate_recent:.3f} '
                                    f'stuck_rate={phase_stats.stuck_rate_recent:.3f} '
                                    f'teacher_gap_count={phase_stats.teacher_gap_sample_count} '
                                    f'median_q_gap={phase_stats.median_q_gap_high_conf:.4f} '
                                    f'positive_q_gap_rate={phase_stats.positive_q_gap_rate_high_conf:.3f} '
                                    f'reasons={reason_text}'
                                )
                        elif skipped_batches > 0:
                            logger.log(
                                f'[Step {total_step}] replay={len(replay)} '
                                f'all {skipped_batches} gradient batches skipped due to im2col_step error',
                                level='WARNING',
                            )

                # Save checkpoint
                checkpoint_saved = False
                if total_step % vad_config.checkpoint_every == 0:
                    checkpoint_path = checkpoint_dir / f'checkpoint_{total_step:08d}.pt'
                    save_training_checkpoint(
                        agent,
                        replay,
                        total_step,
                        total_episode,
                        checkpoint_path,
                        latest_checkpoint_path,
                        buffer_state_path,
                        logger,
                        training_signature,
                    )
                    resume_checkpoint_path = latest_checkpoint_path
                    checkpoint_saved = True

                # Check if training complete
                if total_step >= vad_config.max_train_steps:
                    if not checkpoint_saved:
                        final_checkpoint_path = checkpoint_dir / f'checkpoint_{total_step:08d}.pt'
                        save_training_checkpoint(
                            agent,
                            replay,
                            total_step,
                            total_episode,
                            final_checkpoint_path,
                            latest_checkpoint_path,
                            buffer_state_path,
                            logger,
                            training_signature,
                            label='Final checkpoint',
                        )
                        resume_checkpoint_path = latest_checkpoint_path
                    logger.log('Training complete!')
                    return

        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__
            traceback_text = traceback.format_exc()

            if traceback_text:
                logger.log('Unhandled exception traceback:', level='ERROR')
                for line in traceback_text.rstrip().splitlines():
                    logger.log(line, level='ERROR')

            if agent is not None and replay is not None and buffer_state_path is not None and total_step > 0:
                try:
                    crash_checkpoint_path = checkpoint_dir / f'checkpoint_crash_{total_step:08d}.pt'
                    save_training_checkpoint(
                        agent,
                        replay,
                        total_step,
                        total_episode,
                        crash_checkpoint_path,
                            latest_checkpoint_path,
                            buffer_state_path,
                            logger,
                            training_signature,
                            label='Emergency checkpoint',
                        )
                    resume_checkpoint_path = latest_checkpoint_path
                except Exception as save_e:
                    logger.log(f'Failed to save emergency checkpoint: {save_e}', level='ERROR')

            # Classify error type for better diagnostics
            is_carla_crash = any(keyword in error_msg.lower() for keyword in [
                'timeout', 'rpc', 'carla', 'simulator', 'disconnected',
                'traffic manager', 'bind error', 'connection', 'broken pipe'
            ])
            is_spawn_error = 'spawn' in error_msg.lower() or 'collision' in error_msg.lower()
            is_memory_error = 'memory' in error_msg.lower() or 'cuda' in error_msg.lower() or 'out of' in error_msg.lower()

            if is_carla_crash:
                logger.log_crash(f'CARLA crash detected ({error_type}): {error_msg}')
            elif is_spawn_error:
                logger.log_crash(f'Spawn error ({error_type}): {error_msg}')
            elif is_memory_error:
                logger.log_crash(f'Memory error ({error_type}): {error_msg}')
            else:
                logger.log_crash(f'Unexpected error ({error_type}): {error_msg}')

            crashes_in_session += 1

        finally:
            # Cleanup
            try:
                if watchdog is not None:
                    watchdog.stop()
            except Exception:
                pass
            try:
                if env is not None:
                    env.close()
            except:
                pass
            try:
                if replay is not None:
                    replay.close()
            except:
                pass
            carla_manager.stop()

        # Cooldown before restart
        if crashes_in_session < args.max_crashes:
            logger.log(f'Cooldown for {args.crash_cooldown}s before restart...')
            time.sleep(args.crash_cooldown)

    logger.log(f'Too many crashes ({crashes_in_session}), giving up.', level='ERROR')


if __name__ == '__main__':
    args = parse_args()
    logger = StableLogger(log_dir=args.log_dir)

    try:
        train_with_restart(args, logger)
    except KeyboardInterrupt:
        logger.log('Training interrupted by user', level='WARNING')
    except Exception as e:
        logger.log(f'Fatal error: {e}', level='FATAL')
        raise
