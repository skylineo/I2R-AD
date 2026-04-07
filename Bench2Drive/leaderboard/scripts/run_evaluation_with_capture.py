#!/usr/bin/env python3
"""
Run evaluation and capture VAD agent intermediate outputs
==========================================================

This script runs the standard evaluation but captures intermediate
outputs from the VAD agent for comparison with RL agent.

Usage:
    python run_evaluation_with_capture.py
"""

import os
import sys
import json
import pickle
import numpy as np
from pathlib import Path

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

# Capture directory
CAPTURE_DIR = Path('./agent_comparison/vad_agent')
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

# Global capture counter
_capture_step = 0
MAX_CAPTURE = 10  # Capture first 10 steps

def capture_step_data(agent, results, output_data_batch):
    """Capture data at each step."""
    global _capture_step

    if _capture_step >= MAX_CAPTURE:
        return

    try:
        capture = {
            'step': _capture_step,
            'can_bus': results.get('can_bus', []).tolist() if hasattr(results.get('can_bus'), 'tolist') else results.get('can_bus', []),
            'ego_fut_cmd': results.get('ego_fut_cmd', []).tolist() if hasattr(results.get('ego_fut_cmd'), 'tolist') else results.get('ego_fut_cmd', []),
            'lidar2img': results.get('lidar2img', []).tolist() if hasattr(results.get('lidar2img'), 'tolist') else results.get('lidar2img', []),
            'l2g_r_mat': results.get('l2g_r_mat', []).tolist() if hasattr(results.get('l2g_r_mat'), 'tolist') else results.get('l2g_r_mat', []),
            'l2g_t': results.get('l2g_t', []).tolist() if hasattr(results.get('l2g_t'), 'tolist') else results.get('l2g_t', []),
        }

        # Capture model outputs if available
        if output_data_batch and len(output_data_batch) > 0:
            pts_bbox = output_data_batch[0].get('pts_bbox', {})
            if 'ego_fut_preds' in pts_bbox:
                ego_fut = pts_bbox['ego_fut_preds'].cpu().numpy()
                capture['ego_fut_preds'] = ego_fut.tolist()

        # Save to file
        save_path = CAPTURE_DIR / f'step_{_capture_step:04d}.json'
        with open(save_path, 'w') as f:
            json.dump(capture, f, indent=2)

        print(f"[Capture] Step {_capture_step}: saved to {save_path}")
        _capture_step += 1

    except Exception as e:
        print(f"[Capture] Error at step {_capture_step}: {e}")


def patch_vad_agent():
    """Patch VAD agent to capture data."""
    import leaderboard.team_code.vad_b2d_agent as vad_module

    original_run_step = vad_module.VadAgent.run_step

    def patched_run_step(self, input_data):
        """Patched run_step with capture."""
        # Original logic from run_step
        tick_data = self.tick(input_data)
        results = {}
        results['lidar2img'] = []
        results['lidar2cam'] = []
        results['img'] = []

        for cam in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']:
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['img'].append(tick_data['imgs'][cam])

        results['lidar2img'] = np.stack(results['lidar2img'],axis=0)
        results['lidar2cam'] = np.stack(results['lidar2cam'],axis=0)
        raw_theta = tick_data['compass']   if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi/2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180
        results['can_bus'] = can_bus
        ego_lcf_feat = np.zeros(9)
        ego_lcf_feat[0:2] = can_bus[0:2].copy()
        ego_lcf_feat[2:4] = can_bus[10:12].copy()
        ego_lcf_feat[4] = rotation[-1]
        ego_lcf_feat[5] = 4.89238167
        ego_lcf_feat[6] = 1.83671331
        ego_lcf_feat[7] = np.sqrt(can_bus[0]**2+can_bus[1]**2)

        if len(self.prev_control_cache)<10:
            ego_lcf_feat[8] = 0
        else:
            ego_lcf_feat[8] = self.prev_control_cache[0].steer

        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        results['command'] = command
        command_onehot = np.zeros(6)
        command_onehot[command] = 1
        results['ego_fut_cmd'] = command_onehot
        theta_to_lidar = raw_theta
        command_near_xy = np.array([tick_data['command_near_xy'][0]-can_bus[0],-tick_data['command_near_xy'][1]-can_bus[1]])
        rotation_matrix = np.array([[np.cos(theta_to_lidar),-np.sin(theta_to_lidar)],[np.sin(theta_to_lidar),np.cos(theta_to_lidar)]])
        local_command_xy = rotation_matrix @ command_near_xy

        ego2world = np.eye(4)
        ego2world[0:3,0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2,3] = can_bus[0:2]
        lidar2global = ego2world @ self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3,0:3]
        results['l2g_t'] = lidar2global[0:3,3]
        stacked_imgs = np.stack(results['img'],axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape
        results = self.inference_only_pipeline(results)
        self.device="cuda"

        from mmcv.parallel.collate import collate as mm_collate_to_batch_form
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if hasattr(data[0], 'to'):
                    data[0] = data[0].to(self.device)

        output_data_batch = self.model(input_data_batch, return_loss=False, rescale=True)

        # Capture data
        capture_step_data(self, results, output_data_batch)

        all_out_truck_d1 = output_data_batch[0]['pts_bbox']['ego_fut_preds'].cpu().numpy()
        all_out_truck =  np.cumsum(all_out_truck_d1,axis=1)
        out_truck = all_out_truck[command]
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out_truck, tick_data['speed'], local_command_xy)
        if brake_traj < 0.05: brake_traj = 0.0
        if throttle_traj > brake_traj: brake_traj = 0.0

        control = type('obj', (object,), {})()
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)

        self.prev_control = control
        if len(self.prev_control_cache)==10:
            self.prev_control_cache.pop(0)
        self.prev_control_cache.append(control)

        return control

    vad_module.VadAgent.run_step = patched_run_step
    print("[Patch] VAD agent patched for data capture")


def main():
    print("=" * 60)
    print("Evaluation with Data Capture")
    print("=" * 60)
    print(f"Capture directory: {CAPTURE_DIR}")
    print(f"Will capture first {MAX_CAPTURE} steps")
    print()

    # Patch VAD agent
    patch_vad_agent()

    # Import and run evaluation
    sys.path.insert(0, str(_PROJECT_ROOT / 'leaderboard'))

    print("Starting evaluation...")
    print("(This requires CARLA to be running)")
    print()

    # Run the actual evaluation
    from leaderboard.leaderboard_evaluator import main as evaluator_main

    # Set up arguments for evaluation
    import argparse
    sys.argv = [
        'leaderboard_evaluator.py',
        '--port', '30000',
        '--traffic-manager-port', '50000',
        '--routes', str(_PROJECT_ROOT / 'leaderboard/data/bench2drive220.xml'),
        '--agent', str(_PROJECT_ROOT / 'leaderboard/team_code/vad_b2d_agent.py'),
        '--agent-config', '/home/tmp2/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py+/home/tmp2/vad_b2d_base.pth',
        '--debug', '2',
    ]

    try:
        evaluator_main()
    except Exception as e:
        print(f"Evaluation error: {e}")
        import traceback
        traceback.print_exc()

    print()
    print("=" * 60)
    print(f"Capture complete. Data saved to: {CAPTURE_DIR}")
    print(f"Captured {_capture_step} steps")
    print("=" * 60)


if __name__ == '__main__':
    main()
