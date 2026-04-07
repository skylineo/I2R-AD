#!/usr/bin/env python3
"""
Compare RL Agent and VAD Agent outputs using real data
=====================================================

This script compares:
1. Preprocessing pipeline outputs
2. VAD model perception features (BEV)
3. Trajectory predictions

Run during evaluation to capture and compare data.
"""

import os
import sys
import json
import pickle
import numpy as np
import torch
from pathlib import Path

# Add paths
_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / 'Bench2DriveZoo'))

# Import both agents
from leaderboard.team_code.vad_b2d_agent import VadAgent
from rl.vad_sac_agent_v2 import VADSACAgentV2
from rl.vad_sac_config import VADSACConfig


class OutputComparator:
    """Compare outputs from VAD agent and RL agent."""

    def __init__(self, save_dir='./comparison_outputs'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.step = 0

    def capture_vad_agent_output(self, agent: VadAgent, tick_data, output_data_batch):
        """Capture VAD agent intermediate outputs."""
        capture = {
            'step': self.step,
            'tick_data': {
                'pos': tick_data['pos'].tolist() if hasattr(tick_data['pos'], 'tolist') else tick_data['pos'],
                'speed': float(tick_data['speed']),
                'compass': float(tick_data['compass']),
                'command_near': int(tick_data['command_near']),
                'command_near_xy': tick_data['command_near_xy'].tolist() if hasattr(tick_data['command_near_xy'], 'tolist') else tick_data['command_near_xy'],
            },
            'can_bus': agent.results['can_bus'].tolist(),
            'ego_fut_cmd': agent.results['ego_fut_cmd'].tolist(),
            'lidar2img': agent.results['lidar2img'].tolist(),
            'l2g_r_mat': agent.results['l2g_r_mat'].tolist(),
            'l2g_t': agent.results['l2g_t'].tolist(),
            'ego_fut_preds': output_data_batch[0]['pts_bbox']['ego_fut_preds'].cpu().numpy().tolist(),
        }

        # Save img_metas if available
        if 'img_metas' in agent.results:
            capture['img_metas'] = agent.results['img_metas']

        return capture

    def capture_rl_agent_output(self, agent: VADSACAgentV2, observation, preprocess_output):
        """Capture RL agent intermediate outputs."""
        capture = {
            'step': self.step,
            'observation': {
                'rgb_shape': list(observation['rgb'].shape),
                'state': observation['state'].tolist(),
            },
            'preprocess_output': {
                'rgb_shape': list(preprocess_output['rgb'].shape),
                'state': preprocess_output['state'].cpu().numpy().tolist(),
            },
        }

        # Get img_metas
        if 'img_metas' in preprocess_output:
            img_metas = preprocess_output['img_metas']
            if isinstance(img_metas, list) and len(img_metas) > 0:
                img_metas = img_metas[0]
            capture['img_metas'] = {
                'can_bus': img_metas.get('can_bus', []) if isinstance(img_metas.get('can_bus'), list) else img_metas.get('can_bus', []).tolist() if hasattr(img_metas.get('can_bus', []), 'tolist') else img_metas.get('can_bus', []),
                'lidar2img': img_metas.get('lidar2img', []),
            }

        return capture

    def compare_and_save(self, vad_capture, rl_capture):
        """Compare captures and save differences."""
        comparison = {
            'step': self.step,
            'can_bus_diff': {},
            'img_metas_diff': {},
        }

        # Compare can_bus
        vad_can_bus = np.array(vad_capture['can_bus'])
        if 'img_metas' in rl_capture and 'can_bus' in rl_capture['img_metas']:
            rl_can_bus = np.array(rl_capture['img_metas']['can_bus'])
            if len(rl_can_bus) >= len(vad_can_bus):
                can_bus_diff = vad_can_bus - rl_can_bus[:len(vad_can_bus)]
                comparison['can_bus_diff'] = {
                    'max_abs_diff': float(np.max(np.abs(can_bus_diff))),
                    'mean_abs_diff': float(np.mean(np.abs(can_bus_diff))),
                    'position_diff': float(np.linalg.norm(can_bus_diff[:3])),
                    'full_diff': can_bus_diff.tolist(),
                }

        # Compare lidar2img
        vad_l2i = np.array(vad_capture['lidar2img'])
        if 'img_metas' in rl_capture and 'lidar2img' in rl_capture['img_metas']:
            rl_l2i = np.array(rl_capture['img_metas']['lidar2img'])
            if rl_l2i.shape == vad_l2i.shape:
                l2i_diff = vad_l2i - rl_l2i
                comparison['lidar2img_diff'] = {
                    'max_abs_diff': float(np.max(np.abs(l2i_diff))),
                    'mean_abs_diff': float(np.mean(np.abs(l2i_diff))),
                }
            else:
                comparison['lidar2img_diff'] = {
                    'shape_mismatch': f"VAD: {vad_l2i.shape}, RL: {rl_l2i.shape}",
                    'note': 'RL uses identity matrices, VAD uses real transforms'
                }

        # Save captures
        with open(self.save_dir / f'step_{self.step:04d}_vad.json', 'w') as f:
            json.dump(vad_capture, f, indent=2)

        with open(self.save_dir / f'step_{self.step:04d}_rl.json', 'w') as f:
            json.dump(rl_capture, f, indent=2)

        with open(self.save_dir / f'step_{self.step:04d}_comparison.json', 'w') as f:
            json.dump(comparison, f, indent=2)

        print(f"[Comparator] Step {self.step}: Saved comparison to {self.save_dir}")
        print(f"  can_bus max diff: {comparison['can_bus_diff'].get('max_abs_diff', 'N/A')}")
        print(f"  can_bus position diff: {comparison['can_bus_diff'].get('position_diff', 'N/A')}")

        self.step += 1
        return comparison


def analyze_captures(save_dir='./comparison_outputs'):
    """Analyze captured data and print summary."""
    save_dir = Path(save_dir)

    if not save_dir.exists():
        print(f"No captures found in {save_dir}")
        return

    comparison_files = sorted(save_dir.glob('*_comparison.json'))

    print(f"\n{'='*60}")
    print(f"Analysis of {len(comparison_files)} captured steps")
    print(f"{'='*60}")

    all_position_diffs = []
    all_can_bus_max_diffs = []

    for f in comparison_files:
        with open(f) as fp:
            data = json.load(fp)

        if 'can_bus_diff' in data and 'position_diff' in data['can_bus_diff']:
            all_position_diffs.append(data['can_bus_diff']['position_diff'])
            all_can_bus_max_diffs.append(data['can_bus_diff'].get('max_abs_diff', 0))

    if all_position_diffs:
        print(f"\nPosition diff statistics:")
        print(f"  Mean: {np.mean(all_position_diffs):.4f}")
        print(f"  Std: {np.std(all_position_diffs):.4f}")
        print(f"  Min: {np.min(all_position_diffs):.4f}")
        print(f"  Max: {np.max(all_position_diffs):.4f}")

        print(f"\nCan bus max diff statistics:")
        print(f"  Mean: {np.mean(all_can_bus_max_diffs):.4f}")
        print(f"  Std: {np.std(all_can_bus_max_diffs):.4f}")
        print(f"  Max: {np.max(all_can_bus_max_diffs):.4f}")

    print(f"\n{'='*60}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--analyze', action='store_true', help='Analyze existing captures')
    parser.add_argument('--save-dir', default='./comparison_outputs')
    args = parser.parse_args()

    if args.analyze:
        analyze_captures(args.save_dir)
    else:
        print("Import this module in training/evaluation scripts to capture data")
