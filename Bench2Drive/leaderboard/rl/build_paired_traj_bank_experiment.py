#!/usr/bin/env python3
"""
Build a paired temp/spat trajectory bank for teacher-distillation experiments.
"""

import argparse
from pathlib import Path

import numpy as np

from rl.paired_traj_bank_experiment import PairedTrajectoryBank


def parse_args():
    parser = argparse.ArgumentParser(description='Build paired trajectory bank for teacher-distillation experiments')
    parser.add_argument('--input', required=True, help='Input trajectory bank (.npy)')
    parser.add_argument('--output', required=True, help='Output paired bank (.npz)')
    parser.add_argument('--fut-ts', default=6, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.input)
    target = Path(args.output)

    trajectories = np.load(source).astype(np.float32)
    bank = PairedTrajectoryBank.from_unified(trajectories, fut_ts=args.fut_ts)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        traj_temp=bank.traj_temp,
        traj_spat=bank.traj_spat,
        group_id=bank.group_id,
        speed_bin=bank.speed_bin,
        progress_bin=bank.progress_bin,
    )
    print(f'Saved paired bank to {target}')
    print(f'  modes: {bank.size}')
    print(f'  fut_ts: {bank.fut_ts}')


if __name__ == '__main__':
    main()

