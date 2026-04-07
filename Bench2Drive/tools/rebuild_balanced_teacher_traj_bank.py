#!/usr/bin/env python3
"""Rebuild a balanced labeled teacher trajectory bank from multiple sources.

Sources:
- existing discrete trajectory bank (.npy)
- HiP-AD evaluation meta json files
- teacher_rollout_plans.jsonl

Outputs:
- explicit paired bank `.npz`
- summary `.json`
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


LEFT = 0
CENTER = 1
RIGHT = 2
GROUP_NAMES = {
    LEFT: "left",
    CENTER: "center",
    RIGHT: "right",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild a balanced labeled teacher trajectory bank")
    parser.add_argument(
        "--bank-input",
        default="/home/tmp2/Bench2Drive/leaderboard/rl/fps_sampled_4096_last_point_trajectories_balanced_center1152_turn1472_fulltrajfps.npy",
        type=Path,
    )
    parser.add_argument(
        "--hipad-metas-root",
        default="/home/tmp2/HiP-AD/evaluation/hipad_b2d_stage2/metas",
        type=Path,
    )
    parser.add_argument(
        "--teacher-rollout-plans",
        default="/home/tmp2/Bench2Drive/results_teacher_experiment/bev_debug/teacher_rollout_plans.jsonl",
        type=Path,
    )
    parser.add_argument(
        "--output-npz",
        default="/home/tmp2/Bench2Drive/leaderboard/rl/paired_traj_bank_balanced_lcr_3456_explicit.npz",
        type=Path,
    )
    parser.add_argument(
        "--output-summary",
        default="/home/tmp2/Bench2Drive/leaderboard/rl/paired_traj_bank_balanced_lcr_3456_explicit.json",
        type=Path,
    )
    parser.add_argument("--fut-ts", default=6, type=int)
    parser.add_argument(
        "--per-group",
        default=1152,
        type=int,
        help="Number of trajectories to sample for each of left/center/right.",
    )
    parser.add_argument(
        "--center-threshold",
        default=0.5,
        type=float,
        help="Absolute final-x threshold used to assign the center group.",
    )
    parser.add_argument(
        "--dedup-decimals",
        default=3,
        type=int,
        help="Round trajectories to this many decimals before deduplication.",
    )
    parser.add_argument(
        "--max-hipad-json",
        default=-1,
        type=int,
        help="Optional cap on the number of HiP-AD meta json files to scan. -1 means all.",
    )
    return parser.parse_args()


def interp_timestep(traj: np.ndarray, fut_ts: int) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32)
    if traj.shape[0] == fut_ts:
        return traj.astype(np.float32, copy=False)
    old_ts = np.linspace(0.0, 1.0, traj.shape[0], dtype=np.float32)
    new_ts = np.linspace(0.0, 1.0, fut_ts, dtype=np.float32)
    out = np.zeros((fut_ts, traj.shape[1]), dtype=np.float32)
    for dim in range(traj.shape[1]):
        out[:, dim] = np.interp(new_ts, old_ts, traj[:, dim])
    return out


def resample_arc_length(traj: np.ndarray, fut_ts: int) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32)
    if len(traj) <= 1:
        return np.repeat(traj[:1], fut_ts, axis=0)
    deltas = np.diff(traj, axis=0)
    seg_len = np.linalg.norm(deltas, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_len, dtype=np.float32)], axis=0)
    total = float(cumulative[-1])
    if total <= 1e-6:
        return np.repeat(traj[:1], fut_ts, axis=0)
    target = np.linspace(0.0, total, fut_ts, dtype=np.float32)
    out = np.zeros((fut_ts, traj.shape[1]), dtype=np.float32)
    for dim in range(traj.shape[1]):
        out[:, dim] = np.interp(target, cumulative, traj[:, dim])
    return out


def normalize_traj(traj: Iterable, fut_ts: int) -> Optional[np.ndarray]:
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return None
    return interp_timestep(arr, fut_ts)


def classify_group(final_x: float, center_threshold: float) -> int:
    if final_x < -center_threshold:
        return LEFT
    if final_x > center_threshold:
        return RIGHT
    return CENTER


def lateral_subgroup_id(final_x: float, center_threshold: float) -> int:
    if final_x < -3.0:
        return 0  # left_outer
    if final_x < -center_threshold:
        return 1  # left_inner
    if final_x < -0.15:
        return 2  # center_left
    if final_x <= 0.15:
        return 3  # center
    if final_x <= center_threshold:
        return 4  # center_right
    if final_x <= 3.0:
        return 5  # right_inner
    return 6  # right_outer


def feature_for_fps(traj_spat: np.ndarray) -> np.ndarray:
    mid_idx = len(traj_spat) // 2
    mid = traj_spat[mid_idx]
    end = traj_spat[-1]
    return np.asarray([mid[0], mid[1], end[0], end[1]], dtype=np.float32)


def fps_indices(points: np.ndarray, sample_size: int) -> list[int]:
    if len(points) == 0:
        return []
    if sample_size >= len(points):
        return list(range(len(points)))

    centroid = points.mean(axis=0)
    selected = np.empty(sample_size, dtype=np.int64)
    start_idx = int(np.argmax(np.sum((points - centroid) ** 2, axis=1)))
    selected[0] = start_idx

    min_dist_sq = np.sum((points - points[start_idx]) ** 2, axis=1)
    min_dist_sq[start_idx] = -1.0
    for i in range(1, sample_size):
        next_idx = int(np.argmax(min_dist_sq))
        selected[i] = next_idx
        dist_sq = np.sum((points - points[next_idx]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
        min_dist_sq[selected[: i + 1]] = -1.0
    return selected.tolist()


def make_key(traj_temp: np.ndarray, traj_spat: np.ndarray, decimals: int) -> bytes:
    a = np.round(traj_temp, decimals=decimals).astype(np.float32)
    b = np.round(traj_spat, decimals=decimals).astype(np.float32)
    return a.tobytes() + b.tobytes()


def collect_current_bank(path: Path, fut_ts: int) -> list[dict]:
    bank = np.load(path).astype(np.float32)
    items = []
    for idx, traj in enumerate(bank):
        temp = normalize_traj(traj, fut_ts)
        if temp is None:
            continue
        spat = resample_arc_length(temp, fut_ts)
        items.append(
            {
                "source": "current_bank",
                "source_index": int(idx),
                "command": -1,
                "trajectory_temp": temp,
                "trajectory_spat": spat,
            }
        )
    return items


def collect_hipad_metas(root: Path, fut_ts: int, max_json: int) -> list[dict]:
    items = []
    json_paths = root.rglob("*.json")
    for idx, json_path in enumerate(json_paths):
        if max_json >= 0 and idx >= max_json:
            break
        obj = json.loads(json_path.read_text())
        temp = normalize_traj(obj.get("plan_temp"), fut_ts)
        spat = normalize_traj(obj.get("plan_spat"), fut_ts)
        if temp is None and spat is None:
            continue
        if temp is None:
            temp = normalize_traj(spat, fut_ts)
        if spat is None:
            spat = resample_arc_length(temp, fut_ts)
        items.append(
            {
                "source": "hipad_meta",
                "source_index": int(idx),
                "command": int(obj.get("command", -1)),
                "trajectory_temp": temp,
                "trajectory_spat": spat,
            }
        )
    return items


def collect_teacher_rollouts(path: Path, fut_ts: int) -> list[dict]:
    items = []
    if not path.exists():
        return items
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            obj = json.loads(line)
            temp = normalize_traj(obj.get("trajectory_temp"), fut_ts)
            spat = normalize_traj(obj.get("trajectory_spat"), fut_ts)
            if temp is None and spat is None:
                continue
            if temp is None:
                temp = normalize_traj(spat, fut_ts)
            if spat is None:
                spat = resample_arc_length(temp, fut_ts)
            items.append(
                {
                    "source": "teacher_rollout",
                    "source_index": int(idx),
                    "command": -1,
                    "trajectory_temp": temp,
                    "trajectory_spat": spat,
                }
            )
    return items


def deduplicate(items: list[dict], decimals: int, center_threshold: float) -> list[dict]:
    seen = set()
    deduped: list[dict] = []
    for item in items:
        temp = item["trajectory_temp"]
        spat = item["trajectory_spat"]
        key = make_key(temp, spat, decimals)
        if key in seen:
            continue
        seen.add(key)
        final_x = float(spat[-1, 0])
        item = dict(item)
        item["group_id"] = int(classify_group(final_x, center_threshold))
        item["lateral_subgroup_id"] = int(lateral_subgroup_id(final_x, center_threshold))
        item["feature"] = feature_for_fps(spat)
        deduped.append(item)
    return deduped


def sample_balanced(items: list[dict], per_group: int) -> tuple[list[dict], dict]:
    grouped = {LEFT: [], CENTER: [], RIGHT: []}
    for item in items:
        grouped[item["group_id"]].append(item)

    selected: list[dict] = []
    stats = {"available_per_group": {}, "selected_per_group": {}}
    for gid in (LEFT, CENTER, RIGHT):
        group_items = grouped[gid]
        stats["available_per_group"][GROUP_NAMES[gid]] = len(group_items)
        if len(group_items) < per_group:
            raise ValueError(
                f"Not enough trajectories in group {GROUP_NAMES[gid]}: "
                f"have {len(group_items)}, need {per_group}"
            )
        points = np.stack([item["feature"] for item in group_items], axis=0)
        chosen = fps_indices(points, per_group)
        stats["selected_per_group"][GROUP_NAMES[gid]] = len(chosen)
        selected.extend(group_items[i] for i in chosen)
    return selected, stats


def main() -> None:
    args = parse_args()

    all_items = []
    all_items.extend(collect_current_bank(args.bank_input, args.fut_ts))
    all_items.extend(collect_hipad_metas(args.hipad_metas_root, args.fut_ts, args.max_hipad_json))
    all_items.extend(collect_teacher_rollouts(args.teacher_rollout_plans, args.fut_ts))

    deduped = deduplicate(all_items, args.dedup_decimals, args.center_threshold)
    selected, stats = sample_balanced(deduped, args.per_group)

    traj_temp = np.stack([item["trajectory_temp"] for item in selected], axis=0).astype(np.float32)
    traj_spat = np.stack([item["trajectory_spat"] for item in selected], axis=0).astype(np.float32)
    group_id = np.asarray([item["group_id"] for item in selected], dtype=np.int32)
    lateral_subgroup = np.asarray([item["lateral_subgroup_id"] for item in selected], dtype=np.int32)
    source_id_map = {"current_bank": 0, "hipad_meta": 1, "teacher_rollout": 2}
    source_id = np.asarray([source_id_map[item["source"]] for item in selected], dtype=np.int32)
    command = np.asarray([int(item["command"]) for item in selected], dtype=np.int32)

    speed_signal = np.linalg.norm(np.diff(traj_spat, axis=1), axis=-1).mean(axis=1)
    progress_signal = traj_spat[:, -1, 1]
    speed_bins = np.digitize(speed_signal, np.quantile(speed_signal, [0.25, 0.5, 0.75]), right=False).astype(np.int32)
    progress_bins = np.digitize(progress_signal, np.quantile(progress_signal, [0.25, 0.5, 0.75]), right=False).astype(np.int32)

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        traj_temp=traj_temp,
        traj_spat=traj_spat,
        group_id=group_id,
        lateral_subgroup_id=lateral_subgroup,
        source_id=source_id,
        command=command,
        speed_bin=speed_bins,
        progress_bin=progress_bins,
    )

    source_counts = Counter(item["source"] for item in deduped)
    summary = {
        "bank_input": str(args.bank_input),
        "hipad_metas_root": str(args.hipad_metas_root),
        "teacher_rollout_plans": str(args.teacher_rollout_plans),
        "output_npz": str(args.output_npz),
        "fut_ts": int(args.fut_ts),
        "per_group": int(args.per_group),
        "center_threshold": float(args.center_threshold),
        "dedup_decimals": int(args.dedup_decimals),
        "candidate_count_total": len(all_items),
        "candidate_count_deduped": len(deduped),
        "source_counts_deduped": dict(source_counts),
        **stats,
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
