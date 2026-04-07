#!/usr/bin/env python3
"""Sample trajectories with FPS using their final waypoint."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


DEFAULT_FIELDS = ("plan", "plan_temp", "plan_spat")
DEFAULT_META_DIR_NAMES = ("meta", "metas")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect trajectories from meta/metas JSON files and run farthest "
            "point sampling on their final 2D waypoint."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Root directory containing evaluation run folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for sampled trajectories.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=4096,
        help="Number of trajectories to sample.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=list(DEFAULT_FIELDS),
        help="Trajectory fields to collect from each JSON.",
    )
    parser.add_argument(
        "--meta-dir-names",
        nargs="+",
        default=list(DEFAULT_META_DIR_NAMES),
        help="Directory names to scan under each run folder.",
    )
    return parser.parse_args()


def is_trajectory(value: Any) -> bool:
    return isinstance(value, list) and bool(value)


def extract_last_point(traj: list[Any]) -> list[float] | None:
    last_point = traj[-1]
    if not isinstance(last_point, (list, tuple)) or len(last_point) < 2:
        return None
    try:
        return [float(last_point[0]), float(last_point[1])]
    except (TypeError, ValueError):
        return None


def collect_candidates(
    input_root: Path, fields: list[str], meta_dir_names: list[str]
) -> tuple[list[dict[str, Any]], Counter, int, int]:
    candidates: list[dict[str, Any]] = []
    field_counts: Counter = Counter()
    run_dir_count = 0
    json_file_count = 0

    for run_dir in sorted(input_root.iterdir()):
        if not run_dir.is_dir():
            continue

        meta_dirs = [run_dir / name for name in meta_dir_names if (run_dir / name).is_dir()]
        if not meta_dirs:
            continue

        run_dir_count += 1
        for meta_dir in meta_dirs:
            for json_path in sorted(meta_dir.glob("*.json")):
                json_file_count += 1
                with json_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)

                for field in fields:
                    traj = payload.get(field)
                    if not is_trajectory(traj):
                        continue
                    last_point = extract_last_point(traj)
                    if last_point is None:
                        continue
                    field_counts[field] += 1
                    candidates.append(
                        {
                            "run_dir": run_dir.name,
                            "meta_dir": meta_dir.name,
                            "json_path": str(json_path),
                            "json_name": json_path.name,
                            "field": field,
                            "trajectory_length": len(traj),
                            "last_point": last_point,
                            "trajectory": traj,
                        }
                    )

    return candidates, field_counts, run_dir_count, json_file_count


def farthest_point_sample_numpy(points: "np.ndarray", sample_size: int) -> list[int]:
    num_points = len(points)
    if num_points == 0:
        return []

    if sample_size >= num_points:
        return list(range(num_points))

    selected = np.empty(sample_size, dtype=np.int64)

    centroid = points.mean(axis=0)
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


def farthest_point_sample_python(
    points: list[list[float]], sample_size: int
) -> list[int]:
    num_points = len(points)
    if num_points == 0:
        return []

    if sample_size >= num_points:
        return list(range(num_points))

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    centroid_x = sum(xs) / num_points
    centroid_y = sum(ys) / num_points

    start_idx = max(
        range(num_points),
        key=lambda i: (xs[i] - centroid_x) ** 2 + (ys[i] - centroid_y) ** 2,
    )

    selected: list[int] = []
    chosen = [False] * num_points
    min_dist_sq = [float("inf")] * num_points
    current_idx = start_idx

    for _ in range(sample_size):
        selected.append(current_idx)
        chosen[current_idx] = True

        current_x = xs[current_idx]
        current_y = ys[current_idx]
        next_idx = -1
        next_dist = -1.0

        for i in range(num_points):
            dx = xs[i] - current_x
            dy = ys[i] - current_y
            dist_sq = dx * dx + dy * dy
            if dist_sq < min_dist_sq[i]:
                min_dist_sq[i] = dist_sq
            if not chosen[i] and min_dist_sq[i] > next_dist:
                next_dist = min_dist_sq[i]
                next_idx = i

        if next_idx < 0:
            break
        current_idx = next_idx

    return selected


def main() -> None:
    args = parse_args()

    candidates, field_counts, run_dir_count, json_file_count = collect_candidates(
        input_root=args.input_root,
        fields=args.fields,
        meta_dir_names=args.meta_dir_names,
    )

    if not candidates:
        raise SystemExit("No valid trajectories were found.")

    sample_size = min(args.sample_size, len(candidates))
    point_list = [item["last_point"] for item in candidates]
    if np is not None:
        points = np.asarray(point_list, dtype=np.float64)
        selected_indices = farthest_point_sample_numpy(points, sample_size)
        backend = "numpy"
    else:
        selected_indices = farthest_point_sample_python(point_list, sample_size)
        backend = "python"

    sampled_field_counts: Counter = Counter()
    sampled_run_counts: Counter = Counter()
    sampled = []
    for rank, idx in enumerate(selected_indices):
        item = dict(candidates[idx])
        item["sample_rank"] = rank
        item["candidate_index"] = idx
        sampled_field_counts[item["field"]] += 1
        sampled_run_counts[item["run_dir"]] += 1
        sampled.append(item)

    output_payload = {
        "input_root": str(args.input_root),
        "sample_method": "farthest_point_sampling_on_last_point",
        "sampling_backend": backend,
        "sample_size_requested": args.sample_size,
        "sample_size_actual": sample_size,
        "total_run_dirs": run_dir_count,
        "total_json_files_scanned": json_file_count,
        "total_candidate_trajectories": len(candidates),
        "candidate_field_counts": dict(field_counts),
        "sampled_field_counts": dict(sampled_field_counts),
        "sampled_run_counts": dict(sampled_run_counts),
        "entries": sampled,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"run_dirs={run_dir_count}")
    print(f"json_files={json_file_count}")
    print(f"candidate_trajectories={len(candidates)}")
    print(f"sample_size={sample_size}")
    print(f"output={args.output}")
    print(f"candidate_field_counts={dict(field_counts)}")
    print(f"sampled_field_counts={dict(sampled_field_counts)}")


if __name__ == "__main__":
    main()
