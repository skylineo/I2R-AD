#!/usr/bin/env python3
"""Visualize the current teacher trajectory bank by left/center/right groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_BANK = Path(
    "/home/tmp2/Bench2Drive/leaderboard/rl/"
    "paired_traj_bank_balanced_lcr_3456_explicit.npz"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/tmp2/Bench2Drive/leaderboard/rl/teacher_bank_group_viz"
)

LEFT = 0
CENTER = 1
RIGHT = 2
GROUP_NAMES = {LEFT: "left", CENTER: "center", RIGHT: "right"}
GROUP_COLORS = {
    LEFT: "#d94841",
    CENTER: "#2b8cbe",
    RIGHT: "#31a354",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize teacher trajectory bank by group")
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--view",
        choices=("spat", "temp", "both"),
        default="both",
        help="Which trajectory view to visualize.",
    )
    parser.add_argument(
        "--line-alpha",
        type=float,
        default=0.08,
        help="Transparency for individual trajectories.",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=0.7,
        help="Line width for individual trajectories.",
    )
    return parser.parse_args()


def load_bank(bank_path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray | None]:
    payload = np.load(bank_path, allow_pickle=True)
    if isinstance(payload, np.lib.npyio.NpzFile):
        views = {}
        if "traj_spat" in payload.files:
            views["spat"] = np.asarray(payload["traj_spat"], dtype=np.float32)
        if "traj_temp" in payload.files:
            views["temp"] = np.asarray(payload["traj_temp"], dtype=np.float32)
        if "group_id" in payload.files:
            group_id = np.asarray(payload["group_id"], dtype=np.int32)
        else:
            trajectories = views["spat"] if "spat" in views else views["temp"]
            final_x = trajectories[:, -1, 0]
            group_id = np.full((len(final_x),), CENTER, dtype=np.int32)
            group_id[final_x < -0.5] = LEFT
            group_id[final_x > 0.5] = RIGHT
        lateral_subgroup = None
        if "lateral_subgroup_id" in payload.files:
            lateral_subgroup = np.asarray(payload["lateral_subgroup_id"], dtype=np.int32)
        payload.close()
        return views, group_id, lateral_subgroup

    trajectories = np.asarray(payload, dtype=np.float32)
    final_x = trajectories[:, -1, 0]
    group_id = np.full((len(final_x),), CENTER, dtype=np.int32)
    group_id[final_x < -0.5] = LEFT
    group_id[final_x > 0.5] = RIGHT
    return {"spat": trajectories}, group_id, None


def compute_summary(trajectories: np.ndarray, group_id: np.ndarray) -> dict:
    summary = {"total": int(len(trajectories)), "groups": {}}
    final_points = trajectories[:, -1]
    for gid, name in GROUP_NAMES.items():
        idx = np.flatnonzero(group_id == gid)
        subset = trajectories[idx]
        finals = final_points[idx]
        summary["groups"][name] = {
            "count": int(len(idx)),
            "final_x_mean": float(finals[:, 0].mean()) if len(idx) else 0.0,
            "final_y_mean": float(finals[:, 1].mean()) if len(idx) else 0.0,
            "final_x_min": float(finals[:, 0].min()) if len(idx) else 0.0,
            "final_x_max": float(finals[:, 0].max()) if len(idx) else 0.0,
        }
    return summary


def save_visualizations(
    trajectories: np.ndarray,
    group_id: np.ndarray,
    output_dir: Path,
    view_name: str,
    line_alpha: float,
    line_width: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        try:
            save_visualizations_cv2(
                trajectories,
                group_id,
                output_dir,
                view_name=view_name,
                line_alpha=line_alpha,
                line_width=line_width,
            )
        except ImportError:
            save_visualizations_svg(
                trajectories,
                group_id,
                output_dir,
                view_name=view_name,
                line_alpha=line_alpha,
                line_width=line_width,
            )
        return

    # Combined overview
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.reshape(2, 2)
    ordered_groups = [LEFT, CENTER, RIGHT]

    for ax, gid in zip([axes[0, 0], axes[0, 1], axes[1, 0]], ordered_groups):
        idx = np.flatnonzero(group_id == gid)
        color = GROUP_COLORS[gid]
        for traj in trajectories[idx]:
            ax.plot(traj[:, 0], traj[:, 1], color=color, alpha=line_alpha, linewidth=line_width)
        ax.set_title(f"{GROUP_NAMES[gid]} ({len(idx)})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
        ax.axis("equal")

    ax = axes[1, 1]
    final_points = trajectories[:, -1]
    for gid in ordered_groups:
        idx = np.flatnonzero(group_id == gid)
        ax.scatter(
            final_points[idx, 0],
            final_points[idx, 1],
            s=6,
            alpha=0.45,
            label=GROUP_NAMES[gid],
            color=GROUP_COLORS[gid],
        )
    ax.set_title("Final Points by Group")
    ax.set_xlabel("final x")
    ax.set_ylabel("final y")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    ax.legend()

    fig.suptitle(f"Teacher Bank Group Visualization ({view_name})", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_dir / f"{view_name}_groups_overview.jpg", dpi=180, format="jpg")
    plt.close(fig)

    # Per-group figures
    for gid in ordered_groups:
        idx = np.flatnonzero(group_id == gid)
        color = GROUP_COLORS[gid]
        fig, ax = plt.subplots(figsize=(7, 7))
        for traj in trajectories[idx]:
            ax.plot(traj[:, 0], traj[:, 1], color=color, alpha=line_alpha, linewidth=line_width)
        ax.set_title(f"{GROUP_NAMES[gid]} trajectories ({len(idx)})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
        ax.axis("equal")
        fig.tight_layout()
        fig.savefig(output_dir / f"{view_name}_{GROUP_NAMES[gid]}.jpg", dpi=180, format="jpg")
        plt.close(fig)


def save_visualizations_cv2(
    trajectories: np.ndarray,
    group_id: np.ndarray,
    output_dir: Path,
    view_name: str,
    line_alpha: float,
    line_width: float,
) -> None:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    final_points = trajectories[:, -1]

    all_x = trajectories[:, :, 0]
    all_y = trajectories[:, :, 1]
    pad = 0.5
    min_x = float(all_x.min()) - pad
    max_x = float(all_x.max()) + pad
    min_y = float(all_y.min()) - pad
    max_y = float(all_y.max()) + pad

    def to_canvas(points: np.ndarray, size: int = 1200) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        x = (pts[:, 0] - min_x) / max(max_x - min_x, 1e-6)
        y = (pts[:, 1] - min_y) / max(max_y - min_y, 1e-6)
        px = np.clip(np.round(x * (size - 1)), 0, size - 1).astype(np.int32)
        py = np.clip(np.round((1.0 - y) * (size - 1)), 0, size - 1).astype(np.int32)
        return np.stack([px, py], axis=1)

    def group_canvas(gid: int, size: int = 1200) -> np.ndarray:
        color_hex = GROUP_COLORS[gid].lstrip("#")
        color_rgb = tuple(int(color_hex[i:i + 2], 16) for i in (0, 2, 4))
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
        overlay = np.zeros((size, size, 3), dtype=np.uint8)
        idx = np.flatnonzero(group_id == gid)
        thickness = max(1, int(round(line_width)))
        for traj in trajectories[idx]:
            pts = to_canvas(traj, size=size).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts], False, color_bgr, thickness=thickness, lineType=cv2.LINE_AA)
        canvas = np.full((size, size, 3), 255, dtype=np.uint8)
        alpha = float(np.clip(line_alpha * 4.0, 0.08, 0.45))
        canvas = cv2.addWeighted(canvas, 1.0, overlay, alpha, 0.0)
        cv2.putText(
            canvas,
            f"{GROUP_NAMES[gid]} ({len(idx)})",
            (24, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            color_bgr,
            2,
            lineType=cv2.LINE_AA,
        )
        return canvas

    # Save per-group canvases.
    per_group = {}
    for gid in (LEFT, CENTER, RIGHT):
        canvas = group_canvas(gid)
        per_group[gid] = canvas
        cv2.imwrite(str(output_dir / f"{view_name}_{GROUP_NAMES[gid]}.jpg"), canvas)

    # Combined overview.
    size = next(iter(per_group.values())).shape[0]
    scatter = np.full((size, size, 3), 255, dtype=np.uint8)
    for gid in (LEFT, CENTER, RIGHT):
        color_hex = GROUP_COLORS[gid].lstrip("#")
        color_rgb = tuple(int(color_hex[i:i + 2], 16) for i in (0, 2, 4))
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
        idx = np.flatnonzero(group_id == gid)
        pts = to_canvas(final_points[idx], size=size)
        for px, py in pts:
            cv2.circle(scatter, (int(px), int(py)), 2, color_bgr, -1, lineType=cv2.LINE_AA)
    cv2.putText(
        scatter,
        "final points by group",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (32, 32, 32),
        2,
        lineType=cv2.LINE_AA,
    )

    row1 = np.concatenate([per_group[LEFT], per_group[CENTER]], axis=1)
    row2 = np.concatenate([per_group[RIGHT], scatter], axis=1)
    overview = np.concatenate([row1, row2], axis=0)
    cv2.imwrite(str(output_dir / f"{view_name}_groups_overview.jpg"), overview)


def save_visualizations_svg(
    trajectories: np.ndarray,
    group_id: np.ndarray,
    output_dir: Path,
    view_name: str,
    line_alpha: float,
    line_width: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_points = trajectories[:, -1]
    all_x = trajectories[:, :, 0]
    all_y = trajectories[:, :, 1]
    pad = 0.5
    min_x = float(all_x.min()) - pad
    max_x = float(all_x.max()) + pad
    min_y = float(all_y.min()) - pad
    max_y = float(all_y.max()) + pad
    size = 1200

    def to_canvas(points: np.ndarray, canvas_size: int = size) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        x = (pts[:, 0] - min_x) / max(max_x - min_x, 1e-6)
        y = (pts[:, 1] - min_y) / max(max_y - min_y, 1e-6)
        px = np.clip(x * (canvas_size - 1), 0, canvas_size - 1)
        py = np.clip((1.0 - y) * (canvas_size - 1), 0, canvas_size - 1)
        return np.stack([px, py], axis=1)

    def svg_header(width: int, height: int) -> list[str]:
        return [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def write_svg(path: Path, lines: list[str]) -> None:
        lines.append('</svg>')
        path.write_text("\n".join(lines))

    for gid in (LEFT, CENTER, RIGHT):
        lines = svg_header(size, size)
        idx = np.flatnonzero(group_id == gid)
        color = GROUP_COLORS[gid]
        for traj in trajectories[idx]:
            pts = to_canvas(traj)
            point_str = " ".join(f"{float(x):.1f},{float(y):.1f}" for x, y in pts)
            lines.append(
                f'<polyline points="{point_str}" fill="none" stroke="{color}" '
                f'stroke-width="{line_width:.2f}" stroke-opacity="{max(0.02, line_alpha):.3f}" />'
            )
        lines.append(
            f'<text x="24" y="48" font-family="monospace" font-size="28" fill="{color}">'
            f'{GROUP_NAMES[gid]} ({len(idx)})</text>'
        )
        write_svg(output_dir / f"{view_name}_{GROUP_NAMES[gid]}.svg", lines)

    # Combined overview
    width = size * 2
    height = size * 2
    lines = svg_header(width, height)
    positions = {
        LEFT: (0, 0),
        CENTER: (size, 0),
        RIGHT: (0, size),
    }
    for gid in (LEFT, CENTER, RIGHT):
        ox, oy = positions[gid]
        color = GROUP_COLORS[gid]
        idx = np.flatnonzero(group_id == gid)
        for traj in trajectories[idx]:
            pts = to_canvas(traj)
            point_str = " ".join(f"{float(x + ox):.1f},{float(y + oy):.1f}" for x, y in pts)
            lines.append(
                f'<polyline points="{point_str}" fill="none" stroke="{color}" '
                f'stroke-width="{line_width:.2f}" stroke-opacity="{max(0.02, line_alpha):.3f}" />'
            )
        lines.append(
            f'<text x="{ox + 24}" y="{oy + 48}" font-family="monospace" font-size="28" fill="{color}">'
            f'{GROUP_NAMES[gid]} ({len(idx)})</text>'
        )

    # Final-point scatter in bottom-right panel.
    ox, oy = size, size
    lines.append(
        f'<text x="{ox + 24}" y="{oy + 48}" font-family="monospace" font-size="28" fill="#202020">'
        'final points by group</text>'
    )
    for gid in (LEFT, CENTER, RIGHT):
        color = GROUP_COLORS[gid]
        idx = np.flatnonzero(group_id == gid)
        pts = to_canvas(final_points[idx])
        for x, y in pts:
            lines.append(
                f'<circle cx="{float(x + ox):.1f}" cy="{float(y + oy):.1f}" r="2.2" '
                f'fill="{color}" fill-opacity="0.55" />'
            )
    write_svg(output_dir / f"{view_name}_groups_overview.svg", lines)


def save_lateral_subgroup_visualization(
    trajectories: np.ndarray,
    subgroup_id: np.ndarray,
    output_dir: Path,
    view_name: str,
    line_alpha: float,
    line_width: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    subgroup_names = {
        0: "left_outer",
        1: "left_inner",
        2: "center_left",
        3: "center",
        4: "center_right",
        5: "right_inner",
        6: "right_outer",
    }
    subgroup_colors = {
        0: "#8b0000",
        1: "#d94841",
        2: "#fdae6b",
        3: "#2b8cbe",
        4: "#74c476",
        5: "#31a354",
        6: "#006d2c",
    }

    all_x = trajectories[:, :, 0]
    all_y = trajectories[:, :, 1]
    pad = 0.5
    min_x = float(all_x.min()) - pad
    max_x = float(all_x.max()) + pad
    min_y = float(all_y.min()) - pad
    max_y = float(all_y.max()) + pad
    size = 1200

    def to_canvas(points: np.ndarray, canvas_size: int = size) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        x = (pts[:, 0] - min_x) / max(max_x - min_x, 1e-6)
        y = (pts[:, 1] - min_y) / max(max_y - min_y, 1e-6)
        px = np.clip(x * (canvas_size - 1), 0, canvas_size - 1)
        py = np.clip((1.0 - y) * (canvas_size - 1), 0, canvas_size - 1)
        return np.stack([px, py], axis=1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for sid in sorted(subgroup_names):
        idx = np.flatnonzero(subgroup_id == sid)
        color = subgroup_colors[sid]
        for traj in trajectories[idx]:
            pts = to_canvas(traj)
            point_str = " ".join(f"{float(x):.1f},{float(y):.1f}" for x, y in pts)
            lines.append(
                f'<polyline points="{point_str}" fill="none" stroke="{color}" '
                f'stroke-width="{line_width:.2f}" stroke-opacity="{max(0.02, line_alpha):.3f}" />'
            )
    y = 36
    for sid in sorted(subgroup_names):
        count = int(np.sum(subgroup_id == sid))
        color = subgroup_colors[sid]
        lines.append(
            f'<text x="24" y="{y}" font-family="monospace" font-size="22" fill="{color}">'
            f'{subgroup_names[sid]} ({count})</text>'
        )
        y += 28
    lines.append('</svg>')
    (output_dir / f"{view_name}_lateral_subgroups.svg").write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    views, group_id, lateral_subgroup = load_bank(args.bank)

    selected_views = list(views.keys()) if args.view == "both" else [args.view]
    summaries = {}
    for view_name in selected_views:
        trajectories = views[view_name]
        summaries[view_name] = compute_summary(trajectories, group_id)
        save_visualizations(
            trajectories,
            group_id,
            args.output_dir,
            view_name=view_name,
            line_alpha=args.line_alpha,
            line_width=args.line_width,
        )
        if lateral_subgroup is not None:
            save_lateral_subgroup_visualization(
                trajectories,
                lateral_subgroup,
                args.output_dir,
                view_name=view_name,
                line_alpha=args.line_alpha,
                line_width=args.line_width,
            )

    summary_path = args.output_dir / "groups_summary.json"
    payload = {"output_dir": str(args.output_dir), "views": summaries}
    summary_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
