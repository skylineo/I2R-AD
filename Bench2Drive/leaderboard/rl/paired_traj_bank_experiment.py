"""
Paired trajectory-bank utilities for teacher-distillation experiments.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


DEFAULT_PAIRED_BANK_PATH = (
    '/home/tmp2/Bench2Drive/leaderboard/rl/'
    'paired_traj_bank_balanced_lcr_3456_explicit.npz'
)


def _interp_trajectory_timestep(trajectories: np.ndarray, fut_ts: int) -> np.ndarray:
    """Resample a bank to the desired timestep count."""
    trajectories = np.asarray(trajectories, dtype=np.float32)
    if trajectories.shape[1] == fut_ts:
        return trajectories.astype(np.float32, copy=False)

    old_ts = np.linspace(0.0, 1.0, trajectories.shape[1], dtype=np.float32)
    new_ts = np.linspace(0.0, 1.0, fut_ts, dtype=np.float32)
    resized = np.zeros((trajectories.shape[0], fut_ts, trajectories.shape[2]), dtype=np.float32)
    for i in range(trajectories.shape[0]):
        for j in range(trajectories.shape[2]):
            resized[i, :, j] = np.interp(new_ts, old_ts, trajectories[i, :, j])
    return resized


def _resample_arc_length(traj: np.ndarray, fut_ts: int) -> np.ndarray:
    """Resample one trajectory along arc length to build a spatial view."""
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
    sampled = np.zeros((fut_ts, traj.shape[1]), dtype=np.float32)
    for dim in range(traj.shape[1]):
        sampled[:, dim] = np.interp(target, cumulative, traj[:, dim])
    return sampled


def _digitize_quantiles(values: np.ndarray, bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return np.zeros((0,), dtype=np.int32)
    if bins <= 1:
        return np.zeros_like(values, dtype=np.int32)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    return np.digitize(values, quantiles, right=False).astype(np.int32)


@dataclass
class TeacherMatchResult:
    valid: bool
    topk_idx: np.ndarray
    topk_weight: np.ndarray
    topk_distance: np.ndarray
    group_id: int
    speed_bin: int
    progress_bin: int
    plan_temp: Optional[np.ndarray] = None
    plan_spat: Optional[np.ndarray] = None


@dataclass
class PairedTrajectoryBank:
    traj_temp: np.ndarray
    traj_spat: np.ndarray
    group_id: np.ndarray
    speed_bin: np.ndarray
    progress_bin: np.ndarray
    meta: Dict[str, Any]

    @property
    def size(self) -> int:
        return int(self.traj_temp.shape[0])

    @property
    def fut_ts(self) -> int:
        return int(self.traj_temp.shape[1])

    @property
    def source_kind(self) -> str:
        return str(self.meta.get('source_kind', 'unknown'))

    @property
    def paired_explicit(self) -> bool:
        return bool(self.meta.get('paired_explicit', False))

    def describe_source(self) -> str:
        if self.paired_explicit:
            return (
                f'Paired trajectory bank uses explicit paired source '
                f'({self.source_kind}): traj_temp/traj_spat loaded directly'
            )
        return (
            f'Paired trajectory bank uses fallback source ({self.source_kind}): '
            f'traj_temp comes from the unified bank, traj_spat is arc-length-resampled'
        )

    @classmethod
    def load(cls, path: str = DEFAULT_PAIRED_BANK_PATH, fut_ts: int = 6) -> 'PairedTrajectoryBank':
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f'Paired trajectory bank not found: {source}')

        if source.suffix == '.npz':
            payload = np.load(source, allow_pickle=True)
            traj_temp = _interp_trajectory_timestep(payload['traj_temp'], fut_ts)
            traj_spat = _interp_trajectory_timestep(payload['traj_spat'], fut_ts)
            group_id = np.asarray(payload.get('group_id'), dtype=np.int32)
            speed_bin = np.asarray(payload.get('speed_bin'), dtype=np.int32)
            progress_bin = np.asarray(payload.get('progress_bin'), dtype=np.int32)
            if group_id.size == 0 or speed_bin.size == 0 or progress_bin.size == 0:
                group_id, speed_bin, progress_bin = cls._derive_metadata(traj_spat)
            meta = {
                key: np.asarray(payload[key])
                for key in payload.files
                if key not in {'traj_temp', 'traj_spat', 'group_id', 'speed_bin', 'progress_bin'}
            }
            meta.update({
                'source_kind': 'paired_npz',
                'paired_explicit': True,
                'source_path': str(source),
            })
            return cls(traj_temp, traj_spat, group_id, speed_bin, progress_bin, meta)

        trajectories = np.load(source).astype(np.float32)
        return cls.from_unified(trajectories, fut_ts=fut_ts, source_path=str(source))

    @classmethod
    def from_unified(
        cls,
        trajectories: np.ndarray,
        fut_ts: int = 6,
        source_path: str = '',
    ) -> 'PairedTrajectoryBank':
        traj_temp = _interp_trajectory_timestep(trajectories, fut_ts)
        traj_spat = np.stack([_resample_arc_length(traj, fut_ts) for traj in traj_temp], axis=0).astype(np.float32)
        group_id, speed_bin, progress_bin = cls._derive_metadata(traj_spat)
        return cls(
            traj_temp=traj_temp,
            traj_spat=traj_spat,
            group_id=group_id,
            speed_bin=speed_bin,
            progress_bin=progress_bin,
            meta={
                'source_kind': 'unified_npy_fallback',
                'paired_explicit': False,
                'source_path': str(source_path),
            },
        )

    @staticmethod
    def _derive_metadata(traj_spat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        end_x = traj_spat[:, -1, 0]
        group_id = np.full((traj_spat.shape[0],), 1, dtype=np.int32)
        group_id[end_x < -1.5] = 0
        group_id[end_x > 1.5] = 2

        speed_signal = np.linalg.norm(np.diff(traj_spat, axis=1), axis=-1).mean(axis=1)
        progress_signal = traj_spat[:, -1, 1]
        speed_bin = _digitize_quantiles(speed_signal, bins=4)
        progress_bin = _digitize_quantiles(progress_signal, bins=4)
        return group_id, speed_bin, progress_bin

    def get_temp(self, mode_idx: int) -> np.ndarray:
        return np.asarray(self.traj_temp[int(mode_idx)], dtype=np.float32)

    def get_spat(self, mode_idx: int) -> np.ndarray:
        return np.asarray(self.traj_spat[int(mode_idx)], dtype=np.float32)

    def _temp_distance(self, plan_temp: np.ndarray) -> np.ndarray:
        weights = np.linspace(1.0, 0.35, self.fut_ts, dtype=np.float32)
        weights[: min(2, self.fut_ts)] *= 2.5
        weights[min(2, self.fut_ts): min(4, self.fut_ts)] *= 1.5
        weights = weights / max(np.sum(weights), 1e-8)
        diff = (self.traj_temp - plan_temp[None]) ** 2
        return np.sum(diff * weights[None, :, None], axis=(1, 2)).astype(np.float32)

    def _spat_distance(self, plan_spat: np.ndarray, w_end: float = 0.5) -> np.ndarray:
        path_dist = np.mean((self.traj_spat - plan_spat[None]) ** 2, axis=(1, 2))

        mid_idx = max(0, min(self.fut_ts - 1, self.fut_ts // 2))
        mid_dist = np.sum((self.traj_spat[:, mid_idx] - plan_spat[mid_idx][None]) ** 2, axis=1)
        end_dist = np.sum((self.traj_spat[:, -1] - plan_spat[-1][None]) ** 2, axis=1)

        bank_seg = np.diff(self.traj_spat, axis=1)
        plan_seg = np.diff(plan_spat[None], axis=1)
        bank_seg_norm = bank_seg / np.clip(np.linalg.norm(bank_seg, axis=-1, keepdims=True), 1e-6, None)
        plan_seg_norm = plan_seg / np.clip(np.linalg.norm(plan_seg, axis=-1, keepdims=True), 1e-6, None)
        shape_dist = np.mean((bank_seg_norm - plan_seg_norm) ** 2, axis=(1, 2))

        return (
            0.35 * path_dist +
            0.75 * mid_dist +
            float(w_end) * end_dist +
            0.75 * shape_dist
        ).astype(np.float32)

    def match_teacher(
        self,
        plan_temp: Optional[np.ndarray],
        plan_spat: Optional[np.ndarray],
        topk: int,
        temperature: float,
        abs_threshold: float,
        w_temp: float = 1.0,
        w_spat: float = 1.0,
        w_end: float = 0.5,
    ) -> TeacherMatchResult:
        topk = max(1, min(int(topk), self.size))
        if plan_temp is None or plan_spat is None:
            return TeacherMatchResult(
                valid=False,
                topk_idx=np.zeros((topk,), dtype=np.int32),
                topk_weight=np.zeros((topk,), dtype=np.float32),
                topk_distance=np.full((topk,), np.inf, dtype=np.float32),
                group_id=-1,
                speed_bin=-1,
                progress_bin=-1,
                plan_temp=None,
                plan_spat=None,
            )

        plan_temp = _interp_trajectory_timestep(np.asarray(plan_temp, dtype=np.float32)[None], self.fut_ts)[0]
        plan_spat = _interp_trajectory_timestep(np.asarray(plan_spat, dtype=np.float32)[None], self.fut_ts)[0]

        temp_dist = self._temp_distance(plan_temp)
        spat_dist = self._spat_distance(plan_spat, w_end=w_end)
        distance = w_temp * temp_dist + w_spat * spat_dist

        topk_idx = np.argsort(distance)[:topk].astype(np.int32)
        topk_distance = distance[topk_idx].astype(np.float32)
        inv_temp = max(float(temperature), 1e-4)
        logits = -topk_distance / inv_temp
        logits = logits - np.max(logits)
        topk_weight = np.exp(logits).astype(np.float32)
        topk_weight = topk_weight / max(np.sum(topk_weight), 1e-8)

        d1 = float(topk_distance[0])
        valid = bool(d1 < abs_threshold)
        best_idx = int(topk_idx[0])
        return TeacherMatchResult(
            valid=valid,
            topk_idx=topk_idx,
            topk_weight=topk_weight,
            topk_distance=topk_distance,
            group_id=int(self.group_id[best_idx]) if valid else -1,
            speed_bin=int(self.speed_bin[best_idx]) if valid else -1,
            progress_bin=int(self.progress_bin[best_idx]) if valid else -1,
            plan_temp=plan_temp,
            plan_spat=plan_spat,
        )
