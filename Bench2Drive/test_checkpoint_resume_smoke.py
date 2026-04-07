#!/usr/bin/env python3
"""Smoke tests for checkpoint + replay restore helpers."""

import os
import sys
import tempfile
from pathlib import Path

import torch


BENCH2DRIVE_ROOT = "/home/tmp2/Bench2Drive"
if BENCH2DRIVE_ROOT not in sys.path:
    sys.path.insert(0, BENCH2DRIVE_ROOT)
leaderboard_root = os.path.join(BENCH2DRIVE_ROOT, "leaderboard")
if leaderboard_root not in sys.path:
    sys.path.insert(0, leaderboard_root)

from rl.replay import FeatureReplayBuffer
from rl.replay_teacher_experiment import TeacherFeatureReplayBuffer
from stable_train_vad_sac import build_training_checkpoint as build_main_checkpoint
from stable_train_vad_sac import restore_replay_state as restore_main_replay_state
from stable_train_vad_sac_teacher_experiment import build_training_checkpoint as build_teacher_checkpoint
from stable_train_vad_sac_teacher_experiment import restore_replay_state as restore_teacher_replay_state


class DummyAgent:
    def state_dict(self):
        return {"weight": torch.tensor([1.0])}


class DummyLogger:
    def __init__(self):
        self.lines = []

    def log(self, message: str, level: str = "INFO"):
        self.lines.append((level, message))


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def assert_equal(lhs, rhs, message: str) -> None:
    if lhs != rhs:
        raise AssertionError(f"{message}: expected {rhs!r}, found {lhs!r}")


def _make_feature_replay(tmpdir: str, signature: str) -> FeatureReplayBuffer:
    replay = FeatureReplayBuffer(
        capacity=8,
        state_shape=(21,),
        actor_base_shape=(256,),
        critic_bev_shape=(32, 32, 8),
        trajectory_shape=(6, 2),
        mmap_dir=tmpdir,
    )
    replay.training_signature = signature
    return replay


def _make_teacher_replay(tmpdir: str, signature: str) -> TeacherFeatureReplayBuffer:
    replay = TeacherFeatureReplayBuffer(
        capacity=8,
        state_shape=(21,),
        actor_base_shape=(256,),
        critic_bev_shape=(32, 32, 8),
        trajectory_shape=(6, 2),
        teacher_topk=4,
        mmap_dir=tmpdir,
    )
    replay.training_signature = signature
    return replay


def _prime_replay_state(replay, ptr: int, size: int, buffer_state_path: Path):
    replay.ptr = ptr
    replay.size = size
    replay.save_state(str(buffer_state_path))


def exercise_feature_checkpoint_restore() -> None:
    logger = DummyLogger()
    agent = DummyAgent()
    with tempfile.TemporaryDirectory(prefix="checkpoint_resume_feature_") as tmpdir:
        buffer_state_path = Path(tmpdir) / "buffer_state.npy"
        replay = _make_feature_replay(os.path.join(tmpdir, "source"), signature="feature_sig")
        _prime_replay_state(replay, ptr=3, size=3, buffer_state_path=buffer_state_path)

        checkpoint = build_main_checkpoint(agent, replay, total_step=123, total_episode=7, training_signature="feature_sig")
        assert_equal(checkpoint["step"], 123, "checkpoint step should round-trip")
        assert_equal(checkpoint["episode"], 7, "checkpoint episode should round-trip")

        restored_from_disk = _make_feature_replay(os.path.join(tmpdir, "restored_disk"), signature="feature_sig")
        assert_true(
            restore_main_replay_state(restored_from_disk, buffer_state_path, checkpoint, logger),
            "feature replay should restore from buffer_state.npy",
        )
        assert_equal(restored_from_disk.ptr, 3, "feature replay ptr should restore from disk state")
        assert_equal(len(restored_from_disk), 3, "feature replay size should restore from disk state")

        buffer_state_path.unlink()
        restored_from_checkpoint = _make_feature_replay(os.path.join(tmpdir, "restored_ckpt"), signature="feature_sig")
        assert_true(
            restore_main_replay_state(restored_from_checkpoint, buffer_state_path, checkpoint, logger),
            "feature replay should restore from checkpoint replay_state fallback",
        )
        assert_equal(restored_from_checkpoint.ptr, 3, "feature replay ptr should restore from checkpoint metadata")
        assert_equal(len(restored_from_checkpoint), 3, "feature replay size should restore from checkpoint metadata")


def exercise_teacher_checkpoint_restore() -> None:
    logger = DummyLogger()
    agent = DummyAgent()
    with tempfile.TemporaryDirectory(prefix="checkpoint_resume_teacher_") as tmpdir:
        buffer_state_path = Path(tmpdir) / "buffer_state.npy"
        replay = _make_teacher_replay(os.path.join(tmpdir, "source"), signature="teacher_sig")
        _prime_replay_state(replay, ptr=5, size=5, buffer_state_path=buffer_state_path)

        checkpoint = build_teacher_checkpoint(agent, replay, total_step=321, total_episode=11, training_signature="teacher_sig")
        assert_equal(checkpoint["step"], 321, "teacher checkpoint step should round-trip")
        assert_equal(checkpoint["episode"], 11, "teacher checkpoint episode should round-trip")

        restored_from_disk = _make_teacher_replay(os.path.join(tmpdir, "restored_disk"), signature="teacher_sig")
        assert_true(
            restore_teacher_replay_state(restored_from_disk, buffer_state_path, checkpoint, logger),
            "teacher replay should restore from buffer_state.npy",
        )
        assert_equal(restored_from_disk.ptr, 5, "teacher replay ptr should restore from disk state")
        assert_equal(len(restored_from_disk), 5, "teacher replay size should restore from disk state")

        buffer_state_path.unlink()
        restored_from_checkpoint = _make_teacher_replay(os.path.join(tmpdir, "restored_ckpt"), signature="teacher_sig")
        assert_true(
            restore_teacher_replay_state(restored_from_checkpoint, buffer_state_path, checkpoint, logger),
            "teacher replay should restore from checkpoint replay_state fallback",
        )
        assert_equal(restored_from_checkpoint.ptr, 5, "teacher replay ptr should restore from checkpoint metadata")
        assert_equal(len(restored_from_checkpoint), 5, "teacher replay size should restore from checkpoint metadata")


def main() -> None:
    exercise_feature_checkpoint_restore()
    exercise_teacher_checkpoint_restore()
    print("checkpoint resume smoke tests passed")


if __name__ == "__main__":
    main()
