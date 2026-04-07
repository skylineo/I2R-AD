#!/usr/bin/env python3
"""Smoke tests for replay resume compatibility checks."""

import os
import sys
import tempfile


BENCH2DRIVE_ROOT = "/home/tmp2/Bench2Drive"
if BENCH2DRIVE_ROOT not in sys.path:
    sys.path.insert(0, BENCH2DRIVE_ROOT)
leaderboard_root = os.path.join(BENCH2DRIVE_ROOT, "leaderboard")
if leaderboard_root not in sys.path:
    sys.path.insert(0, leaderboard_root)

from rl.replay import FeatureReplayBuffer
from rl.replay_teacher_experiment import TeacherFeatureReplayBuffer


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def assert_false(value: bool, message: str) -> None:
    if value:
        raise AssertionError(message)


def main() -> None:
    state_shape = (21,)
    actor_base_shape = (256,)
    critic_bev_shape = (32, 32, 8)
    trajectory_shape = (6, 2)

    with tempfile.TemporaryDirectory(prefix="replay_resume_smoke_") as tmpdir:
        feature_dir = os.path.join(tmpdir, "feature")
        teacher_dir = os.path.join(tmpdir, "teacher")

        replay = FeatureReplayBuffer(
            capacity=8,
            state_shape=state_shape,
            actor_base_shape=actor_base_shape,
            critic_bev_shape=critic_bev_shape,
            trajectory_shape=trajectory_shape,
            mmap_dir=feature_dir,
        )
        replay.training_signature = "feature_sig"
        feature_state = replay.state_dict()
        assert_true(replay.load_state_dict(dict(feature_state)), "feature replay should load its own state")
        assert_false(
            replay.load_state_dict({**feature_state, "training_signature": "other_sig"}),
            "feature replay should reject training-signature mismatch",
        )
        assert_false(
            replay.load_state_dict({**feature_state, "trajectory_shape": (5, 2)}),
            "feature replay should reject trajectory-shape mismatch",
        )

        teacher_replay = TeacherFeatureReplayBuffer(
            capacity=8,
            state_shape=state_shape,
            actor_base_shape=actor_base_shape,
            critic_bev_shape=critic_bev_shape,
            trajectory_shape=trajectory_shape,
            teacher_topk=4,
            mmap_dir=teacher_dir,
        )
        teacher_replay.training_signature = "teacher_sig"
        teacher_state = teacher_replay.state_dict()
        assert_true(
            teacher_replay.load_state_dict(dict(teacher_state)),
            "teacher replay should load its own state",
        )
        assert_false(
            teacher_replay.load_state_dict({**teacher_state, "training_signature": "other_sig"}),
            "teacher replay should reject training-signature mismatch",
        )
        assert_false(
            teacher_replay.load_state_dict({**teacher_state, "actor_base_shape": (128,)}),
            "teacher replay should reject actor-base-shape mismatch",
        )
        assert_false(
            teacher_replay.load_state_dict({**teacher_state, "teacher_topk": 8}),
            "teacher replay should reject teacher_topk mismatch",
        )

    print("replay resume smoke tests passed")


if __name__ == "__main__":
    main()
