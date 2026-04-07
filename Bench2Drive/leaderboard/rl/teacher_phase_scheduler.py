"""
Scaffolding for staged teacher handoff / surpass-teacher automation.

This module is intentionally preparation-only:

- it does not change live training behavior by itself
- it does not yet wire into the trainer loop
- it defines the phase model, thresholds, rolling-window stats, and promotion logic

Planned trainer integration:

1. collect rolling-window metrics every fixed check interval
2. call `TeacherPhaseController.maybe_advance(stats)`
3. log the returned decision and the current phase
4. apply phase-specific overrides to:
   - rollout teacher mix
   - temp/spat distill multipliers
   - optional Q-vs-teacher bonus enablement
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class TeacherTrainingPhase(str, Enum):
    TEACHER_GUIDED = "teacher_guided"
    TEACHER_SHADOW = "teacher_shadow"
    AUTONOMOUS_HANDOFF = "autonomous_handoff"
    SURPASS_TEACHER = "surpass_teacher"


@dataclass
class TeacherPhaseOverrides:
    rollout_teacher_mix_force: Optional[float]
    distill_temp_multiplier: float
    distill_spat_multiplier: float
    enable_q_teacher_advantage: bool


@dataclass
class TeacherPhaseThresholds:
    check_interval_steps: int = 1000
    required_consecutive_checks: int = 3

    min_step_for_teacher_shadow: int = 20000
    min_step_for_autonomous_handoff: int = 50000
    min_step_for_surpass_teacher: int = 500000

    min_replay_size_for_teacher_shadow: int = 20000
    critic_q_loss_ema_max: float = 2.0
    critic_q_loss_cv_max: float = 0.35
    q_value_cv_max: float = 0.50

    actor_rollout_ratio_min: float = 0.70
    median_route_progress_min: float = 0.50
    collision_stuck_rate_max: float = 0.40

    high_confidence_temp_threshold: float = 0.70
    teacher_gap_sample_count_min: int = 256
    median_q_gap_high_conf_min: float = 0.0
    positive_q_gap_rate_high_conf_min: float = 0.55


@dataclass
class TeacherPhaseControllerConfig:
    thresholds: TeacherPhaseThresholds = field(default_factory=TeacherPhaseThresholds)
    overrides: Dict[TeacherTrainingPhase, TeacherPhaseOverrides] = field(
        default_factory=lambda: {
            TeacherTrainingPhase.TEACHER_GUIDED: TeacherPhaseOverrides(
                rollout_teacher_mix_force=None,
                distill_temp_multiplier=1.0,
                distill_spat_multiplier=1.0,
                enable_q_teacher_advantage=False,
            ),
            TeacherTrainingPhase.TEACHER_SHADOW: TeacherPhaseOverrides(
                rollout_teacher_mix_force=None,
                distill_temp_multiplier=1.0,
                distill_spat_multiplier=1.0,
                enable_q_teacher_advantage=False,
            ),
            TeacherTrainingPhase.AUTONOMOUS_HANDOFF: TeacherPhaseOverrides(
                rollout_teacher_mix_force=0.0,
                distill_temp_multiplier=0.30,
                distill_spat_multiplier=0.15,
                enable_q_teacher_advantage=False,
            ),
            TeacherTrainingPhase.SURPASS_TEACHER: TeacherPhaseOverrides(
                rollout_teacher_mix_force=0.0,
                distill_temp_multiplier=0.10,
                distill_spat_multiplier=0.05,
                enable_q_teacher_advantage=True,
            ),
        }
    )


@dataclass
class TeacherPhaseWindowStats:
    total_step: int
    replay_size: int

    critic_q_loss_ema: float
    critic_q_loss_cv: float
    q_value_cv: float

    actor_rollout_ratio_recent: float
    median_route_progress_recent: float
    collision_rate_recent: float
    stuck_rate_recent: float

    teacher_gap_sample_count: int
    median_q_gap_high_conf: float
    positive_q_gap_rate_high_conf: float


@dataclass
class TeacherPhaseDecision:
    phase: TeacherTrainingPhase
    changed: bool
    reasons: List[str]
    overrides: TeacherPhaseOverrides


class TeacherPhaseController:
    """Stateful promotion logic for staged teacher handoff."""

    _ORDER = (
        TeacherTrainingPhase.TEACHER_GUIDED,
        TeacherTrainingPhase.TEACHER_SHADOW,
        TeacherTrainingPhase.AUTONOMOUS_HANDOFF,
        TeacherTrainingPhase.SURPASS_TEACHER,
    )

    def __init__(self, config: Optional[TeacherPhaseControllerConfig] = None):
        self.config = config or TeacherPhaseControllerConfig()
        self.phase = TeacherTrainingPhase.TEACHER_GUIDED
        self._consecutive_passes = 0

    def current_overrides(self) -> TeacherPhaseOverrides:
        return self.config.overrides[self.phase]

    def maybe_advance(self, stats: TeacherPhaseWindowStats) -> TeacherPhaseDecision:
        reasons: List[str] = []
        next_phase = self._next_phase(self.phase)
        if next_phase is None:
            return TeacherPhaseDecision(
                phase=self.phase,
                changed=False,
                reasons=["already_at_final_phase"],
                overrides=self.current_overrides(),
            )

        passed = False
        if next_phase == TeacherTrainingPhase.TEACHER_SHADOW:
            passed, reasons = self._can_enter_teacher_shadow(stats)
        elif next_phase == TeacherTrainingPhase.AUTONOMOUS_HANDOFF:
            passed, reasons = self._can_enter_autonomous_handoff(stats)
        elif next_phase == TeacherTrainingPhase.SURPASS_TEACHER:
            passed, reasons = self._can_enter_surpass_teacher(stats)

        if passed:
            self._consecutive_passes += 1
        else:
            self._consecutive_passes = 0

        if self._consecutive_passes >= self.config.thresholds.required_consecutive_checks:
            self.phase = next_phase
            self._consecutive_passes = 0
            return TeacherPhaseDecision(
                phase=self.phase,
                changed=True,
                reasons=[f"promoted_to:{self.phase.value}", *reasons],
                overrides=self.current_overrides(),
            )

        return TeacherPhaseDecision(
            phase=self.phase,
            changed=False,
            reasons=reasons,
            overrides=self.current_overrides(),
        )

    @classmethod
    def _next_phase(cls, phase: TeacherTrainingPhase) -> Optional[TeacherTrainingPhase]:
        try:
            idx = cls._ORDER.index(phase)
        except ValueError:
            return None
        if idx + 1 >= len(cls._ORDER):
            return None
        return cls._ORDER[idx + 1]

    def _critic_stable(self, stats: TeacherPhaseWindowStats) -> bool:
        t = self.config.thresholds
        return (
            stats.replay_size >= t.min_replay_size_for_teacher_shadow
            and stats.critic_q_loss_ema < t.critic_q_loss_ema_max
            and stats.critic_q_loss_cv < t.critic_q_loss_cv_max
            and abs(stats.q_value_cv) < t.q_value_cv_max
        )

    def _actor_self_sufficient(self, stats: TeacherPhaseWindowStats) -> bool:
        t = self.config.thresholds
        return (
            stats.actor_rollout_ratio_recent >= t.actor_rollout_ratio_min
            and stats.median_route_progress_recent >= t.median_route_progress_min
            and (stats.collision_rate_recent + stats.stuck_rate_recent) <= t.collision_stuck_rate_max
        )

    def _q_gap_ready(self, stats: TeacherPhaseWindowStats) -> bool:
        t = self.config.thresholds
        return (
            stats.teacher_gap_sample_count >= t.teacher_gap_sample_count_min
            and stats.median_q_gap_high_conf > t.median_q_gap_high_conf_min
            and stats.positive_q_gap_rate_high_conf >= t.positive_q_gap_rate_high_conf_min
        )

    def _can_enter_teacher_shadow(self, stats: TeacherPhaseWindowStats):
        reasons = []
        if stats.total_step < self.config.thresholds.min_step_for_teacher_shadow:
            reasons.append("min_step_not_met")
            return False, reasons
        if not self._critic_stable(stats):
            reasons.append("critic_not_stable")
            return False, reasons
        reasons.append("critic_stable")
        return True, reasons

    def _can_enter_autonomous_handoff(self, stats: TeacherPhaseWindowStats):
        reasons = []
        if stats.total_step < self.config.thresholds.min_step_for_autonomous_handoff:
            reasons.append("min_step_not_met")
            return False, reasons
        if not self._critic_stable(stats):
            reasons.append("critic_not_stable")
            return False, reasons
        if not self._actor_self_sufficient(stats):
            reasons.append("actor_not_self_sufficient")
            return False, reasons
        reasons.extend(["critic_stable", "actor_self_sufficient"])
        return True, reasons

    def _can_enter_surpass_teacher(self, stats: TeacherPhaseWindowStats):
        reasons = []
        if stats.total_step < self.config.thresholds.min_step_for_surpass_teacher:
            reasons.append("min_step_not_met")
            return False, reasons
        if not self._critic_stable(stats):
            reasons.append("critic_not_stable")
            return False, reasons
        if not self._q_gap_ready(stats):
            reasons.append("q_gap_not_ready")
            return False, reasons
        reasons.extend(["critic_stable", "q_gap_ready"])
        return True, reasons
