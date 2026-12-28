from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


CANONICAL_ACTIONS = (
    "continue_robot_grasp",
    "carry_to_place",
    "wait_for_target",
    "delegate_to_human",
)


@dataclass
class TargetRecord:
    target_id: str
    color: str
    position: np.ndarray
    velocity: np.ndarray
    owner: str = "robot"          # "robot" | "human"
    phase: str = "on_table"       # "on_table" | "robot_attached" | "robot_completed" | "human_reserved" | "human_attached" | "human_completed" | "missed"
    visible: bool = True
    proposal_at: float | None = None
    accepted_at: float | None = None
    lease_expired_reported: bool = False


class TargetOwnershipLedger:
    """Explicit target-ownership & human-takeover lifecycle ledger.

    Never removes a target or increments human_completed merely when delegation
    is proposed. Strictly separates:
      proposed -> accepted (human_reserved) -> human_attached -> human_completed
    and handles explicit refusal/cancellation (returning ownership to robot).
    """

    def __init__(
        self,
        offer_expiry_s: float = 2.0,
        reserved_lease_s: float = 4.5,
        human_grasp_radius_m: float = 0.065,
        human_collection_y_threshold: float = -1.36,
        human_collection_z_min: float = 0.26,
    ) -> None:
        self.offer_expiry_s = float(offer_expiry_s)
        self.reserved_lease_s = float(reserved_lease_s)
        self.human_grasp_radius_m = float(human_grasp_radius_m)
        self.human_collection_y_threshold = float(human_collection_y_threshold)
        self.human_collection_z_min = float(human_collection_z_min)
        self.targets: dict[str, TargetRecord] = {}
        self.events: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {
            "delegations_proposed": 0,
            "delegations_accepted": 0,
            "delegations_rejected": 0,
            "delegations_cancelled": 0,
            "human_attached": 0,
            "human_completed": 0,
            "robot_attached": 0,
            "robot_completed": 0,
            "missed": 0,
            "lease_expired": 0,
            "offer_expired": 0,
        }

    def add_target(self, target_id: str, color: str, position: np.ndarray, velocity: np.ndarray) -> None:
        self.targets[target_id] = TargetRecord(
            target_id=target_id,
            color=color,
            position=np.asarray(position, dtype=float).copy(),
            velocity=np.asarray(velocity, dtype=float).copy(),
        )

    def _log(self, kind: str, target_id: str, t: float, **extra: Any) -> None:
        self.events.append({"kind": kind, "target_id": target_id, "time_s": float(t), **extra})
        if kind in self.counts:
            self.counts[kind] += 1

    def propose_delegation(self, target_id: str, t: float, human_available: bool, reason: str = "semantic") -> bool:
        rec = self.targets.get(target_id)
        if rec is None or not human_available or rec.phase != "on_table" or rec.owner != "robot":
            return False
        if rec.proposal_at is not None:
            return False  # idempotent while offer is pending
        rec.proposal_at = float(t)
        self._log("delegations_proposed", target_id, t, reason=reason)
        return True

    def human_accept(self, target_id: str, t: float, human_available: bool) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or not human_available or rec.proposal_at is None or rec.owner != "robot" or rec.phase != "on_table":
            if rec is not None:
                self._log("delegations_rejected", target_id, t, reason="unavailable_or_no_pending_offer")
            return False
        rec.owner = "human"
        rec.phase = "human_reserved"
        rec.accepted_at = float(t)
        rec.lease_expired_reported = False
        self._log("delegations_accepted", target_id, t)
        return True

    def human_reject(self, target_id: str, t: float, reason: str = "human_declined") -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.proposal_at is None or rec.owner != "robot":
            return False
        rec.proposal_at = None
        self._log("delegations_rejected", target_id, t, reason=reason)
        return True

    def human_cancel(self, target_id: str, t: float, reason: str = "human_withdrew") -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "human" or rec.phase != "human_reserved":
            return False
        rec.owner = "robot"
        rec.phase = "on_table"
        rec.proposal_at = None
        rec.accepted_at = None
        rec.lease_expired_reported = False
        self._log("delegations_cancelled", target_id, t, reason=reason)
        return True

    def human_try_attach(self, target_id: str, t: float, workpoint: np.ndarray, human_available: bool) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or not human_available or rec.owner != "human" or rec.phase != "human_reserved":
            return False
        if float(np.linalg.norm(np.asarray(workpoint, float) - rec.position)) > self.human_grasp_radius_m:
            return False
        rec.phase = "human_attached"
        rec.velocity = np.zeros(3, dtype=float)
        rec.position = np.asarray(workpoint, float).copy()
        self._log("human_attached", target_id, t)
        return True

    def robot_attach(self, target_id: str, t: float) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "robot" or rec.phase != "on_table":
            return False
        rec.phase = "robot_attached"
        rec.proposal_at = None
        rec.velocity = np.zeros(3, dtype=float)
        self._log("robot_attached", target_id, t)
        return True

    def robot_complete(self, target_id: str, t: float, place_pos: np.ndarray) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.phase != "robot_attached":
            return False
        rec.phase = "robot_completed"
        rec.visible = False
        rec.position = np.asarray(place_pos, float).copy()
        self._log("robot_completed", target_id, t)
        return True

    def tick(
        self,
        t: float,
        dt: float,
        human_workpoint: np.ndarray,
        robot_ee: np.ndarray,
        carry_offset: np.ndarray,
        conveyor_exit_x: float,
        hold_target_id: str | None = None,
    ) -> None:
        wp = np.asarray(human_workpoint, dtype=float)
        ee = np.asarray(robot_ee, dtype=float)
        for tid, rec in self.targets.items():
            if rec.phase == "on_table":
                if tid != hold_target_id:
                    rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    self._log("missed", tid, t)
                    continue
                if rec.owner == "robot" and rec.proposal_at is not None and (t - rec.proposal_at) > self.offer_expiry_s:
                    rec.proposal_at = None
                    self._log("offer_expired", tid, t)
            elif rec.phase == "human_reserved":
                # Reserved target stays stationary or slows down as human reaches for it
                rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    self._log("missed", tid, t)
                    continue
                if rec.accepted_at is not None and (t - rec.accepted_at) > self.reserved_lease_s and not rec.lease_expired_reported:
                    rec.lease_expired_reported = True
                    self._log("lease_expired", tid, t, reason="keep_human_owner_until_explicit_cancel")
            elif rec.phase == "human_attached":
                rec.position = wp.copy()
                if wp[1] <= self.human_collection_y_threshold and wp[2] >= self.human_collection_z_min:
                    rec.phase = "human_completed"
                    rec.visible = False
                    self._log("human_completed", tid, t)
            elif rec.phase == "robot_attached":
                rec.position = ee + carry_offset

    def available_robot_targets(self) -> list[TargetRecord]:
        return [
            rec for rec in self.targets.values()
            if rec.owner == "robot" and rec.phase == "on_table" and rec.visible
        ]

    def active_human_targets(self) -> list[TargetRecord]:
        return [
            rec for rec in self.targets.values()
            if rec.owner == "human" and rec.phase in {"human_reserved", "human_attached"}
        ]

    def all_resolved(self) -> bool:
        return all(rec.phase in {"robot_completed", "human_completed", "missed"} for rec in self.targets.values())

    def snapshot(self) -> dict[str, Any]:
        return {
            tid: {
                "color": r.color,
                "owner": r.owner,
                "phase": r.phase,
                "visible": r.visible,
                "position": np.round(r.position, 4).tolist(),
            }
            for tid, r in self.targets.items()
        }


@dataclass
class GateResult:
    raw_action: str
    authorized_action: str
    reason: str
    overridden: bool
    stale_blocked: bool = False
    confirm_streak: int = 0


class BoundedSemanticGate:
    """Asynchronous target-bound lease & hysteresis authority gate (fail-closed)."""

    def __init__(
        self,
        delegate_min_confidence: float = 0.85,
        max_result_age_s: float = 0.80,
        delegate_confirm_count: int = 2,
    ) -> None:
        self.delegate_min_confidence = float(delegate_min_confidence)
        self.max_result_age_s = float(max_result_age_s)
        self.delegate_confirm_count = max(1, int(delegate_confirm_count))
        self._last_key: tuple[str, str] | None = None
        self._last_result_time: float | None = None
        self._streak: int = 0
        self.stats: dict[str, int] = {
            "total_checks": 0,
            "stale_or_future_blocked": 0,
            "target_mismatch_blocked": 0,
            "human_owner_blocked": 0,
            "busy_human_blocked": 0,
            "low_confidence_blocked": 0,
            "hysteresis_held": 0,
            "delegation_authorized": 0,
            "phase_mismatch_blocked": 0,
        }

    def reset(self) -> None:
        self._last_key = None
        self._last_result_time = None
        self._streak = 0
        for k in self.stats:
            self.stats[k] = 0

    def authorize(
        self,
        *,
        raw_action: str,
        confidence: float,
        result_time_s: float,
        now_s: float,
        result_target_id: str | None,
        current_target_id: str | None,
        target_owner: str,
        carrying_confirmed: bool,
        human_available: bool,
    ) -> GateResult:
        self.stats["total_checks"] += 1

        def _wait(reason: str, stat_key: str | None = None, reset_streak: bool = True, stale: bool = False) -> GateResult:
            if stat_key and stat_key in self.stats:
                self.stats[stat_key] += 1
            if reset_streak:
                self._last_key = None
                self._streak = 0
                self._last_result_time = None
            return GateResult(
                raw_action=raw_action,
                authorized_action="wait_for_target",
                reason=reason,
                overridden=(raw_action != "wait_for_target"),
                stale_blocked=stale,
                confirm_streak=self._streak,
            )

        # 1) Freshness & causal monotonicity check
        if result_time_s > now_s + 1e-8 or (now_s - result_time_s) > self.max_result_age_s:
            return _wait("stale_or_future_result", "stale_or_future_blocked", stale=True)

        # 2) Carrying phase priority check (never drop or delegate a held object)
        if carrying_confirmed:
            if raw_action != "carry_to_place":
                self.stats["phase_mismatch_blocked"] += 1
                self._last_key = None
                self._streak = 0
                return GateResult(raw_action, "carry_to_place", "holding_requires_carry", True)
            return GateResult(raw_action, "carry_to_place", "valid_carry", False)
        if raw_action == "carry_to_place":
            return _wait("carry_without_holding", "phase_mismatch_blocked")

        # 3) Target identity & ownership checks
        if current_target_id is None:
            return _wait("no_robot_target")
        if result_target_id != current_target_id:
            return _wait("target_id_mismatch", "target_mismatch_blocked")
        if target_owner == "human":
            return _wait("target_already_owned_by_human", "human_owner_blocked")

        # 4) Delegation authority gate (confidence + human availability + hysteresis)
        if raw_action == "delegate_to_human":
            if not human_available:
                return _wait("human_unavailable", "busy_human_blocked")
            if confidence < self.delegate_min_confidence:
                return _wait("low_delegate_confidence", "low_confidence_blocked")

            key = (raw_action, current_target_id)
            if self._last_result_time is not None and result_time_s <= self._last_result_time + 1e-9:
                # Duplicate cached result cannot advance confirmation streak
                if self._streak >= self.delegate_confirm_count:
                    self.stats["delegation_authorized"] += 1
                    return GateResult(raw_action, raw_action, "delegate_authorized_cached_confirmed", False, confirm_streak=self._streak)
                return _wait("duplicate_result_cannot_advance_streak", "hysteresis_held", reset_streak=False)

            contiguous = self._last_result_time is not None and (result_time_s - self._last_result_time) <= self.max_result_age_s
            self._streak = (self._streak + 1) if (self._last_key == key and contiguous) else 1
            self._last_key = key
            self._last_result_time = float(result_time_s)

            if self._streak < self.delegate_confirm_count:
                self.stats["hysteresis_held"] += 1
                return GateResult(
                    raw_action,
                    "wait_for_target",
                    f"delegate_hysteresis_pending_{self._streak}_of_{self.delegate_confirm_count}",
                    True,
                    confirm_streak=self._streak,
                )
            self.stats["delegation_authorized"] += 1
            return GateResult(raw_action, raw_action, "delegate_proposal_authorized", False, confirm_streak=self._streak)

        self._last_key = None
        self._streak = 0
        self._last_result_time = float(result_time_s)
        return GateResult(raw_action, raw_action, "permission_valid", False)


class DelegationWaitState:
    """Implements 'if already at verified wait pose after delegation, wait directly without redundant reset'."""

    def __init__(
        self,
        reset_position: np.ndarray,
        wait_pose_tolerance_m: float = 0.035,
        stationary_joint_speed_rad_s: float = 0.05,
    ) -> None:
        self.reset_position = np.asarray(reset_position, dtype=float)
        self.wait_pose_tolerance_m = float(wait_pose_tolerance_m)
        self.stationary_joint_speed_rad_s = float(stationary_joint_speed_rad_s)
        self.redundant_resets_avoided: int = 0
        self.resets_triggered_after_delegation: int = 0

    def is_at_wait_pose(self, ee_position: np.ndarray, qd: np.ndarray) -> bool:
        dist = float(np.linalg.norm(np.asarray(ee_position, float) - self.reset_position))
        max_qd = float(np.max(np.abs(np.asarray(qd, float))))
        return dist <= self.wait_pose_tolerance_m and max_qd <= self.stationary_joint_speed_rad_s

    def post_delegation_stage(self, ee_position: np.ndarray, qd: np.ndarray, has_alternate_robot_target: bool) -> str:
        """Return next robot execution stage after delegating current target."""
        if has_alternate_robot_target:
            return "pre_grasp"
        if self.is_at_wait_pose(ee_position, qd):
            self.redundant_resets_avoided += 1
            return "waiting_after_delegation"
        self.resets_triggered_after_delegation += 1
        return "reset"
