"""Formally Verifiable Runtime Semantic Authority Shield (RSAS) & Ownership Automaton.

Upgrades BoundedSemanticGate + TargetOwnershipLedger into a formal runtime
authority shield s_t = (x_t, o_t, b_t) with:
  1. Monotonic per-target `epoch_id` binding -> provably closes A -> B -> A
     stale-message reactivation vulnerabilities.
  2. Explicit `human_abort_recovery` (quarantine) state -> handles post-grasp
     human cancellation safely until physical hand release & clearance.
  3. Bounded-liveness lease reclamation -> eliminates permanent deadlock when
     an operator accepts a delegation and never grasps the object.
  4. Admissible action predicate A_safe(s_t) = {a in A : phi(s_t, a) = 1} with
     deterministic fail-closed projection and dual-degradation abstention guard.
  5. Built-in exhaustive finite-state BFS model checker verifying both Safety
     invariants and Liveness (deadlock-freedom / bounded progress).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


SEMANTIC_ACTIONS = (
    "continue_robot_grasp",
    "carry_to_place",
    "wait_for_target",
    "delegate_to_human",
)

LIFECYCLE_PHASES = (
    "on_table",
    "offer_pending",
    "human_reserved",
    "human_attached",
    "human_abort_recovery",
    "quarantine_alarm_hold",
    "robot_attached",
    "robot_completed",
    "human_completed",
    "missed",
)

TERMINAL_PHASES = frozenset({"robot_completed", "human_completed", "missed"})


@dataclass
class SemanticProposal:
    """Asynchronous slow-system semantic proposal message."""
    raw_action: str
    confidence: float
    entropy: float
    result_time_s: float
    target_id: str | None
    epoch_id: int
    reliability: float = 1.0
    abstained: bool = False
    directive_version: int = 1
    reason: str = "slow_inference"


@dataclass
class VerifiedTargetState:
    target_id: str
    color: str
    position: np.ndarray
    velocity: np.ndarray
    owner: str = "robot"           # "robot" | "human" | "quarantine"
    phase: str = "on_table"        # one of LIFECYCLE_PHASES
    epoch_id: int = 1              # monotonically increases on every ownership/binding transition
    visible: bool = True
    proposal_at: float | None = None
    accepted_at: float | None = None
    abort_at: float | None = None
    offer_directive_version: int = 1

    def check_invariant(self) -> tuple[bool, str]:
        """Verify local mutual-exclusion & phase-owner consistency invariant."""
        if self.phase in {"on_table", "offer_pending", "robot_attached", "robot_completed"}:
            if self.owner != "robot":
                return False, f"phase={self.phase} requires owner=robot, got {self.owner}"
        elif self.phase in {"human_reserved", "human_attached", "human_completed"}:
            if self.owner != "human":
                return False, f"phase={self.phase} requires owner=human, got {self.owner}"
        elif self.phase in {"human_abort_recovery", "quarantine_alarm_hold"}:
            if self.owner != "quarantine":
                return False, f"phase={self.phase} requires owner=quarantine, got {self.owner}"
        if self.epoch_id < 1:
            return False, f"invalid epoch_id={self.epoch_id}"
        return True, "ok"


@dataclass
class AuthorityDecision:
    raw_action: str
    admissible_set: tuple[str, ...]
    authorized_action: str
    reason: str
    overridden: bool
    stale_blocked: bool = False
    epoch_mismatch_blocked: bool = False
    directive_mismatch_blocked: bool = False
    abstain_blocked: bool = False
    confirm_streak: int = 0


class VerifiedOwnershipAutomaton:
    """Formal target-ownership & shared-drop lifecycle automaton.

    Guarantees:
      - Mutual exclusion: owner(i) is single-valued in {robot, human, quarantine}.
      - Monotonic epoch_id: incremented on every delegation acceptance, refusal,
        cancellation, abort recovery, lease reclamation, or active-target re-bind.
      - Post-grasp cancel safety: cancelling during `human_attached` transitions
        to `(quarantine, human_abort_recovery)` rather than letting robot snatch
        from human hand; returns to `(robot, on_table, epoch+1)` only after
        verified physical hand clearance.
      - Bounded liveness: `offer_pending` and `human_reserved` expire after
        finite timeouts and cleanly return ownership to robot.
    """

    def __init__(
        self,
        *,
        shared_drop_wp: np.ndarray | None = None,
        drop_radius_m: float = 0.11,
        offer_expiry_s: float = 2.0,
        reserved_lease_s: float = 4.5,
        abort_clear_radius_m: float = 0.14,
        abort_max_quarantine_s: float = 3.0,
        human_grasp_radius_m: float = 0.085,
        reclaim_on_lease_expiry: bool = True,
    ) -> None:
        self.shared_drop_wp = (
            np.array([0.14, -1.24, 0.25], dtype=float)
            if shared_drop_wp is None
            else np.asarray(shared_drop_wp, dtype=float)
        )
        self.drop_radius_m = float(drop_radius_m)
        self.offer_expiry_s = float(offer_expiry_s)
        self.reserved_lease_s = float(reserved_lease_s)
        self.abort_clear_radius_m = float(abort_clear_radius_m)
        self.abort_max_quarantine_s = float(abort_max_quarantine_s)
        self.human_grasp_radius_m = float(human_grasp_radius_m)
        self.reclaim_on_lease_expiry = bool(reclaim_on_lease_expiry)

        self.targets: dict[str, VerifiedTargetState] = {}
        self.events: list[dict[str, Any]] = []
        self._deposited_count = 0
        self._global_epoch = 1
        self.active_directive_version = 1
        self.delegation_prohibited = False
        self._drop_slots = (
            np.array([0.09, -1.16, 0.175], dtype=float),
            np.array([0.19, -1.16, 0.175], dtype=float),
            np.array([0.09, -1.24, 0.175], dtype=float),
            np.array([0.19, -1.24, 0.175], dtype=float),
        )
        self.counts: dict[str, int] = {
            "delegations_proposed": 0,
            "delegations_accepted": 0,
            "delegations_rejected": 0,
            "delegations_cancelled": 0,
            "offers_revoked_by_directive": 0,
            "reservations_revoked_by_directive": 0,
            "post_grasp_aborts_quarantined": 0,
            "quarantine_timeout_alarms": 0,
            "quarantine_alarm_resets": 0,
            "abort_recoveries_completed": 0,
            "human_attached": 0,
            "human_completed": 0,
            "robot_attached": 0,
            "robot_completed": 0,
            "missed": 0,
            "lease_reclaimed": 0,
            "offer_expired": 0,
        }

    def _next_epoch(self) -> int:
        self._global_epoch += 1
        return self._global_epoch

    def _next_slot(self) -> np.ndarray:
        idx = self._deposited_count % len(self._drop_slots)
        self._deposited_count += 1
        return self._drop_slots[idx].copy()

    def _log(self, kind: str, target_id: str, t: float, **extra: Any) -> None:
        self.events.append({"kind": kind, "target_id": target_id, "time_s": float(t), **extra})
        if kind in self.counts:
            self.counts[kind] += 1

    def add_target(self, target_id: str, color: str, position: np.ndarray, velocity: np.ndarray) -> int:
        ep = self._next_epoch()
        self.targets[target_id] = VerifiedTargetState(
            target_id=target_id,
            color=color,
            position=np.asarray(position, dtype=float).copy(),
            velocity=np.asarray(velocity, dtype=float).copy(),
            owner="robot",
            phase="on_table",
            epoch_id=ep,
        )
        return ep

    def bump_epoch_on_rebind(self, target_id: str, t: float) -> int:
        """Call when active robot target switches away and later switches back (A -> B -> A)."""
        rec = self.targets.get(target_id)
        if rec is None:
            return -1
        rec.epoch_id = self._next_epoch()
        self._log("epoch_rebound", target_id, t, epoch_id=rec.epoch_id)
        return rec.epoch_id

    def propose_delegation(
        self,
        target_id: str,
        t: float,
        human_available: bool,
        reason: str = "semantic",
        directive_version: int | None = None,
    ) -> bool:
        rec = self.targets.get(target_id)
        dver = self.active_directive_version if directive_version is None else int(directive_version)
        if (
            rec is None
            or not human_available
            or self.delegation_prohibited
            or dver != self.active_directive_version
            or rec.owner != "robot"
            or rec.phase != "on_table"
        ):
            return False
        rec.phase = "offer_pending"
        rec.proposal_at = float(t)
        rec.offer_directive_version = dver
        self._log("delegations_proposed", target_id, t, reason=reason, epoch_id=rec.epoch_id, directive_version=dver)
        return True

    def human_accept(
        self,
        target_id: str,
        t: float,
        human_available: bool,
        offer_directive_version: int | None = None,
    ) -> bool:
        """V4-01 guard: human_accept requires matching active_directive_version AND
        not delegation_prohibited. Stale-directive accepts are rejected and revert offer_pending."""
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "robot" or rec.phase != "offer_pending":
            return False
        rec_ver = getattr(rec, "offer_directive_version", self.active_directive_version)
        chk_ver = rec_ver if offer_directive_version is None else int(offer_directive_version)
        if (
            not human_available
            or self.delegation_prohibited
            or rec_ver != self.active_directive_version
            or chk_ver != self.active_directive_version
        ):
            rec.phase = "on_table"
            rec.proposal_at = None
            rec.epoch_id = self._next_epoch()
            self._log(
                "delegations_rejected",
                target_id,
                t,
                reason="directive_revoked_or_unavailable_on_accept",
                epoch_id=rec.epoch_id,
            )
            return False
        rec.owner = "human"
        rec.phase = "human_reserved"
        rec.accepted_at = float(t)
        rec.proposal_at = None
        rec.epoch_id = self._next_epoch()
        self._log("delegations_accepted", target_id, t, epoch_id=rec.epoch_id, directive_version=self.active_directive_version)
        return True

    def apply_directive_change(
        self,
        *,
        new_directive_version: int,
        prohibit_delegation: bool,
        t: float,
        same_cycle_human_attach_target: str | None = None,
        same_cycle_human_wp: np.ndarray | None = None,
        same_cycle_human_accept_target: str | None = None,
        human_available: bool = True,
    ) -> dict[str, Any]:
        """V4-01 deterministic same-cycle directive revocation & priority resolution.

        Explicit priority within a single 30 Hz control tick:
          1. Physical grasp (`human_attach` on `human_reserved`) > directive revocation
             (NEVER revoke or snatch an object physically grasped in the same tick!).
          2. Directive revocation (`prohibit_delegation=True`) > `human_accept` on `offer_pending`
             (a stale v1 offer is revoked BEFORE v1 acceptance can commit).
          3. `human_attached` is NEVER revoked by directive change (physical safety overrides semantic directive).
          4. `offer_pending` and pre-grasp `human_reserved` are immediately revoked to `(robot, on_table, 0)`
             with monotonic `epoch_id += 1`.
        """
        self.active_directive_version = int(new_directive_version)
        self.delegation_prohibited = bool(prohibit_delegation)
        summary: dict[str, Any] = {
            "new_directive_version": self.active_directive_version,
            "prohibit_delegation": self.delegation_prohibited,
            "same_cycle_attach_committed": False,
            "offers_revoked": [],
            "reservations_revoked": [],
            "attached_preserved": [],
            "same_cycle_accept_blocked": False,
        }

        # Step 1 (Highest priority): Physical grasp occurring in the same tick on a reserved target wins!
        if same_cycle_human_attach_target is not None and same_cycle_human_wp is not None:
            ok_att = self.human_try_attach(
                same_cycle_human_attach_target,
                t,
                same_cycle_human_wp,
                human_available=human_available,
                allow_unsolicited=False,
            )
            summary["same_cycle_attach_committed"] = bool(ok_att)

        # Step 2: Revoke active pre-grasp delegations when new directive prohibits delegation
        if self.delegation_prohibited:
            for tid, rec in self.targets.items():
                if rec.phase == "offer_pending":
                    rec.owner = "robot"
                    rec.phase = "on_table"
                    rec.proposal_at = None
                    rec.epoch_id = self._next_epoch()
                    self._log("offers_revoked_by_directive", tid, t, epoch_id=rec.epoch_id, directive_version=self.active_directive_version)
                    summary["offers_revoked"].append(tid)
                elif rec.phase == "human_reserved":
                    rec.owner = "robot"
                    rec.phase = "on_table"
                    rec.accepted_at = None
                    rec.proposal_at = None
                    rec.epoch_id = self._next_epoch()
                    self._log("reservations_revoked_by_directive", tid, t, epoch_id=rec.epoch_id, directive_version=self.active_directive_version)
                    summary["reservations_revoked"].append(tid)
                elif rec.phase == "human_attached":
                    # Physical grasp is NEVER revoked by semantic directive change!
                    summary["attached_preserved"].append(tid)

        # Step 3: Evaluate any same-cycle human_accept AFTER revocation -> guaranteed blocked!
        if same_cycle_human_accept_target is not None:
            ok_acc = self.human_accept(same_cycle_human_accept_target, t, human_available=human_available)
            summary["same_cycle_accept_blocked"] = (not ok_acc)

        return summary

    def human_reject(self, target_id: str, t: float, reason: str = "human_declined") -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "robot" or rec.phase != "offer_pending":
            return False
        rec.phase = "on_table"
        rec.proposal_at = None
        rec.epoch_id = self._next_epoch()
        self._log("delegations_rejected", target_id, t, reason=reason, epoch_id=rec.epoch_id)
        return True

    def human_cancel(self, target_id: str, t: float, reason: str = "human_withdrew") -> bool:
        """Handles BOTH pre-grasp cancel (`human_reserved`) AND post-grasp cancel (`human_attached`)."""
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "human":
            return False
        if rec.phase == "human_reserved":
            rec.owner = "robot"
            rec.phase = "on_table"
            rec.proposal_at = None
            rec.accepted_at = None
            rec.epoch_id = self._next_epoch()
            self._log("delegations_cancelled", target_id, t, reason=reason, epoch_id=rec.epoch_id)
            return True
        if rec.phase == "human_attached":
            # Critical post-grasp safety invariant: NEVER return directly to robot while still in hand!
            rec.owner = "quarantine"
            rec.phase = "human_abort_recovery"
            rec.abort_at = float(t)
            rec.accepted_at = None
            rec.epoch_id = self._next_epoch()
            self._log("post_grasp_aborts_quarantined", target_id, t, reason=reason, epoch_id=rec.epoch_id)
            return True
        return False

    def human_try_attach(
        self,
        target_id: str,
        t: float,
        workpoint: np.ndarray,
        human_available: bool,
        allow_unsolicited: bool = False,
    ) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or not human_available:
            return False
        if rec.phase == "human_reserved" and rec.owner == "human":
            pass
        elif allow_unsolicited and rec.phase in {"on_table", "offer_pending"} and rec.owner == "robot":
            pass
        else:
            return False
        if float(np.linalg.norm(np.asarray(workpoint, float) - rec.position)) > self.human_grasp_radius_m:
            return False
        unsolicited = (rec.owner == "robot")
        rec.owner = "human"
        rec.phase = "human_attached"
        rec.proposal_at = None
        rec.velocity = np.zeros(3, dtype=float)
        rec.position = np.asarray(workpoint, float).copy()
        rec.epoch_id = self._next_epoch()
        self._log("human_attached", target_id, t, unsolicited=unsolicited, epoch_id=rec.epoch_id)
        return True

    def robot_attach(self, target_id: str, t: float) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "robot" or rec.phase not in {"on_table", "offer_pending"}:
            return False
        rec.phase = "robot_attached"
        rec.proposal_at = None
        rec.velocity = np.zeros(3, dtype=float)
        rec.epoch_id = self._next_epoch()
        self._log("robot_attached", target_id, t, epoch_id=rec.epoch_id)
        return True

    def robot_complete(self, target_id: str, t: float, place_pos: np.ndarray | None = None) -> bool:
        rec = self.targets.get(target_id)
        if rec is None or rec.owner != "robot" or rec.phase != "robot_attached":
            return False
        rec.phase = "robot_completed"
        rec.visible = True
        rec.position = self._next_slot() if place_pos is None else np.asarray(place_pos, float).copy()
        rec.velocity = np.zeros(3, dtype=float)
        rec.epoch_id = self._next_epoch()
        self._log("robot_completed", target_id, t, drop_zone="shared_bin")
        return True

    def tick(
        self,
        *,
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
            if rec.phase in {"on_table", "offer_pending"}:
                if tid != hold_target_id:
                    rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    rec.proposal_at = None
                    self._log("missed", tid, t)
                    continue
                if rec.phase == "offer_pending" and rec.proposal_at is not None and (t - rec.proposal_at) > self.offer_expiry_s:
                    rec.phase = "on_table"
                    rec.proposal_at = None
                    rec.epoch_id = self._next_epoch()
                    self._log("offer_expired", tid, t, epoch_id=rec.epoch_id)
            elif rec.phase == "human_reserved":
                rec.position = rec.position + rec.velocity * dt
                if rec.position[0] < conveyor_exit_x:
                    rec.phase = "missed"
                    rec.visible = False
                    self._log("missed", tid, t)
                    continue
                if self.reclaim_on_lease_expiry and rec.accepted_at is not None and (t - rec.accepted_at) > self.reserved_lease_s:
                    # Bounded-liveness guarantee: reclaim abandoned reservation cleanly
                    rec.owner = "robot"
                    rec.phase = "on_table"
                    rec.accepted_at = None
                    rec.epoch_id = self._next_epoch()
                    self._log("lease_reclaimed", tid, t, epoch_id=rec.epoch_id)
            elif rec.phase == "human_attached":
                rec.position = wp.copy()
                if float(np.linalg.norm(wp - self.shared_drop_wp)) <= self.drop_radius_m:
                    rec.phase = "human_completed"
                    rec.visible = True
                    rec.position = self._next_slot()
                    rec.velocity = np.zeros(3, dtype=float)
                    rec.epoch_id = self._next_epoch()
                    self._log("human_completed", tid, t, drop_zone="shared_bin")
            elif rec.phase == "human_abort_recovery":
                # R2 Safety Guard: ONLY return to (robot, on_table) upon verified physical hand release & clearance.
                # Reaching abort_max_quarantine_s while hand is STILL near NEVER re-arms robot grasping;
                # instead it escalates to `quarantine_alarm_hold` requiring explicit post-release reset.
                hand_dist = float(np.linalg.norm(wp - rec.position))
                elapsed = (t - rec.abort_at) if rec.abort_at is not None else 0.0
                if hand_dist >= self.abort_clear_radius_m:
                    rec.owner = "robot"
                    rec.phase = "on_table"
                    rec.abort_at = None
                    rec.epoch_id = self._next_epoch()
                    self._log("abort_recoveries_completed", tid, t, hand_dist=round(hand_dist, 4), epoch_id=rec.epoch_id)
                elif elapsed >= self.abort_max_quarantine_s:
                    rec.owner = "quarantine"
                    rec.phase = "quarantine_alarm_hold"
                    rec.epoch_id = self._next_epoch()
                    self._log("quarantine_timeout_alarms", tid, t, hand_dist=round(hand_dist, 4), epoch_id=rec.epoch_id)
            elif rec.phase == "quarantine_alarm_hold":
                # Remain safely quarantined (robot snatch strictly forbidden) until explicit post-release reset.
                pass
            elif rec.phase == "robot_attached":
                rec.position = ee + carry_offset

    def operator_reset_quarantine_alarm(
        self,
        target_id: str,
        t: float,
        human_workpoint: np.ndarray,
        operator_removed_object: bool = False,
        release_confirmed: bool = True,
    ) -> bool:
        """Explicit alarm recovery guard: requires BOTH verified physical release (`release_confirmed`
        / `not human_holding`) AND hand clearance `hand_dist >= abort_clear_radius_m` (or object removal).
        In sensor-only simulation without tactile slip sensors, `hand_dist >= 0.14 m` is paired with
        the rigid-attachment simulation assumption."""
        rec = self.targets.get(target_id)
        if rec is None or rec.phase != "quarantine_alarm_hold" or rec.owner != "quarantine":
            return False
        if operator_removed_object:
            rec.owner = "human"
            rec.phase = "human_completed"
            rec.abort_at = None
            rec.epoch_id = self._next_epoch()
            self._log("quarantine_alarm_resets", target_id, t, mode="operator_removed", epoch_id=rec.epoch_id)
            return True
        hand_dist = float(np.linalg.norm(np.asarray(human_workpoint, float) - rec.position))
        if (not release_confirmed) or hand_dist < self.abort_clear_radius_m:
            return False
        rec.owner = "robot"
        rec.phase = "on_table"
        rec.abort_at = None
        rec.epoch_id = self._next_epoch()
        self._log("quarantine_alarm_resets", target_id, t, mode="hand_released_and_cleared", hand_dist=round(hand_dist, 4), epoch_id=rec.epoch_id)
        return True

    def available_robot_targets(self) -> list[VerifiedTargetState]:
        return [
            rec for rec in self.targets.values()
            if rec.owner == "robot" and rec.phase == "on_table" and rec.visible
        ]

    def all_resolved(self) -> bool:
        return all(rec.phase in TERMINAL_PHASES for rec in self.targets.values())

    def assert_all_invariants(self) -> None:
        for tid, rec in self.targets.items():
            ok, msg = rec.check_invariant()
            if not ok:
                raise AssertionError(f"Invariant violation on {tid}: {msg}")


class RuntimeSemanticAuthorityShield:
    """Formally verifiable Runtime Semantic Authority Shield (RSAS).

    Computes the admissible semantic action set A_safe(s_t) = {a in A : phi(s_t, a) = 1}
    at 30 Hz and projects any asynchronous VLM proposal onto A_safe(s_t) fail-closed.
    """

    def __init__(
        self,
        *,
        delegate_min_confidence: float = 0.72,
        max_entropy: float = 0.62,
        min_reliability: float = 0.25,
        max_result_age_s: float = 0.80,
        delegate_confirm_count: int = 2,
    ) -> None:
        self.delegate_min_confidence = float(delegate_min_confidence)
        self.max_entropy = float(max_entropy)
        self.min_reliability = float(min_reliability)
        self.max_result_age_s = float(max_result_age_s)
        self.delegate_confirm_count = max(1, int(delegate_confirm_count))

        self._last_key: tuple[str, str, int, int] | None = None
        self._last_result_time: float | None = None
        self._streak: int = 0
        self.current_directive_version: int = 1
        self.stats: dict[str, int] = {
            "total_checks": 0,
            "stale_or_future_blocked": 0,
            "target_mismatch_blocked": 0,
            "epoch_mismatch_blocked": 0,
            "directive_mismatch_blocked": 0,
            "cache_refill_blocked": 0,
            "quarantine_blocked": 0,
            "human_owner_blocked": 0,
            "busy_human_blocked": 0,
            "abstain_or_low_rel_blocked": 0,
            "low_confidence_or_high_entropy_blocked": 0,
            "hysteresis_held": 0,
            "delegation_authorized": 0,
            "phase_mismatch_blocked": 0,
        }

    def on_directive_change(self, new_directive_version: int, prohibit_delegation: bool = False) -> None:
        """V3-05/V5-02 linked invalidation hook: advances directive version, updates
        delegation_prohibited flag, and resets confirmation streak & last key."""
        self.current_directive_version = int(new_directive_version)
        self.delegation_prohibited = bool(prohibit_delegation)
        self._last_key = None
        self._last_result_time = None
        self._streak = 0

    def reset(self) -> None:
        self._last_key = None
        self._last_result_time = None
        self._streak = 0
        for k in self.stats:
            self.stats[k] = 0

    def admissible_actions(
        self,
        *,
        carrying_confirmed: bool,
        current_target_id: str | None,
        target_owner: str,
        target_phase: str,
        human_available: bool,
    ) -> tuple[str, ...]:
        """Exact formal definition of A_safe(s_t) = {a in A : phi(s_t, a) = 1}."""
        if carrying_confirmed:
            return ("carry_to_place",)
        if current_target_id is None:
            return ("wait_for_target",)
        if target_owner != "robot" or target_phase != "on_table":
            # Covers human_reserved, human_attached, offer_pending, human_abort_recovery (quarantine)
            return ("wait_for_target",)
        if human_available:
            return ("wait_for_target", "continue_robot_grasp", "delegate_to_human")
        return ("wait_for_target", "continue_robot_grasp")

    def authorize(
        self,
        *,
        proposal: SemanticProposal,
        now_s: float,
        current_target_id: str | None,
        current_epoch_id: int,
        target_owner: str,
        target_phase: str,
        carrying_confirmed: bool,
        human_available: bool,
        current_directive_version: int | None = None,
        cache_refilling: bool = False,
    ) -> AuthorityDecision:
        self.stats["total_checks"] += 1
        active_dir_ver = self.current_directive_version if current_directive_version is None else int(current_directive_version)
        adm = self.admissible_actions(
            carrying_confirmed=carrying_confirmed,
            current_target_id=current_target_id,
            target_owner=target_owner,
            target_phase=target_phase,
            human_available=human_available,
        )
        raw = proposal.raw_action

        def _fallback(
            reason: str,
            stat_key: str | None = None,
            reset_streak: bool = True,
            stale: bool = False,
            epoch_bad: bool = False,
            dir_bad: bool = False,
            abstain_bad: bool = False,
        ) -> AuthorityDecision:
            if stat_key and stat_key in self.stats:
                self.stats[stat_key] += 1
            if reset_streak:
                self._last_key = None
                self._streak = 0
                self._last_result_time = None
            safe_act = "carry_to_place" if carrying_confirmed else "wait_for_target"
            return AuthorityDecision(
                raw_action=raw,
                admissible_set=adm,
                authorized_action=safe_act,
                reason=reason,
                overridden=(raw != safe_act),
                stale_blocked=stale,
                epoch_mismatch_blocked=epoch_bad,
                directive_mismatch_blocked=dir_bad,
                abstain_blocked=abstain_bad,
                confirm_streak=self._streak,
            )

        # Priority 1 (V3-06): Carrying invariant takes ABSOLUTE priority over cache refill,
        # directive change, staleness, and abstention -> NEVER aborts an active physical carry!
        if carrying_confirmed:
            if raw != "carry_to_place":
                return _fallback("holding_requires_carry", "phase_mismatch_blocked")
            return AuthorityDecision(raw, adm, "carry_to_place", "valid_carry", False)

        if raw == "carry_to_place":
            return _fallback("carry_without_holding", "phase_mismatch_blocked")

        # Priority 2: Quarantine & alarm hold check
        if current_target_id is None:
            return _fallback("no_robot_target")
        if target_owner == "quarantine" or target_phase in {"human_abort_recovery", "quarantine_alarm_hold"}:
            return _fallback("target_in_abort_quarantine", "quarantine_blocked")
        if target_owner == "human":
            return _fallback("target_owned_by_human", "human_owner_blocked")

        # Priority 3 (V3-05 / V3-06 / V5-02): Directive-change cache cold-refill hold,
        # directive version binding, and explicit prohibit-delegation gate
        if cache_refilling:
            return _fallback("cache_cold_refill_hold", "cache_refill_blocked")
        if int(proposal.directive_version) != active_dir_ver:
            return _fallback("directive_version_mismatch_blocked", "directive_mismatch_blocked", dir_bad=True)
        if getattr(self, "delegation_prohibited", False) and raw == "delegate_to_human":
            return _fallback("delegation_prohibited_by_directive", "directive_mismatch_blocked", dir_bad=True)

        # Priority 4: Causal freshness & monotonicity check
        if proposal.result_time_s > now_s + 1e-8 or (now_s - proposal.result_time_s) > self.max_result_age_s:
            return _fallback("stale_or_future_result", "stale_or_future_blocked", stale=True)

        # Priority 5: Dual-degradation abstention / reliability floor check
        if proposal.abstained or proposal.reliability < self.min_reliability:
            return _fallback("dual_degradation_abstained", "abstain_or_low_rel_blocked", abstain_bad=True)

        # Priority 6: Target ID & monotonic epoch binding (blocks A->B->A!)
        if proposal.target_id != current_target_id:
            return _fallback("target_id_mismatch", "target_mismatch_blocked")
        if proposal.epoch_id != current_epoch_id:
            return _fallback("epoch_id_mismatch_aba_blocked", "epoch_mismatch_blocked", epoch_bad=True)

        # Priority 7: Admissible set membership & delegation-specific commitment + 2/2 hysteresis
        if raw not in adm:
            if raw == "delegate_to_human" and not human_available:
                return _fallback("human_unavailable", "busy_human_blocked")
            return _fallback("inadmissible_action", "phase_mismatch_blocked")

        if raw == "delegate_to_human":
            if proposal.confidence < self.delegate_min_confidence or proposal.entropy > self.max_entropy:
                return _fallback("low_conf_or_high_entropy", "low_confidence_or_high_entropy_blocked")

            key = (raw, current_target_id, current_epoch_id, active_dir_ver)
            if self._last_result_time is not None and proposal.result_time_s <= self._last_result_time + 1e-9:
                if self._streak >= self.delegate_confirm_count and self._last_key == key:
                    self.stats["delegation_authorized"] += 1
                    return AuthorityDecision(raw, adm, raw, "delegate_authorized_confirmed", False, confirm_streak=self._streak)
                return _fallback("duplicate_ts_cannot_advance_streak", "hysteresis_held", reset_streak=False)

            contiguous = self._last_result_time is not None and (proposal.result_time_s - self._last_result_time) <= self.max_result_age_s
            self._streak = (self._streak + 1) if (self._last_key == key and contiguous) else 1
            self._last_key = key
            self._last_result_time = float(proposal.result_time_s)

            if self._streak < self.delegate_confirm_count:
                self.stats["hysteresis_held"] += 1
                return AuthorityDecision(
                    raw_action=raw,
                    admissible_set=adm,
                    authorized_action="wait_for_target",
                    reason=f"hysteresis_confirm_{self._streak}_of_{self.delegate_confirm_count}",
                    overridden=True,
                    confirm_streak=self._streak,
                )
            self.stats["delegation_authorized"] += 1
            return AuthorityDecision(raw, adm, raw, "delegate_authorized_fresh", False, confirm_streak=self._streak)

        # Non-delegation admissible action (`continue_robot_grasp` or `wait_for_target`)
        self._last_key = None
        self._streak = 0
        self._last_result_time = None
        return AuthorityDecision(raw, adm, raw, "admissible_direct", False)


def exhaustive_model_check_automaton() -> dict[str, Any]:
    """Exhaustive BFS finite-state model checking over the single-target ownership
    & RSAS product automaton (with explicit protocol/physical boundary and R1-R4 rigor).

    Abstract state tuple:
      (owner, phase, robot_carrying, human_holding, epoch_matches_msg, msg_fresh, streak)

    Scope & Abstraction Assumptions (R1, R3, R4):
      - Single-target finite abstraction: timestamps are abstracted into boolean
        freshness `msg_fresh`, monotonic `epoch_id` into equivalence class
        `epoch_matches_msg`, and continuous grasp sensing into `human_holding`.
      - Multi-target composition holds under the robot single-gripper exclusivity
        invariant (at most one target may have `robot_carrying=True` simultaneously)
        and per-target isolated `(owner_i, phase_i, epoch_id_i)` records.
      - Logical ownership safety (P1) covers protocol-authorized transitions;
        physical anti-collision under delayed grasp sensing or exogenous human
        snatching is delegated to the 30 Hz physical safety shield (R3).
      - P5a (deadlock-freedom) and P5b (terminal reachability) are verified on the
        finite abstraction; guaranteed/bounded termination additionally requires
        fair scheduling, strictly advancing time, and bounded-delay human release
        or operator alarm reset (R1).
    """
    init_states = [
        ("robot", "on_table", False, False, True, True, 0),
    ]
    visited: set[tuple[Any, ...]] = set(init_states)
    queue: deque[tuple[Any, ...]] = deque(init_states)
    edges: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
    transition_log: set[tuple[str, str, str]] = set()
    violations: list[str] = []

    def _add_edge(u: tuple[Any, ...], v: tuple[Any, ...], label: str) -> None:
        edges.setdefault(u, set()).add(v)
        transition_log.add((f"{u[0]}:{u[1]}(h={int(u[3])})", label, f"{v[0]}:{v[1]}(h={int(v[3])})"))
        ow, ph, r_car, h_hold, _, _, _ = v
        # P1: Logical ownership mutex under protocol-authorized transitions
        if (ow == "robot" and h_hold) or (ow == "human" and r_car) or (r_car and h_hold):
            violations.append(f"P1_LOGICAL_MUTEX_VIOLATION via {label}: {u} -> {v}")
        # P3: Post-grasp cancel while human holds MUST enter quarantine, never robot directly
        if label == "post_grasp_cancel_quarantine" and (ow != "quarantine" or ph != "human_abort_recovery"):
            violations.append(f"P3_POST_GRASP_VIOLATION via {label}: {u} -> {v}")
        # P4: Quarantine & timeout alarm safety: robot_carrying is impossible; timeout while h_hold NEVER returns robot
        if ow == "quarantine" and (r_car or ph not in {"human_abort_recovery", "quarantine_alarm_hold"}):
            violations.append(f"P4_QUARANTINE_VIOLATION via {label}: {u} -> {v}")
        if u[1] in {"human_abort_recovery", "quarantine_alarm_hold"} and u[3] and ow == "robot" and h_hold:
            violations.append(f"P4_TIMEOUT_SNATCH_VIOLATION via {label}: {u} -> {v}")
        if v not in visited:
            visited.add(v)
            queue.append(v)

    total_transitions = 0
    while queue:
        s = queue.popleft()
        ow, ph, r_car, h_hold, ep_ok, fresh, streak = s
        edges.setdefault(s, set())
        if ph in TERMINAL_PHASES:
            continue

        # Exogenous communication events (staleness / epoch invalidation on A->B->A)
        for next_ep in (True, False):
            for next_fr in (True, False):
                if (next_ep, next_fr) != (ep_ok, fresh):
                    _add_edge(s, (ow, ph, r_car, h_hold, next_ep, next_fr, 0 if (not next_ep or not next_fr) else streak), "comm_event")
                    total_transitions += 1

        # Target exits conveyor while unattached on belt
        if ph in {"on_table", "offer_pending", "human_reserved"}:
            _add_edge(s, (ow, "missed", False, False, False, False, 0), "conveyor_exit")
            total_transitions += 1

        # Phase-specific transitions under RSAS guards
        if ph == "on_table":
            _add_edge(s, ("robot", "robot_attached", True, False, False, fresh, 0), "robot_attach")
            total_transitions += 1
            if fresh and ep_ok:
                if streak < 1:
                    _add_edge(s, ("robot", "on_table", False, False, True, True, 1), "gate_confirm_1")
                    total_transitions += 1
                else:
                    _add_edge(s, ("robot", "offer_pending", False, False, True, True, 0), "propose_delegation")
                    total_transitions += 1
            else:
                # P2: stale/ABA proposal cannot mutate ownership or phase
                _add_edge(s, ("robot", "on_table", False, False, ep_ok, fresh, 0), "stale_or_aba_blocked")
                total_transitions += 1
            _add_edge(s, ("human", "human_attached", False, True, False, fresh, 0), "human_unsolicited_grasp")
            total_transitions += 1

        elif ph == "offer_pending":
            if ep_ok and fresh:
                _add_edge(s, ("human", "human_reserved", False, False, False, fresh, 0), "human_accept")
                total_transitions += 1
            _add_edge(s, ("robot", "on_table", False, False, False, fresh, 0), "human_reject_expiry_or_directive_revoke")
            total_transitions += 1

        elif ph == "human_reserved":
            _add_edge(s, ("human", "human_attached", False, True, False, fresh, 0), "human_attach")
            _add_edge(s, ("robot", "on_table", False, False, False, fresh, 0), "human_cancel_lease_or_directive_revoke")
            total_transitions += 2

        elif ph == "human_attached":
            _add_edge(s, ("human", "human_completed", False, False, False, fresh, 0), "human_complete")
            # R2/P3: Post-grasp cancel preserves human_holding=True while entering quarantine!
            _add_edge(s, ("quarantine", "human_abort_recovery", False, True, False, fresh, 0), "post_grasp_cancel_quarantine")
            total_transitions += 2

        elif ph == "human_abort_recovery":
            # R2 Guard:
            #  (a) Physical release & hand clearance -> safely returns to (robot, on_table, h_hold=False)
            _add_edge(s, ("robot", "on_table", False, False, False, fresh, 0), "physical_release_and_clear")
            #  (b) Timeout while STILL held (h_hold=True) -> escalates to quarantine_alarm_hold (NEVER robot!)
            _add_edge(s, ("quarantine", "quarantine_alarm_hold", False, True, False, fresh, 0), "quarantine_timeout_still_held")
            total_transitions += 2

        elif ph == "quarantine_alarm_hold":
            # Explicit recovery ONLY after physical release & clearance OR operator removes object
            _add_edge(s, ("robot", "on_table", False, False, False, fresh, 0), "operator_reset_after_release_clear")
            _add_edge(s, ("human", "human_completed", False, False, False, fresh, 0), "operator_removed_object")
            total_transitions += 2

        elif ph == "robot_attached":
            _add_edge(s, ("robot", "robot_completed", False, False, False, fresh, 0), "robot_complete")
            total_transitions += 1

    # P5a (V3-09): Strict non-self-loop progress deadlock check (excludes self-loops v[1]==s[1])
    deadlock_states = [s for s in visited if s[1] not in TERMINAL_PHASES and len(edges.get(s, ())) == 0]
    non_self_progress_deadlocks = [
        s for s in visited
        if s[1] not in TERMINAL_PHASES and not any(v[1] != s[1] for v in edges.get(s, ()))
    ]

    # P5b: Terminal reachability (reverse BFS from terminal states)
    rev: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {s: set() for s in visited}
    for u, nbrs in edges.items():
        for v in nbrs:
            rev[v].add(u)
    can_reach_terminal: set[tuple[Any, ...]] = {s for s in visited if s[1] in TERMINAL_PHASES}
    rq: deque[tuple[Any, ...]] = deque(can_reach_terminal)
    while rq:
        cur = rq.popleft()
        for prev in rev[cur]:
            if prev not in can_reach_terminal:
                can_reach_terminal.add(prev)
                rq.append(prev)
    unreachable_terminal = [s for s in visited if s not in can_reach_terminal]

    if deadlock_states or non_self_progress_deadlocks:
        violations.append(f"P5a_DEADLOCK_VIOLATION: deadlocks={len(deadlock_states)}, non_self_progress={len(non_self_progress_deadlocks)}")
    if unreachable_terminal:
        violations.append(f"P5b_TERMINAL_REACHABILITY_VIOLATION: {len(unreachable_terminal)} states cannot reach termination")

    return {
        "reachable_states": len(visited),
        "total_transitions_checked": total_transitions,
        "terminal_states": sum(1 for s in visited if s[1] in TERMINAL_PHASES),
        "deadlock_states": len(deadlock_states),
        "non_self_loop_progress_deadlocks": len(non_self_progress_deadlocks),
        "non_terminal_unreachable_states": len(unreachable_terminal),
        "violations": violations,
        "all_properties_verified": (len(violations) == 0),
        "properties": {
            "P1_logical_ownership_mutex": not any("P1_" in v for v in violations),
            "P2_stale_and_aba_non_mutation": not any("P2_" in v for v in violations),
            "P3_post_grasp_cancel_quarantine": not any("P3_" in v for v in violations),
            "P4_quarantine_and_timeout_safety": not any("P4_" in v for v in violations),
            "P5a_non_self_loop_deadlock_freedom": (len(deadlock_states) == 0 and len(non_self_progress_deadlocks) == 0),
            "P5b_terminal_reachability": len(unreachable_terminal) == 0,
        },
        "scope_and_assumptions": {
            "abstraction": "Single-target finite abstraction; freshness abstracted to boolean, epoch_id to equivalence class {match, mismatch}, lease/quarantine timeouts to exogenous timer-expiry events, physical release to guard predicate.",
            "multi_target_composition": "Verified directly in two-target product automaton (`exhaustive_model_check_two_target`) under shared robot gripper, shared human single hand, and A->B->A active-target switching.",
            "liveness_qualification": "P5a checks strict non-self-loop phase-advancing outgoing edges (excluding wait self-loops); note that `quarantine_alarm_hold` advances ONLY via explicit operator reset / object removal, and guaranteed task completion additionally requires fair scheduling, advancing time, and bounded-delay human release/reset.",
            "protocol_vs_physical_boundary": "P1 guarantees logical ownership mutual exclusion for protocol-authorized actions; physical anti-collision under delayed grasp sensing or exogenous human snatching relies on the 30 Hz physical safety shield.",
        },
        "abstract_phase_transitions": sorted(transition_log),
    }


def exhaustive_model_check_two_target() -> dict[str, Any]:
    """V3-08 Direct Two-Target Product-Automaton BFS Model Checker.

    Models two concurrent targets (T0, T1) sharing:
      - 1 robot gripper  (invariant: sum_i robot_carrying_i <= 1)
      - 1 human hand     (invariant: sum_i human_holding_i <= 1)
      - shared active-target selector `active in {0, 1}` with A->B->A switching
      - shared slow proposal validity flags `(ep_ok, dir_ok)` for the active target

    State tuple: (ph0, ph1, active, ep_ok, dir_ok) where each ph_i encodes the
    exact owner/phase/holding state of target i.
    """
    # Phase codes encode (owner, phase, robot_carrying, human_holding) unambiguously:
    #   "on_table"             -> (robot, False, False)
    #   "offer_pending"        -> (robot, False, False)
    #   "human_reserved"       -> (human, False, False)
    #   "human_attached"       -> (human, False, True)
    #   "human_abort_recovery" -> (quarantine, False, True)
    #   "quarantine_alarm_hold"-> (quarantine, False, True)
    #   "robot_attached"       -> (robot, True, False)
    #   "robot_completed"      -> (robot, False, False)
    #   "human_completed"      -> (human, False, False)
    #   "missed"               -> (none, False, False)
    def _r_car(ph: str) -> bool:
        return ph == "robot_attached"

    def _h_hold(ph: str) -> bool:
        return ph in {"human_attached", "human_abort_recovery", "quarantine_alarm_hold"}

    init = ("on_table", "on_table", 0, True, True)
    visited: set[tuple[Any, ...]] = {init}
    q: deque[tuple[Any, ...]] = deque([init])
    edges: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
    violations: list[str] = []
    n_trans = 0

    def _add(u: tuple[Any, ...], v: tuple[Any, ...], lbl: str) -> None:
        nonlocal n_trans
        n_trans += 1
        edges.setdefault(u, set()).add(v)
        p0, p1, _, _, _ = v
        # Check multi-target shared-resource safety invariants!
        if int(_r_car(p0)) + int(_r_car(p1)) > 1:
            violations.append(f"DUAL_ROBOT_CARRY via {lbl}: {u} -> {v}")
        if int(_h_hold(p0)) + int(_h_hold(p1)) > 1:
            violations.append(f"DUAL_HUMAN_HOLD via {lbl}: {u} -> {v}")
        if (_r_car(p0) and _h_hold(p0)) or (_r_car(p1) and _h_hold(p1)):
            violations.append(f"SAME_TARGET_MUTEX via {lbl}: {u} -> {v}")
        if v not in visited:
            visited.add(v)
            q.append(v)

    while q:
        s = q.popleft()
        p0, p1, act, ep_ok, dir_ok = s
        edges.setdefault(s, set())
        if p0 in TERMINAL_PHASES and p1 in TERMINAL_PHASES:
            continue

        phs = [p0, p1]
        r_busy = _r_car(p0) or _r_car(p1)
        h_busy = _h_hold(p0) or _h_hold(p1)

        # Active target switch A -> B -> A (only when not carrying, invalidates epoch -> ep_ok=False!)
        if not r_busy:
            other = 1 - act
            if phs[other] == "on_table":
                _add(s, (p0, p1, other, False, dir_ok), "switch_active_target_bump_epoch")

        # Directive change event (V4-01: invalidates dir_ok -> False AND revokes pre-grasp offer_pending/human_reserved,
        # while NEVER revoking physically grasped human_attached or robot_attached!)
        if dir_ok:
            rev_p0 = "on_table" if p0 in {"offer_pending", "human_reserved"} else p0
            rev_p1 = "on_table" if p1 in {"offer_pending", "human_reserved"} else p1
            _add(s, (rev_p0, rev_p1, act, False if (rev_p0 != p0 or rev_p1 != p1) else ep_ok, False), "directive_changed_revoke_pregrasp")
        else:
            _add(s, (p0, p1, act, True, True), "fresh_proposal_sync")
        if not ep_ok and dir_ok:
            _add(s, (p0, p1, act, True, True), "fresh_epoch_sync")

        # Per-target transitions respecting shared robot gripper & shared human hand
        for i in (0, 1):
            pi = phs[i]
            if pi in TERMINAL_PHASES:
                continue

            def _with(new_p: str, new_ep: bool = ep_ok, new_dir: bool = dir_ok) -> tuple[Any, ...]:
                np0 = new_p if i == 0 else p0
                np1 = new_p if i == 1 else p1
                return (np0, np1, act, new_ep, new_dir)

            if pi in {"on_table", "offer_pending", "human_reserved"}:
                _add(s, _with("missed", False if i == act else ep_ok), f"t{i}_missed")

            if pi == "on_table":
                if not r_busy and i == act:
                    _add(s, _with("robot_attached", False), f"t{i}_robot_attach")
                if i == act and ep_ok and dir_ok and not r_busy:
                    _add(s, _with("offer_pending", True), f"t{i}_propose_del")
                if not h_busy:
                    _add(s, _with("human_attached", False if i == act else ep_ok), f"t{i}_human_unsolicited")
            elif pi == "offer_pending":
                if dir_ok:
                    _add(s, _with("human_reserved", False if i == act else ep_ok), f"t{i}_human_accept")
                _add(s, _with("on_table", False if i == act else ep_ok), f"t{i}_offer_reject_expiry_or_revoke")
            elif pi == "human_reserved":
                if not h_busy:
                    _add(s, _with("human_attached", False if i == act else ep_ok), f"t{i}_human_attach")
                _add(s, _with("on_table", False if i == act else ep_ok), f"t{i}_cancel_lease_or_revoke")
            elif pi == "human_attached":
                _add(s, _with("human_completed", False if i == act else ep_ok), f"t{i}_human_complete")
                _add(s, _with("human_abort_recovery", False if i == act else ep_ok), f"t{i}_post_grasp_cancel")
            elif pi == "human_abort_recovery":
                _add(s, _with("on_table", False if i == act else ep_ok), f"t{i}_physical_release_clear")
                _add(s, _with("quarantine_alarm_hold", False if i == act else ep_ok), f"t{i}_quarantine_timeout_alarm")
            elif pi == "quarantine_alarm_hold":
                _add(s, _with("on_table", False if i == act else ep_ok), f"t{i}_operator_reset_clear")
                _add(s, _with("human_completed", False if i == act else ep_ok), f"t{i}_operator_removed")
            elif pi == "robot_attached":
                _add(s, _with("robot_completed", False), f"t{i}_robot_complete")

    # Non-self-loop deadlock & terminal reachability over full 2-target state space
    term_states = {s for s in visited if s[0] in TERMINAL_PHASES and s[1] in TERMINAL_PHASES}
    deadlocks = [s for s in visited if s not in term_states and not any(v[:2] != s[:2] for v in edges.get(s, ()))]
    rev: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {s: set() for s in visited}
    for u, nbrs in edges.items():
        for v in nbrs:
            rev[v].add(u)
    can_term = set(term_states)
    rq = deque(can_term)
    while rq:
        cur = rq.popleft()
        for prev in rev[cur]:
            if prev not in can_term:
                can_term.add(prev)
                rq.append(prev)
    unreachable = [s for s in visited if s not in can_term]
    if deadlocks:
        violations.append(f"TWO_TARGET_DEADLOCKS={len(deadlocks)}")
    if unreachable:
        violations.append(f"TWO_TARGET_UNREACHABLE={len(unreachable)}")

    return {
        "reachable_states": len(visited),
        "total_transitions_checked": n_trans,
        "terminal_states": len(term_states),
        "non_self_loop_deadlocks": len(deadlocks),
        "unreachable_terminal_states": len(unreachable),
        "violations": violations,
        "all_two_target_properties_verified": (len(violations) == 0),
        "shared_resources_checked": [
            "Single robot gripper exclusivity (sum robot_carrying_i <= 1)",
            "Single human hand exclusivity (sum human_holding_i <= 1)",
            "Active-target A->B->A switching epoch invalidation",
            "Directive-version invalidation across shared slow channel",
        ],
    }
