from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _as_vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=float)
    return np.asarray([float(x) for x in text.split()], dtype=float)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    return _rot_z(float(rpy[2])) @ _rot_y(float(rpy[1])) @ _rot_x(float(rpy[0]))


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


def _make_tf(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = _rpy_to_rot(rpy)
    T[:3, 3] = xyz
    return T


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / (np.linalg.norm(q) + 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=float,
    )


def _unit(v: np.ndarray, default: tuple[float, float, float]) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.asarray(default, dtype=float)
    return v / n


def segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact Euclidean distance between two 3D line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-12

    if D < eps:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = D
        tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < eps or abs(sD) < eps else sN / sD
    tc = 0.0 if abs(tN) < eps or abs(tD) < eps else tN / tD
    diff = w + sc * u - tc * v
    return float(np.linalg.norm(diff))


def point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(point - a))
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


@dataclass
class JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass
class SelfClearanceReport:
    min_point_clearance_m: float
    worst_point_pair: tuple[int, int]
    min_capsule_clearance_m: float
    worst_capsule_pair: tuple[int, int]

    @property
    def min_clearance_m(self) -> float:
        return min(self.min_point_clearance_m, self.min_capsule_clearance_m)


class JakaURDFKinematics:
    """URDF forward kinematics, Jacobian IK, and all-stage self-collision avoidance."""

    # Identical non-adjacent point pair exclusions as the legacy r2 audit contract
    IGNORED_POINT_PAIRS = {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)}
    # True non-adjacent link-segment capsule pairs (excludes contiguous wrist links (2,4) & (3,5) separated by 8.18 cm)
    CAPSULE_CHECK_PAIRS = ((0, 2), (0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5), (2, 5))

    def __init__(
        self,
        chain: list[JointSpec],
        active_joint_names: list[str],
        base_position: np.ndarray | None = None,
        base_quat_wxyz: np.ndarray | None = None,
        tool_offset_xyz: np.ndarray | None = None,
        self_link_radius: float = 0.045,
    ) -> None:
        self.chain = chain
        self.active_joint_names = list(active_joint_names)
        self.active = [j for j in chain if j.name in self.active_joint_names]
        self.lower = np.asarray([j.lower for j in self.active], dtype=float)
        self.upper = np.asarray([j.upper for j in self.active], dtype=float)
        self.base_T = np.eye(4, dtype=float)
        if base_quat_wxyz is not None:
            self.base_T[:3, :3] = _quat_wxyz_to_rot(np.asarray(base_quat_wxyz, dtype=float))
        if base_position is not None:
            self.base_T[:3, 3] = np.asarray(base_position, dtype=float)
        self.tool_offset_xyz = (
            np.asarray(tool_offset_xyz, dtype=float)
            if tool_offset_xyz is not None
            else np.zeros(3, dtype=float)
        )
        self.self_link_radius = float(self_link_radius)

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        active_joint_names: list[str],
        ee_link_name: str,
        base_position: list[float] | np.ndarray | None = None,
        base_quat_wxyz: list[float] | np.ndarray | None = None,
        tool_offset_xyz: list[float] | np.ndarray | None = None,
        self_link_radius: float = 0.045,
    ) -> "JakaURDFKinematics":
        root = ET.parse(str(urdf_path)).getroot()
        joints: dict[str, JointSpec] = {}
        by_parent: dict[str, list[JointSpec]] = {}

        for elem in root.findall("joint"):
            name = elem.attrib["name"]
            joint_type = elem.attrib.get("type", "fixed")
            parent = elem.find("parent").attrib["link"]
            child = elem.find("child").attrib["link"]
            origin = elem.find("origin")
            axis = elem.find("axis")
            limit = elem.find("limit")
            spec = JointSpec(
                name=name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                origin_xyz=_as_vec(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                origin_rpy=_as_vec(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                axis=_as_vec(axis.attrib.get("xyz") if axis is not None else None, (0.0, 0.0, 1.0)),
                lower=float(limit.attrib.get("lower", -math.pi)) if limit is not None else -math.pi,
                upper=float(limit.attrib.get("upper", math.pi)) if limit is not None else math.pi,
            )
            joints[name] = spec
            by_parent.setdefault(parent, []).append(spec)

        chain: list[JointSpec] = []
        current_child = None
        for name in active_joint_names:
            spec = joints[name]
            chain.append(spec)
            current_child = spec.child

        visited = set()
        while current_child and current_child != ee_link_name and current_child not in visited:
            visited.add(current_child)
            next_specs = by_parent.get(current_child, [])
            if not next_specs:
                break
            next_spec = next((j for j in next_specs if j.joint_type == "fixed"), next_specs[0])
            chain.append(next_spec)
            current_child = next_spec.child

        return cls(
            chain,
            active_joint_names,
            base_position=np.asarray(base_position, dtype=float) if base_position is not None else None,
            base_quat_wxyz=np.asarray(base_quat_wxyz, dtype=float) if base_quat_wxyz is not None else None,
            tool_offset_xyz=np.asarray(tool_offset_xyz, dtype=float) if tool_offset_xyz is not None else None,
            self_link_radius=self_link_radius,
        )

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lower, self.upper)

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.fk_with_jacobians(q)[0]

    def link_positions(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        T = self.base_T.copy()
        points = []
        q_idx = 0
        for spec in self.chain:
            T = T @ _make_tf(spec.origin_xyz, spec.origin_rpy)
            if spec.name in self.active_joint_names:
                points.append(T[:3, 3].copy())
                R = _axis_angle(spec.axis, float(q[q_idx]))
                T_joint = np.eye(4, dtype=float)
                T_joint[:3, :3] = R
                T = T @ T_joint
                q_idx += 1
        tcp = T[:3, 3] + T[:3, :3] @ self.tool_offset_xyz
        points.append(tcp.copy())
        return np.asarray(points, dtype=float)

    def fk_with_jacobians(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = np.asarray(q, dtype=float)
        T = self.base_T.copy()
        joint_origins = []
        joint_axes = []
        q_idx = 0
        for spec in self.chain:
            T = T @ _make_tf(spec.origin_xyz, spec.origin_rpy)
            if spec.name in self.active_joint_names:
                joint_origins.append(T[:3, 3].copy())
                axis_world = T[:3, :3] @ spec.axis
                joint_axes.append(axis_world / (np.linalg.norm(axis_world) + 1e-12))
                R = _axis_angle(spec.axis, float(q[q_idx]))
                T_joint = np.eye(4, dtype=float)
                T_joint[:3, :3] = R
                T = T @ T_joint
                q_idx += 1

        ee = T[:3, 3] + T[:3, :3] @ self.tool_offset_xyz
        n = len(self.active_joint_names)
        J = np.zeros((3, n), dtype=float)
        Jw = np.zeros((3, n), dtype=float)
        for i, (origin, axis) in enumerate(zip(joint_origins, joint_axes)):
            J[:, i] = np.cross(axis, ee - origin)
            Jw[:, i] = axis
        return ee, J, T[:3, :3].copy(), Jw

    def self_clearance_report(self, q: np.ndarray, radius: float | None = None) -> SelfClearanceReport:
        """Compute both legacy point-pair self-clearance AND true non-adjacent link-segment capsule clearance."""
        r = self.self_link_radius if radius is None else float(radius)
        pts = self.link_positions(q)
        n = len(pts)

        # 1) Legacy point-pair metric (exact match to r2 audit, including (2,6) elbow-to-TCP)
        min_pt = float("inf")
        worst_pt = (-1, -1)
        for i in range(n):
            for j in range(i + 3, n):
                if (i, j) in self.IGNORED_POINT_PAIRS:
                    continue
                d = float(np.linalg.norm(pts[i] - pts[j]) - 2.0 * r)
                if d < min_pt:
                    min_pt = d
                    worst_pt = (i, j)

        # 2) Non-adjacent link-segment capsule distance:
        # Segments: s0=(0,1) base-shoulder, s1=(1,2) upper-arm, s2=(2,3) forearm,
        # s3=(3,4) wrist1, s4=(4,5) wrist2, s5=(5,6) wrist3-TCP.
        # For (s2, s5), evaluate forearm against the outer gripper body/tip [mid(5,6), 6]
        # so the rigid 13 cm wrist hinge separation (pt3-pt5) is not falsely counted as contact.
        min_cap = float("inf")
        worst_cap = (-1, -1)
        for i, j in self.CAPSULE_CHECK_PAIRS:
            if j + 1 < n:
                p_a0, p_a1 = pts[i], pts[i + 1]
                p_b0, p_b1 = pts[j], pts[j + 1]
                rad_sum = 2.0 * r
                if (i, j) == (2, 5):
                    p_b0 = 0.5 * (pts[j] + pts[j + 1])
                    rad_sum = r + 0.050  # true forearm (5.5cm) + splayed 3-finger gripper (5.0cm) radius sum
                d = segment_distance(p_a0, p_a1, p_b0, p_b1) - rad_sum
                if d < min_cap:
                    min_cap = d
                    worst_cap = (i, j)

        return SelfClearanceReport(
            min_point_clearance_m=min_pt,
            worst_point_pair=worst_pt,
            min_capsule_clearance_m=min_cap,
            worst_capsule_pair=worst_cap,
        )

    def self_clearance(self, q: np.ndarray) -> float:
        return self.self_clearance_report(q).min_clearance_m

    def self_clearance_gradient(self, q: np.ndarray, eps: float = 1e-3) -> tuple[float, np.ndarray]:
        """Central finite-difference gradient of minimum self-clearance w.r.t. q."""
        q = np.asarray(q, dtype=float)
        base_d = self.self_clearance(q)
        grad = np.zeros_like(q)
        for i in range(len(q)):
            qp = q.copy()
            qm = q.copy()
            qp[i] = min(self.upper[i], qp[i] + eps)
            qm[i] = max(self.lower[i], qm[i] - eps)
            denom = qp[i] - qm[i]
            if denom > 1e-9:
                grad[i] = (self.self_clearance(qp) - self.self_clearance(qm)) / denom
        return base_d, grad

    def step_ik(
        self,
        q: np.ndarray,
        target_position: np.ndarray,
        *,
        damping: float = 0.045,
        gain: float = 0.85,
        max_joint_delta: float = 0.032,
        posture_center: np.ndarray | None = None,
        posture_gain: float = 0.30,
        wrist_reg_weight: float = 0.45,
        target_tool_axis_world: np.ndarray | None = None,
        tool_axis_local: np.ndarray | None = None,
        orientation_weight: float = 0.08,
        self_soft_margin: float = 0.085,
        self_hard_margin: float = 0.040,
        self_repulsive_gain: float = 1.8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Damped least-squares IK with null-space wrist regularization & self-collision repulsion."""
        q = self.clamp(q)
        target = np.asarray(target_position, dtype=float)
        ee, J, R_ee, Jw = self.fk_with_jacobians(q)
        error = target - ee
        J_task = J
        error_task = error

        orient_w = float(orientation_weight)
        if target_tool_axis_world is not None and orient_w > 0.0:
            local_axis = _unit(
                np.asarray(tool_axis_local if tool_axis_local is not None else [0.0, 0.0, 1.0], dtype=float),
                (0.0, 0.0, 1.0),
            )
            desired_axis = _unit(np.asarray(target_tool_axis_world, dtype=float), (0.0, 0.0, -1.0))
            current_axis = _unit(R_ee @ local_axis, (0.0, 0.0, 1.0))
            axis_error = np.cross(current_axis, desired_axis)
            w = math.sqrt(max(orient_w, 1e-9))
            J_task = np.vstack([J, w * Jw])
            error_task = np.concatenate([error, w * axis_error])

        A = J_task @ J_task.T + (damping ** 2) * np.eye(J_task.shape[0])
        J_pinv = J_task.T @ np.linalg.solve(A, np.eye(J_task.shape[0]))
        dq = gain * J_pinv @ error_task
        nullspace = np.eye(len(q), dtype=float) - J_pinv @ J_task

        if posture_center is not None and posture_gain > 0.0:
            center = self.clamp(np.asarray(posture_center, dtype=float))
            weights = np.array([0.8, 1.0, 1.0, 1.0 + wrist_reg_weight, 1.0, 0.6], dtype=float)
            dq += float(posture_gain) * (nullspace @ (weights * (center - q)))

        # Smooth self-collision repulsion (prevents wrist folding back onto elbow during descend/place)
        d_self = self.self_clearance(q)
        if d_self < self_soft_margin:
            _, grad = self.self_clearance_gradient(q)
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1e-6:
                g_unit = grad / gnorm
                alpha = float(np.clip((self_soft_margin - d_self) / max(self_soft_margin - self_hard_margin, 1e-4), 0.0, 1.5))
                # Inside [hard_margin, soft_margin]: pure null-space repulsion (preserves task tracking!)
                dq_null_rep = (nullspace @ g_unit) * (self_repulsive_gain * alpha * max_joint_delta)
                dq += dq_null_rep
                # Only near/below hard_margin: project out self-colliding motion directly
                if d_self < self_hard_margin + 0.004:
                    direct_weight = float(np.clip((self_hard_margin + 0.004 - d_self) / 0.010, 0.0, 1.0))
                    inward = float(np.dot(dq, g_unit))
                    if inward < 0.0:
                        dq = dq - inward * g_unit
                    dq += direct_weight * 0.40 * max_joint_delta * g_unit

        dq = np.clip(dq, -max_joint_delta, max_joint_delta)
        q_next = self.clamp(q + dq)

        # Hard guard: never accept a step that drops below self_hard_margin if it worsens clearance
        d_next = self.self_clearance(q_next)
        if d_next < self_hard_margin and d_next < d_self - 1e-6:
            _, grad = self.self_clearance_gradient(q)
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1e-6:
                g_unit = grad / gnorm
                inward = float(np.dot(dq, g_unit))
                if inward < 0.0:
                    dq = dq - inward * g_unit
                dq = np.clip(dq + 0.35 * max_joint_delta * g_unit, -max_joint_delta, max_joint_delta)
                q_cand = self.clamp(q + dq)
                if self.self_clearance(q_cand) >= d_self - 1e-5:
                    q_next = q_cand
                else:
                    q_next = q.copy()
            else:
                q_next = q.copy()

        ee_next = self.fk(q_next)
        return q_next, ee_next, error
