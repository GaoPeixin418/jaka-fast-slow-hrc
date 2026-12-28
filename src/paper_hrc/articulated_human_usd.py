"""Upgraded Multi-Segment Articulated Human Forearm-Hand & Diverse Realistic Tool Assets for Isaac Sim 6.0.1.

Replaces the legacy monolithic yellow cylinder with:
  - Forearm work-shirt sleeve (navy/blue)
  - Skin-toned wrist, palm, and 4 articulated fingers (thumb + index + middle + ring/pinky)
  - 5 distinct composite tools split strictly into:
      TRAIN tools:  'wrench' (silver metallic), 'screwdriver' (red handle + silver shaft), 'mallet' (wood + dark gray head)
      UNSEEN tools: 'caliper_green' (emerald L-gauge), 'scanner_purple' (purple-black barcode scanner)
  - Plus tabletop distractor placement so SmolVLM2 must check hand-tool occupancy rather than memorizing tool color.

Collision checking still uses the conservative ISO/TS 15066 bounding capsule around the forearm-hand segment.
"""
from __future__ import annotations

from typing import Any

import numpy as np

TRAIN_TOOLS = ("wrench", "screwdriver", "mallet")
UNSEEN_TOOLS = ("caliper_green", "scanner_purple")
ALL_TOOLS = TRAIN_TOOLS + UNSEEN_TOOLS


def _axis_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal basis (right_x, forward_y, up_z) aligned with forearm axis."""
    y = np.asarray(axis, dtype=float)
    y = y / max(float(np.linalg.norm(y)), 1e-9)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(y, up_ref))) > 0.95:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=float)
    x = np.cross(y, up_ref)
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    z = np.cross(x, y)
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    return x, y, z


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / max(float(np.linalg.norm(q)), 1e-12)


class ArticulatedHumanHandRig:
    """Multi-segment articulated forearm-hand + 5 composite tool props in Isaac Sim."""

    def __init__(self, Cube: Any, Cylinder: Any, Sphere: Any, prefix: str = "/World/HumanRig") -> None:
        self.prefix = prefix
        # Forearm sleeve + skin wrist + palm + 4 finger segments (pure visual prims, kinematic pose updated at 30 Hz)
        self.parts: list[tuple[Any, np.ndarray, np.ndarray]] = []
        # Local offsets are in (right_x, forward_y, up_z) centered at h_center (workpoint = h_center + [0, 0.11, 0])
        sleeve = Cylinder(f"{prefix}/ForearmSleeve", radii=[0.033], heights=[0.24], positions=[[0, 0, -5]], colors="#1e3a8a")
        cuff = Cylinder(f"{prefix}/SleeveCuff", radii=[0.035], heights=[0.025], positions=[[0, 0, -5]], colors="#f1f5f9")
        wrist = Cylinder(f"{prefix}/Wrist", radii=[0.026], heights=[0.055], positions=[[0, 0, -5]], colors="#e8b896")
        palm = Cube(f"{prefix}/Palm", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.064, 0.072, 0.024]], colors="#e8b896")
        thumb = Cube(f"{prefix}/Thumb", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.016, 0.044, 0.015]], colors="#e0a984")
        f_idx = Cube(f"{prefix}/FingerIndex", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.014, 0.056, 0.013]], colors="#e8b896")
        f_mid = Cube(f"{prefix}/FingerMiddle", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.014, 0.062, 0.013]], colors="#e8b896")
        f_ring = Cube(f"{prefix}/FingerRing", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.014, 0.052, 0.013]], colors="#e0a984")

        # Cylinders in Isaac Sim align along local Z by default; rotate +90 deg around X so cylinder Z -> forearm Y
        rot_cyl = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
        eye = np.eye(3, dtype=float)
        # Slight natural finger curl (-18 deg pitch around X)
        c18, s18 = np.cos(-0.30), np.sin(-0.30)
        rot_curl = np.array([[1.0, 0.0, 0.0], [0.0, c18, -s18], [0.0, s18, c18]], dtype=float)
        # Thumb angled outward (+32 deg yaw around Z)
        c32, s32 = np.cos(0.55), np.sin(0.55)
        rot_thumb = np.array([[c32, -s32, 0.0], [s32, c32, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        self.parts = [
            (sleeve, np.array([0.0, -0.10, 0.0]), rot_cyl),
            (cuff, np.array([0.0, 0.025, 0.0]), rot_cyl),
            (wrist, np.array([0.0, 0.055, 0.0]), rot_cyl),
            (palm, np.array([0.0, 0.102, 0.0]), eye),
            (thumb, np.array([-0.036, 0.118, -0.008]), rot_thumb),
            (f_idx, np.array([-0.020, 0.156, -0.008]), rot_curl),
            (f_mid, np.array([0.000, 0.160, -0.008]), rot_curl),
            (f_ring, np.array([0.020, 0.152, -0.008]), rot_curl),
        ]

        # 5 composite tools (each has 2 sub-prims for unmistakable geometric shape!)
        self.tools: dict[str, list[tuple[Any, np.ndarray, np.ndarray]]] = {
            # TRAIN 1: Metallic silver wrench (handle + wide twin-jaw head)
            "wrench": [
                (Cube(f"{prefix}/Tool_wrench_bar", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.15, 0.022, 0.012]], colors="#cbd5e1"),
                 np.array([0.0, 0.125, -0.015]), eye),
                (Cube(f"{prefix}/Tool_wrench_head", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.042, 0.048, 0.016]], colors="#94a3b8"),
                 np.array([0.072, 0.125, -0.015]), eye),
            ],
            # TRAIN 2: Red-handle screwdriver (thick red grip + thin silver shaft)
            "screwdriver": [
                (Cylinder(f"{prefix}/Tool_sd_grip", radii=[0.018], heights=[0.085], positions=[[0, 0, -5]], colors="#dc2626"),
                 np.array([-0.015, 0.125, -0.015]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)),
                (Cylinder(f"{prefix}/Tool_sd_shaft", radii=[0.005], heights=[0.115], positions=[[0, 0, -5]], colors="#e2e8f0"),
                 np.array([0.075, 0.125, -0.015]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)),
            ],
            # TRAIN 3: Wooden-handle mallet (brown handle + heavy dark-gray hammer head)
            "mallet": [
                (Cube(f"{prefix}/Tool_mallet_handle", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.14, 0.020, 0.020]], colors="#b45309"),
                 np.array([0.0, 0.125, -0.018]), eye),
                (Cube(f"{prefix}/Tool_mallet_head", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.042, 0.082, 0.042]], colors="#334155"),
                 np.array([0.068, 0.125, -0.018]), eye),
            ],
            # UNSEEN TEST 1: Emerald-green L-shaped caliper / inspection gauge
            "caliper_green": [
                (Cube(f"{prefix}/Tool_cal_bar", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.16, 0.022, 0.014]], colors="#10b981"),
                 np.array([0.0, 0.128, -0.015]), eye),
                (Cube(f"{prefix}/Tool_cal_jaw", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.022, 0.072, 0.016]], colors="#047857"),
                 np.array([0.068, 0.155, -0.015]), eye),
            ],
            # UNSEEN TEST 2: Purple-black handheld barcode scanner gun
            "scanner_purple": [
                (Cube(f"{prefix}/Tool_scan_grip", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.032, 0.036, 0.082]], colors="#7c3aed"),
                 np.array([0.0, 0.122, -0.032]), eye),
                (Cube(f"{prefix}/Tool_scan_head", sizes=[1.0], positions=[[0, 0, -5]], scales=[[0.048, 0.088, 0.042]], colors="#4c1d95"),
                 np.array([0.0, 0.145, 0.016]), eye),
            ],
        }

    def update(
        self,
        h_center: np.ndarray,
        axis: np.ndarray,
        *,
        held_tool: str | None = None,
        table_tool: str | None = None,
        table_tool_pos: np.ndarray | None = None,
    ) -> None:
        x_ax, y_ax, z_ax = _axis_basis(axis)
        R_world = np.column_stack([x_ax, y_ax, z_ax])

        for prim, loc_p, loc_R in self.parts:
            w_p = h_center + R_world @ loc_p
            q_wxyz = _rotmat_to_quat_wxyz(R_world @ loc_R)
            prim.set_world_poses(positions=[w_p.tolist()], orientations=[q_wxyz.tolist()])

        for tname, sub_list in self.tools.items():
            if held_tool == tname:
                for prim, loc_p, loc_R in sub_list:
                    w_p = h_center + R_world @ loc_p
                    q_wxyz = _rotmat_to_quat_wxyz(R_world @ loc_R)
                    prim.set_world_poses(positions=[w_p.tolist()], orientations=[q_wxyz.tolist()])
            elif table_tool == tname and table_tool_pos is not None:
                # Resting flat on the workstation table as a distractor while hand is EMPTY!
                base_p = np.asarray(table_tool_pos, dtype=float)
                for prim, loc_p, loc_R in sub_list:
                    w_p = base_p + np.array([loc_p[0], loc_p[1] - 0.125, 0.015], dtype=float)
                    q_wxyz = _rotmat_to_quat_wxyz(loc_R)
                    prim.set_world_poses(positions=[w_p.tolist()], orientations=[q_wxyz.tolist()])
            else:
                for prim, _, _ in sub_list:
                    prim.set_world_poses(positions=[[0.0, 0.0, -5.0]])
