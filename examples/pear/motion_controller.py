# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop LIBERO Panda motion controller for PEAR and TurboRUA policies.

Mirrors the PD + OSC-decoupling motion law used by PEAR
(https://github.com/mit-han-lab/pear) and TurboRUA
(https://github.com/Littleor/TurboRUA) so high-level pose/gripper deltas
execute as native 20 Hz ``libero.delta-eef-v1`` actions over RoboScope Kit's
interactive LIBERO protocol.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}
DECIMAL_N_BY_QUANTITY: dict[str, int] = {
    "x": 1,
    "y": 1,
    "z": 1,
    "roll": 2,
    "pitch": 2,
    "yaw": 2,
    "width": 1,
}

# Exact controller constants from pear/envs/libero/controller.py & turborua/envs/libero/controller.py.
POS_DELTA_M = 0.05
ROT_DELTA_RAD = 0.5
GRIP_RATE = 0.25
GRIP_SPAN_CM = 8.0
LEAD_S = 0.04
SPAN_M = 0.015
SPAN_RAD = 0.15
DECOUPLE_DAMPING = 0.1
DECOUPLE_MAX = 0.5
DECOUPLE_JOINT_MARGIN_RAD = 0.2
DECOUPLE_ROT_ERR_RAD = 0.1
POS_TOL_M = 0.003
ROT_TOL_RAD = 0.02
REST_MPS = 0.03
REST_RADPS = 0.15
GRIP_STILL_M = 0.0005
GRIP_TOL_CM = 0.5
PROGRESS_M = 0.001
PROGRESS_RAD = 0.005
BLOCKED_STEP_N = 2
STALL_STEP_N = 6
MAX_ACTION_STEP_N = 100
GIMBAL_LOCK_TOL = 1e-9
DT_S = 0.05


def _quat_inverse(quat: np.ndarray) -> np.ndarray:
    """Inverse of a unit quaternion in robosuite ``(x, y, z, w)`` convention."""
    return np.array([-quat[0], -quat[1], -quat[2], quat[3]], dtype=np.float64)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions in robosuite ``(x, y, z, w)`` convention."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """Convert a ``(x, y, z, w)`` quaternion into a 3x3 rotation matrix."""
    x, y, z, w = np.asarray(quat, dtype=np.float64)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 0.0:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix into a ``(x, y, z, w)`` quaternion."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert a ``(x, y, z, w)`` quaternion to an axis-angle vector (rad)."""
    q = np.asarray(quat, dtype=np.float64)
    w = min(1.0, max(-1.0, float(q[3])))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * (2.0 * math.acos(w))) / den


def rotation_error(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
    """Shortest world-frame axis-angle rotation from ``quat_from`` to ``quat_to``."""
    quat = _quat_multiply(quat_to, _quat_inverse(quat_from))
    if quat[3] < 0.0:
        quat = -quat
    return quat_to_axisangle(quat)


def rpy_to_matrix(rpy: np.ndarray | list[float]) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw about x, y, z (REP 103): ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rpy_to_matrix`."""
    sp = min(1.0, max(-1.0, -float(rot[2, 0])))
    if abs(sp) < 1.0 - GIMBAL_LOCK_TOL:
        return np.array(
            [math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])],
            dtype=np.float64,
        )
    return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])], dtype=np.float64)


def unpack_proprioception(
    proprio: np.ndarray,
    kinematics: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Return ``(tool_pos, tool_quat, gap_m, base_pos, base_rot)`` from Kit's LIBERO observation."""
    vec = np.asarray(proprio, dtype=np.float64).reshape(-1)
    tool_pos = vec[0:3].copy()
    tool_quat = vec[3:7].copy()
    gap_m = float(vec[7] - vec[8])
    kin = kinematics or {}
    if "base_pos" in kin and "base_rot" in kin:
        base_pos = np.asarray(kin["base_pos"], dtype=np.float64).reshape(3)
        base_rot = np.asarray(kin["base_rot"], dtype=np.float64).reshape(3, 3)
    else:
        base_pos = np.array([-0.56, 0.0, 0.912], dtype=np.float64)
        base_rot = np.eye(3, dtype=np.float64)
    return tool_pos, tool_quat, gap_m, base_pos, base_rot


def measured_quantities(
    proprio: np.ndarray,
    kinematics: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Return unrounded PEAR/TurboRUA quantities in robot base frame (cm, rad)."""
    tool_pos, tool_quat, gap_m, base_pos, base_rot = unpack_proprioception(proprio, kinematics)
    pos_cm = base_rot.T @ (tool_pos - base_pos) * 100.0
    rpy = matrix_to_rpy(base_rot.T @ quat_to_mat(tool_quat))
    values = dict(zip(SCHEMA["arm"], [*pos_cm, *rpy], strict=True))
    values["width"] = gap_m * 100.0
    return values


def format_state(
    proprio: np.ndarray,
    kinematics: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Return rounded state dictionary as PEAR / TurboRUA present it to the VLM."""
    values = measured_quantities(proprio, kinematics)
    return {
        part: {
            quantity: round(float(values[quantity]), DECIMAL_N_BY_QUANTITY[quantity]) + 0.0
            for quantity in quantities
        }
        for part, quantities in SCHEMA.items()
    }


class LiberoMotionController:
    """Stateful step-by-step closed-loop controller for one PEAR / TurboRUA action."""

    def __init__(
        self,
        proprio: np.ndarray,
        kinematics: dict[str, Any] | None,
        action: dict[str, Any],
    ) -> None:
        self.tool_pos, self.tool_quat, self.gap, self.base_pos, self.base_rot = (
            unpack_proprioception(proprio, kinematics)
        )
        targets = measured_quantities(proprio, kinematics)
        for quantity, change in action["arm"].items():
            targets[quantity] += float(change)

        self.pos_target = self.base_pos + self.base_rot @ (
            np.array([targets["x"], targets["y"], targets["z"]], dtype=np.float64) / 100.0
        )
        self.quat_target = mat_to_quat(
            self.base_rot @ rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]])
        )

        width_change = float(action["gripper"]["width"])
        self.opening_target = float(np.sign(width_change)) if width_change != 0.0 else None
        self.width_target = (
            None
            if self.opening_target is None
            else GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0
        )

        self.vel, self.ang_vel = self._read_velocity(kinematics, prev_pos=None, prev_quat=None)
        self.opening = self._read_opening(kinematics, default=1.0)
        self.joint_margin = self._read_joint_margin(kinematics)
        self.osc_coupling, self.osc_kd_over_kp = self._read_decoupling(kinematics)

        self.least_pos_err = math.inf
        self.least_rot_err = math.inf
        self.stall_step_n = 0
        self.slow_stall_step_n = 0
        self.is_stopping = False
        self.steps_taken = 0

    @staticmethod
    def _read_velocity(
        kinematics: dict[str, Any] | None,
        *,
        prev_pos: np.ndarray | None,
        prev_quat: np.ndarray | None,
        cur_pos: np.ndarray | None = None,
        cur_quat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        kin = kinematics or {}
        if "eef_vel" in kin and "eef_ang_vel" in kin:
            return (
                np.asarray(kin["eef_vel"], dtype=np.float64).reshape(3),
                np.asarray(kin["eef_ang_vel"], dtype=np.float64).reshape(3),
            )
        if prev_pos is not None and cur_pos is not None and prev_quat is not None and cur_quat is not None:
            return (cur_pos - prev_pos) / DT_S, rotation_error(cur_quat, prev_quat) / DT_S
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    @staticmethod
    def _read_opening(kinematics: dict[str, Any] | None, *, default: float) -> float:
        kin = kinematics or {}
        if "gripper_opening" in kin:
            return float(kin["gripper_opening"])
        return default

    @staticmethod
    def _read_joint_margin(kinematics: dict[str, Any] | None) -> float:
        kin = kinematics or {}
        if "joint_margin" in kin:
            return float(kin["joint_margin"])
        return math.inf

    @staticmethod
    def _read_decoupling(
        kinematics: dict[str, Any] | None,
    ) -> tuple[np.ndarray | None, float | None]:
        kin = kinematics or {}
        if "osc_coupling" in kin and "osc_kd_over_kp" in kin:
            return (
                np.asarray(kin["osc_coupling"], dtype=np.float64).reshape(6, 6),
                float(kin["osc_kd_over_kp"]),
            )
        return None, None

    def next_native_action(self) -> np.ndarray:
        """Compute the next 7-D ``libero.delta-eef-v1`` action."""
        arm6 = self._arm_offsets()
        grip = self._grip_direction()
        return np.concatenate([arm6, [grip]]).astype(np.float32)

    def _arm_offsets(self) -> np.ndarray:
        rot_err = rotation_error(self.quat_target, self.tool_quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([SPAN_M] * 3 + [SPAN_RAD] * 3, dtype=np.float64)
        offsets = np.clip(
            (np.concatenate([self.pos_target - self.tool_pos, rot_err]) - LEAD_S * twist) / span,
            -1.0,
            1.0,
        )
        if (
            self.osc_coupling is None
            or self.osc_kd_over_kp is None
            or float(np.linalg.norm(rot_err)) > DECOUPLE_ROT_ERR_RAD
            or self.joint_margin < DECOUPLE_JOINT_MARGIN_RAD
        ):
            return offsets
        return self._decouple(offsets, twist)

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        assert self.osc_coupling is not None and self.osc_kd_over_kp is not None
        coupling = self.osc_coupling
        scale = np.array([POS_DELTA_M] * 3 + [ROT_DELTA_RAD] * 3, dtype=np.float64)
        coupling_inverse = np.linalg.solve(
            coupling.T @ coupling + DECOUPLE_DAMPING**2 * np.eye(6),
            coupling.T,
        )
        decoupled_offsets = coupling_inverse @ offsets + self.osc_kd_over_kp * (
            np.eye(6) - coupling_inverse
        ) @ (twist / scale)
        correction = np.clip(decoupled_offsets - offsets, -DECOUPLE_MAX, DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        if self.opening > self.opening_target + GRIP_RATE / 2.0:
            return 1.0  # close
        if self.opening < self.opening_target - GRIP_RATE / 2.0:
            return -1.0  # open
        return 0.0

    def update(
        self,
        proprio: np.ndarray,
        kinematics: dict[str, Any] | None,
    ) -> str | None:
        """Ingest post-step observation; return ``'reached'`` / ``'stopped'`` / ``'timeout'`` or ``None``."""
        self.steps_taken += 1
        prev_pos, prev_quat, prev_gap = self.tool_pos, self.tool_quat, self.gap
        self.tool_pos, self.tool_quat, self.gap, self.base_pos, self.base_rot = (
            unpack_proprioception(proprio, kinematics)
        )
        self.vel, self.ang_vel = self._read_velocity(
            kinematics,
            prev_pos=prev_pos,
            prev_quat=prev_quat,
            cur_pos=self.tool_pos,
            cur_quat=self.tool_quat,
        )
        # Fallback gripper opening estimate if kinematics is absent.
        fallback_opening = self.opening
        if self.opening_target is not None:
            if self.opening > self.opening_target + GRIP_RATE / 2.0:
                fallback_opening = max(-1.0, self.opening - GRIP_RATE)
            elif self.opening < self.opening_target - GRIP_RATE / 2.0:
                fallback_opening = min(1.0, self.opening + GRIP_RATE)
        self.opening = self._read_opening(kinematics, default=fallback_opening)
        self.joint_margin = self._read_joint_margin(kinematics)
        self.osc_coupling, self.osc_kd_over_kp = self._read_decoupling(kinematics)

        pos_err = float(np.linalg.norm(self.pos_target - self.tool_pos))
        rot_err = float(np.linalg.norm(rotation_error(self.quat_target, self.tool_quat)))
        is_slow = (
            float(np.linalg.norm(self.vel)) < REST_MPS
            and float(np.linalg.norm(self.ang_vel)) < REST_RADPS
        )
        fingers_done = (
            self.width_target is None
            or abs(self.gap - prev_gap) < GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < GRIP_TOL_CM
        )
        opening_reached = (
            self.opening_target is None
            or abs(self.opening - self.opening_target) < GRIP_RATE / 2.0
        )
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < POS_TOL_M and rot_err < ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return "timeout" if self.steps_taken >= MAX_ACTION_STEP_N else None

        if (
            arm_reached
            or pos_err < self.least_pos_err - PROGRESS_M
            or rot_err < self.least_rot_err - PROGRESS_RAD
        ):
            self.least_pos_err = min(self.least_pos_err, pos_err)
            self.least_rot_err = min(self.least_rot_err, rot_err)
            self.stall_step_n = 0
            self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (
            self.slow_stall_step_n >= BLOCKED_STEP_N or self.stall_step_n >= STALL_STEP_N
        ):
            self.is_stopping = True
            self.pos_target = self.tool_pos.copy()
            self.quat_target = self.tool_quat.copy()
            if is_at_rest:
                return "stopped"

        if self.steps_taken >= MAX_ACTION_STEP_N:
            return "timeout"
        return None
