"""
Standalone geometric LQR tracker for kinematic bicycle model.

Adapted from nuplan's LQR tracker. Key differences:
- No nuplan framework dependencies
- Geometric closest-point lookup instead of temporal time-index
- Works directly with numpy reference trajectories [H, 4] (x, y, cos, sin)

The tracker decouples into longitudinal (velocity→acceleration) and lateral
(lateral_error, heading_error, steering_angle → steering_rate) LQR subproblems.
"""

import numpy as np
import numpy.typing as npt
import torch
from enum import IntEnum
from typing import Tuple

from diffusion_planner.safety.mpc_cbf.vehicle_params import (
    EGO_WHEELBASE, EGO_LENGTH, EGO_WIDTH,
    MAX_STEERING_ANGLE,
)


# ============================================================
# Utility functions (from nuplan tracker_utils.py, non-batched)
# ============================================================

def _normalize_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _generate_profile(initial_condition, derivatives, dt):
    """Integrate derivatives from initial condition. Returns profile of length len(derivatives)+1."""
    return initial_condition + np.insert(np.cumsum(derivatives * dt), 0, 0.0)


def _get_displacements(poses):
    """
    poses: [N, 3] (x, y, heading)
    Returns: xy_displacements [N-1, 2], heading_displacements [N-1]
    """
    diffs = np.diff(poses, axis=0)
    return diffs[:, :2], _normalize_angle(diffs[:, 2])


def _fit_velocity_and_acceleration(xy_displacements, heading_profile, dt, jerk_penalty):
    """
    Least-squares fit for initial velocity and acceleration profile.
    xy_displacements: [M, 2], heading_profile: [M], dt: float
    Returns: initial_velocity (float), acceleration_profile [M-1]
    """
    M = len(xy_displacements)
    y = xy_displacements.flatten()  # [2M]

    A = np.zeros((2 * M, M), dtype=np.float64)
    for k, heading in enumerate(heading_profile):
        row = 2 * k
        A[row:row + 2, 0] = [np.cos(heading) * dt, np.sin(heading) * dt]
        if k > 0:
            A[row:row + 2, 1:1 + k] = [[np.cos(heading) * dt**2],
                                         [np.sin(heading) * dt**2]]

    # Jerk regularization
    banded = np.zeros((M - 2, M - 1), dtype=np.float64)
    for i in range(M - 2):
        banded[i, i] = -1.0
        banded[i, i + 1] = 1.0
    R = np.block([np.zeros((M - 2, 1)), banded])

    x = np.linalg.pinv(A.T @ A + jerk_penalty * R.T @ R) @ A.T @ y
    return x[0], x[1:]


def _fit_curvature_and_rate(heading_displacements, velocity_profile, dt, curvature_rate_penalty):
    """
    Least-squares fit for initial curvature and curvature rate profile.
    """
    y = heading_displacements
    M = len(y)
    A = np.tri(M, dtype=np.float64)
    A[:, 0] = velocity_profile * dt
    for idx in range(1, M):
        A[idx, 1:] *= velocity_profile[idx] * dt**2

    Q = curvature_rate_penalty * np.eye(M)
    Q[0, 0] = 1e-10  # small penalty on initial curvature

    x = np.linalg.pinv(A.T @ A + Q) @ A.T @ y
    return x[0], x[1:]


def compute_velocity_curvature_profiles(poses, dt, jerk_penalty=1e-4, curvature_rate_penalty=1e-2):
    """
    From poses [N, 3] (x, y, heading), compute velocity and curvature profiles.
    Returns: velocity_profile [N-1], curvature_profile [N-1]
    """
    xy_disp, heading_disp = _get_displacements(poses)

    v0, accel_profile = _fit_velocity_and_acceleration(xy_disp, poses[:-1, 2], dt, jerk_penalty)
    velocity_profile = _generate_profile(v0, accel_profile, dt)

    k0, krate_profile = _fit_curvature_and_rate(heading_disp, velocity_profile, dt, curvature_rate_penalty)
    curvature_profile = _generate_profile(k0, krate_profile, dt)

    return velocity_profile, curvature_profile


# ============================================================
# LQR Tracker
# ============================================================

class LateralStateIndex(IntEnum):
    LATERAL_ERROR = 0
    HEADING_ERROR = 1
    STEERING_ANGLE = 2


class LQRTracker:
    def __init__(
        self,
        dt=0.1,
        q_longitudinal=(10.0,),
        r_longitudinal=(1.0,),
        q_lateral=(1.0, 10.0, 0.0),
        r_lateral=(1.0,),
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
        wheelbase=EGO_WHEELBASE,
    ):
        self.dt = dt
        self._q_lon = q_longitudinal[0]
        self._r_lon = r_longitudinal[0]
        self._q_lat = np.diag(q_lateral)
        self._r_lat = np.diag(r_lateral)
        self._tracking_horizon = tracking_horizon
        self._jerk_penalty = jerk_penalty
        self._curvature_rate_penalty = curvature_rate_penalty
        self._stopping_gain = stopping_proportional_gain
        self._stopping_velocity = stopping_velocity
        self._wheelbase = wheelbase

    def _find_closest_ref(self, x, y, ref_xy, last_idx):
        """Find closest reference point with monotonic forward search.

        Args:
            x, y: current position
            ref_xy: [H, 2] reference positions
            last_idx: previous closest index (search starts here)

        Returns:
            idx: closest reference index (>= last_idx)
        """
        H = len(ref_xy)
        # Search in a forward window from last_idx
        search_end = min(last_idx + 30, H)
        search_start = last_idx
        if search_start >= search_end:
            return min(last_idx, H - 1)

        dists = (ref_xy[search_start:search_end, 0] - x)**2 + (ref_xy[search_start:search_end, 1] - y)**2
        return search_start + np.argmin(dists)

    def _compute_lateral_state(self, x, y, heading, steering_angle, ref_x, ref_y, ref_heading):
        """Compute lateral error, heading error from reference point."""
        x_err = x - ref_x
        y_err = y - ref_y
        lateral_error = -x_err * np.sin(ref_heading) + y_err * np.cos(ref_heading)
        heading_error = _normalize_angle(heading - ref_heading)
        return np.array([lateral_error, heading_error, steering_angle], dtype=np.float64)

    def _longitudinal_lqr(self, v_current, v_reference):
        """Single-step longitudinal LQR: velocity -> acceleration."""
        if v_reference <= self._stopping_velocity and v_current <= self._stopping_velocity:
            return -self._stopping_gain * (v_current - v_reference)

        A = 1.0
        B = self._tracking_horizon * self.dt
        state_error = A * v_current - v_reference
        accel = -1.0 / (B * self._q_lon * B + self._r_lon) * B * self._q_lon * state_error
        return accel

    def _lateral_lqr(self, lateral_state, velocity_profile, curvature_profile):
        """Multi-step lateral LQR: lateral state -> steering rate.

        Propagates the lateral dynamics over the tracking horizon to get
        the effective A, B, g matrices, then solves one-step LQR.
        """
        n = 3  # lateral_error, heading_error, steering_angle
        I = np.eye(n, dtype=np.float64)

        input_matrix = np.zeros((n, 1), dtype=np.float64)
        input_matrix[LateralStateIndex.STEERING_ANGLE] = self.dt

        A = I.copy()
        B = np.zeros((n, 1), dtype=np.float64)
        g = np.zeros(n, dtype=np.float64)

        horizon = min(self._tracking_horizon, len(velocity_profile), len(curvature_profile))

        for step in range(horizon):
            v = velocity_profile[step]
            kappa = curvature_profile[step]

            F = I.copy()
            F[LateralStateIndex.LATERAL_ERROR, LateralStateIndex.HEADING_ERROR] = v * self.dt
            F[LateralStateIndex.HEADING_ERROR, LateralStateIndex.STEERING_ANGLE] = v * self.dt / self._wheelbase

            affine = np.zeros(n, dtype=np.float64)
            affine[LateralStateIndex.HEADING_ERROR] = -v * kappa * self.dt

            A = F @ A
            B = F @ B + input_matrix
            g = F @ g + affine

        # Solve one-step LQR: min (Ax + Bu + g)^T Q (Ax + Bu + g) + u^T R u
        state_error_zero_input = A @ lateral_state + g
        # Wrap angles
        for idx in [LateralStateIndex.HEADING_ERROR, LateralStateIndex.STEERING_ANGLE]:
            state_error_zero_input[idx] = _normalize_angle(state_error_zero_input[idx])

        Q, R = self._q_lat, self._r_lat
        steering_rate = float(-np.linalg.inv(B.T @ Q @ B + R) @ B.T @ Q @ state_error_zero_input)
        return steering_rate

    def __call__(self, x, v0, nei_sizes=None, **kwargs):
        """Track reference trajectories using geometric LQR.

        Args:
            x: [B, P, H, 4] reference trajectories (x, y, cos, sin)
            v0: [P] initial velocities
            nei_sizes: ignored (for API compatibility with RecedingMPC)

        Returns:
            x_opt_traj: [1, P, H, 4] tracked trajectories
            u_hist: [P, H, 2] controls (accel, steering_rate) for ego, zeros for neighbors
            status: str
        """
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()

        B, P, H, _ = x.shape
        dt = self.dt

        # Only track ego (index 0), neighbors pass through unchanged
        ref = x[0, 0]  # [H, 4]
        ref_xy = ref[:, :2]
        ref_heading = np.arctan2(ref[:, 3], ref[:, 2])  # [H]

        # Build poses [H, 3] for velocity/curvature profile fitting
        poses = np.column_stack([ref_xy, ref_heading])
        velocity_profile, curvature_profile = compute_velocity_curvature_profiles(
            poses, dt, self._jerk_penalty, self._curvature_rate_penalty
        )

        # Initialize ego state
        ego_x = float(ref[0, 0])
        ego_y = float(ref[0, 1])
        ego_heading = float(ref_heading[0])
        ego_v = float(v0[0]) if not isinstance(v0, (int, float)) else float(v0)
        ego_steering = 0.0

        # Output trajectory
        out_traj = np.zeros((H, 4), dtype=np.float64)
        out_traj[0] = ref[0]
        u_hist = np.zeros((P, H, 2), dtype=np.float64)

        closest_idx = 0

        for k in range(H - 1):
            # 1. Find closest reference point (geometric, monotonic)
            closest_idx = self._find_closest_ref(ego_x, ego_y, ref_xy, closest_idx)

            # 2. Compute lateral state
            lateral_state = self._compute_lateral_state(
                ego_x, ego_y, ego_heading, ego_steering,
                ref_xy[closest_idx, 0], ref_xy[closest_idx, 1], ref_heading[closest_idx],
            )

            # 3. Get reference velocity at lookahead
            lookahead_idx = min(closest_idx + self._tracking_horizon, len(velocity_profile) - 1)
            v_ref = velocity_profile[lookahead_idx]

            # 4. Get curvature profile from closest point forward
            curv_start = closest_idx
            curv_end = min(closest_idx + self._tracking_horizon, len(curvature_profile))
            curv_slice = curvature_profile[curv_start:curv_end]
            # Pad if needed
            if len(curv_slice) < self._tracking_horizon:
                curv_slice = np.pad(curv_slice, (0, self._tracking_horizon - len(curv_slice)),
                                    mode='edge')

            # 5. Longitudinal LQR → accel
            accel = self._longitudinal_lqr(ego_v, v_ref)

            # 6. Lateral LQR → steering_rate
            # Build velocity profile for lateral LQR (assume constant accel)
            vel_profile_for_lateral = _generate_profile(
                ego_v, np.full(self._tracking_horizon, accel), dt
            )[:self._tracking_horizon]
            vel_profile_for_lateral = np.maximum(vel_profile_for_lateral, 0.01)  # avoid zero

            steering_rate = self._lateral_lqr(lateral_state, vel_profile_for_lateral, curv_slice)

            # Store controls
            u_hist[0, k, 0] = accel
            u_hist[0, k, 1] = steering_rate

            # 7. Integrate bicycle model
            ego_x += ego_v * np.cos(ego_heading) * dt
            ego_y += ego_v * np.sin(ego_heading) * dt
            ego_heading += ego_v * np.tan(ego_steering) / self._wheelbase * dt
            ego_v += accel * dt
            ego_v = max(ego_v, 0.0)  # no reverse
            ego_steering += steering_rate * dt
            ego_steering = np.clip(ego_steering, -MAX_STEERING_ANGLE, MAX_STEERING_ANGLE)

            # Store output
            out_traj[k + 1, 0] = ego_x
            out_traj[k + 1, 1] = ego_y
            out_traj[k + 1, 2] = np.cos(ego_heading)
            out_traj[k + 1, 3] = np.sin(ego_heading)

        # Build full output: ego tracked, neighbors unchanged
        x_opt = np.copy(x[0])  # [P, H, 4]
        x_opt[0] = out_traj

        return x_opt[None], u_hist, 'Solve_Succeeded'