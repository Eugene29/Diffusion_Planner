"""
MPC with Bicycle Dynamics and Collision Avoidance using CasADi + IPOPT

States:   [x, y, yaw, v]  (rear axle reference for dynamics)
Controls: [delta, a]      (steering angle, acceleration)

Safety modes:
  - 'none':   No collision constraints
  - 'direct': Hard distance constraint (dist >= d_margin)
  - 'cbf':    CBF constraint (h_{k+1} - h_k >= -gamma * h_k)
"""
import time
import casadi as ca
import numpy as np
import torch

from diffusion_planner.safety.mpc_cbf.vehicle_params import (
    EGO_WHEELBASE, EGO_LENGTH, EGO_WIDTH, MAX_STEERING_ANGLE, MAX_STEERING_RATE, MAX_EGO_ACCELERATION
)
from diffusion_planner.safety.mpc_cbf.distance_functions import (
    compute_distance, get_capsule_from_cog, rear_axle_to_center_casadi
)

# ============================================================
# MPC Controller with Configurable Distance Function
# ============================================================
class MPC:
    """
    MPC controller with bicycle dynamics and collision avoidance.

    NOTE:
      - Ego uses REAR AXLE reference (for bicycle dynamics validity).
      - Neighbors use CENTER reference.
      - Distance computation shifts ego to center internally.

    Cost modes:
      - 'position': Standard (x, y, yaw) position error cost
      - 'cross_track': Cross-track error (perpendicular to closest point on path)
    """

    # Available distance function types
    DISTANCE_TYPES = ['capsule', 'sat', 'sat_euclidean', 'circles', 'euclidean']
    # Available cost modes
    COST_MODES = ['position', 'cross_track']

    def __init__(self, N=80, n_neighbors=10, safety_mode='direct',
                 ego_length=EGO_LENGTH, ego_width=EGO_WIDTH,
                 d_margin=0.01, cbf_gamma=0.5, use_jit=False, dt=0.1,
                 distance_type='capsule', cost_mode='cross_track',
                 cross_track_weight=10.0, heading_weight=5.0, velocity_weight=0.0,
                 softmin_tau=1.0):
        """
        Args:
            N: Prediction horizon
            n_neighbors: Maximum number of neighbor vehicles
            safety_mode: 'none', 'direct', or 'cbf'
            ego_length, ego_width: Ego vehicle dimensions
            d_margin: Safety margin buffer [m]
            cbf_gamma: CBF decay rate in (0, 1]. Lower = more conservative.
            use_jit: Enable JIT compilation
            dt: Timestep [s]
            distance_type: 'capsule', 'sat', or 'sat_euclidean'
            cost_mode: 'position' or 'cross_track'
            cross_track_weight: Weight for cross-track error (perpendicular to path)
            heading_weight: Weight for heading error
            softmin_tau: Temperature for soft-min (smaller = sharper selection)
        """
        if distance_type not in self.DISTANCE_TYPES:
            raise ValueError(f"distance_type must be one of {self.DISTANCE_TYPES}, got '{distance_type}'")
        if cost_mode not in self.COST_MODES:
            raise ValueError(f"cost_mode must be one of {self.COST_MODES}, got '{cost_mode}'")

        self.N = N
        self.n_neighbors = n_neighbors
        self.safety_mode = safety_mode
        self.ego_length = ego_length
        self.ego_width = ego_width
        self.d_margin = d_margin
        self.cbf_gamma = cbf_gamma
        self.dt = dt
        self.use_jit = use_jit
        self.distance_type = distance_type
        self.cost_mode = cost_mode
        self.cross_track_weight = cross_track_weight
        self.heading_weight = heading_weight
        self.velocity_weight = velocity_weight
        self.softmin_tau = softmin_tau
        self.warm_start = None

        print(f"Building MPC solver (distance_type='{distance_type}', cost_mode='{cost_mode}', safety_mode='{safety_mode})...")
        t0 = time.perf_counter()
        self._build_solver()
        print(f"MPC build complete: {(time.perf_counter() - t0)*1000:.2f} ms")

    def _build_solver(self):
        """Build CasADi NLP solver with collision constraints."""
        N = self.N
        n_nei = self.n_neighbors
        dt = self.dt
        L = EGO_WHEELBASE

        # Parameter layout: [x0(3), v0(1), delta0(1), u_prev(2), ego_ref(N*3), nei_trajs(n_nei*(N+1)*3), nei_dims(n_nei*2)]
        n_ego_params = 3 + 1 + 1 + 2 + N * 3
        n_nei_params = n_nei * (N + 1) * 3 + n_nei * 2
        n_params = n_ego_params + n_nei_params

        self.P = ca.SX.sym('P', n_params)

        # Parse parameters
        idx = 0
        x0_param = self.P[idx:idx+3]  # [x, y, yaw] at rear axle
        idx += 3
        v0_param = self.P[idx]
        idx += 1
        delta0_param = self.P[idx]  # initial steering angle (state)
        idx += 1
        u_prev_param = self.P[idx:idx+2]  # [steering_rate_prev, accel_prev]
        idx += 2
        ego_ref_flat = self.P[idx:idx+N*3]
        idx += N * 3
        nei_traj_start = idx
        idx += n_nei * (N + 1) * 3
        nei_dims_start = idx

        # Decision variables: X[k] = state at k+1, U[k] = control at k
        opt_vars = []
        self.lbx = []
        self.ubx = []

        X = []
        for k in range(N):
            X_k = ca.SX.sym(f'X_{k}', 5)  # [x, y, yaw, v, delta]
            X.append(X_k)
            opt_vars.append(X_k)
            self.lbx += [-ca.inf, -ca.inf, -ca.inf, 0, -MAX_STEERING_ANGLE]
            self.ubx += [ca.inf, ca.inf, ca.inf, ca.inf, MAX_STEERING_ANGLE]

        U = []
        for k in range(N):
            U_k = ca.SX.sym(f'U_{k}', 2)  # [steering_rate, accel]
            U.append(U_k)
            opt_vars.append(U_k)
            self.lbx += [-MAX_STEERING_RATE, -MAX_EGO_ACCELERATION]
            self.ubx += [MAX_STEERING_RATE, MAX_EGO_ACCELERATION]

        opt_vars = ca.vertcat(*opt_vars)
        self.n_opt = opt_vars.shape[0]

        # Cost weights
        Q = ca.DM(np.diag([10.0, 10.0, 5.0, 0.0, 0.0]))  # [x, y, yaw, v, delta]
        R = ca.DM(np.diag([1.0, 0.1]))               # [steering_rate, a]
        R_rate = ca.DM(np.diag([10.0, 1.0]))         # [steering_rate_change, a_rate]

        J = 0
        g = []
        self.lbg = []
        self.ubg = []

        # Tracking cost and dynamics constraints
        for k in range(N):
            # Reference for timestep k+1
            ref_k = ego_ref_flat[k*3:(k+1)*3]  # [x, y, yaw]

            # Stage cost based on cost mode
            if self.cost_mode == 'position':
                # Standard position-based cost
                state_err = X[k][:3] - ref_k
                yaw_err = ca.atan2(ca.sin(state_err[2]), ca.cos(state_err[2]))
                state_err_full = ca.vertcat(state_err[0], state_err[1], yaw_err, 0, 0)
                # state_err_full = ca.vertcat(state_err[0], state_err[1], 0, 0)
                J += ca.mtimes([state_err_full.T, Q, state_err_full])

            elif self.cost_mode == 'cross_track':
                # Cross-track cost with soft-min closest point projection
                tau = self.softmin_tau

                # Compute squared distances to all reference points
                dist_sq_list = []
                for j in range(N):
                    ref_j_x = ego_ref_flat[j*3]
                    ref_j_y = ego_ref_flat[j*3 + 1]
                    d_sq = (X[k][0] - ref_j_x)**2 + (X[k][1] - ref_j_y)**2
                    dist_sq_list.append(d_sq)

                # Soft-min weights: w_j = exp(-d_j^2 / tau)
                # DO NOT REMOVE THIS COMMENT - Prior implementation:
                # weights = [ca.exp(-d / tau) for d in dist_sq_list]
                # total_weight = sum(weights) + 1e-10  # avoid division by zero

                # Log-softmax implementation for numerical stability
                log_weights = [-d / tau for d in dist_sq_list]
                max_lw = log_weights[0]
                for lw in log_weights[1:]:
                    max_lw = ca.fmax(max_lw, lw)
                weights = [ca.exp(lw - max_lw) for lw in log_weights]
                total_weight = sum(weights)  # At least one weight is 1.0, no epsilon needed

                # Weighted average of reference points
                closest_ref_x = sum(w * ego_ref_flat[j*3] for j, w in enumerate(weights)) / total_weight
                closest_ref_y = sum(w * ego_ref_flat[j*3+1] for j, w in enumerate(weights)) / total_weight
                closest_ref_yaw = sum(w * ego_ref_flat[j*3+2] for j, w in enumerate(weights)) / total_weight

                # Cross-track: perpendicular distance to closest ref heading
                dx = X[k][0] - closest_ref_x
                dy = X[k][1] - closest_ref_y
                cross_track = dx * ca.sin(closest_ref_yaw) - dy * ca.cos(closest_ref_yaw)

                # Heading error with wrapping
                heading_err = ca.atan2(ca.sin(X[k][2] - closest_ref_yaw),
                                       ca.cos(X[k][2] - closest_ref_yaw))

                J += self.cross_track_weight * cross_track**2
                J += self.heading_weight * heading_err**2

                # Velocity magnitude matching
                if k < N - 1:
                    # Reference velocity: magnitude of (ref[k+1] - ref[k]) / dt
                    ref_k_x = ego_ref_flat[k*3]
                    ref_k_y = ego_ref_flat[k*3 + 1]
                    ref_kp1_x = ego_ref_flat[(k+1)*3]
                    ref_kp1_y = ego_ref_flat[(k+1)*3 + 1]
                    v_ref = ca.sqrt((ref_kp1_x - ref_k_x)**2 + (ref_kp1_y - ref_k_y)**2 + 1e-10) / dt

                    # Optimized trajectory velocity: use state variable v
                    v_opt = X[k][3]  # velocity is 4th state component

                    # Velocity error cost
                    J += self.velocity_weight * (v_opt - v_ref)**2

            J += ca.mtimes([U[k].T, R, U[k]])

            # Control rate cost
            if k == 0:
                du = U[k] - u_prev_param
            else:
                du = U[k] - U[k-1]
            J += ca.mtimes([du.T, R_rate, du])

            # Bicycle dynamics: X[k] = f(X[k-1], U[k])
            # States: [x, y, yaw, v, delta], Controls: [steering_rate, accel]
            # yaw rate uses CURRENT delta (state), matching nuplan's motion model
            if k == 0:
                x_prev, y_prev, yaw_prev, v_prev = x0_param[0], x0_param[1], x0_param[2], v0_param
                delta_prev = delta0_param
            else:
                x_prev, y_prev, yaw_prev, v_prev = X[k-1][0], X[k-1][1], X[k-1][2], X[k-1][3]
                delta_prev = X[k-1][4]
            sr_k, a_k = U[k][0], U[k][1]
            x_next = x_prev + v_prev * ca.cos(yaw_prev) * dt
            y_next = y_prev + v_prev * ca.sin(yaw_prev) * dt
            yaw_next = yaw_prev + (v_prev / L) * ca.tan(delta_prev) * dt
            v_next = v_prev + a_k * dt
            delta_next = delta_prev + sr_k * dt
            g.append(X[k] - ca.vertcat(x_next, y_next, yaw_next, v_next, delta_next))
            self.lbg += [0, 0, 0, 0, 0]
            self.ubg += [0, 0, 0, 0, 0]

        # Safety constraints
        if self.safety_mode != 'none':
            for k in range(N):
                # Ego position at timestep k+1 (rear axle) - decision variables
                ego_x_rear, ego_y_rear = X[k][0], X[k][1]
                # Use reference yaw for capsule orientation (no dh/dyaw gradient)
                ego_yaw = ego_ref_flat[2 + 3*k]
                # Shift ego to center for capsule computation
                ego_x_center, ego_y_center = rear_axle_to_center_casadi(ego_x_rear, ego_y_rear, ego_yaw)

                # Precompute ego capsule once per timestep (for capsule distance mode)
                ego_capsule = None
                if self.distance_type == 'capsule':
                    ego_capsule = get_capsule_from_cog(
                        ego_x_center, ego_y_center, ego_yaw, self.ego_length, self.ego_width
                    )

                # Precompute next ego capsule for CBF mode
                ego_capsule_next = None
                if self.safety_mode == 'cbf' and k < N - 1 and self.distance_type == 'capsule':
                    ego_x_rear_next, ego_y_rear_next = X[k+1][0], X[k+1][1]
                    ego_yaw_next = ego_ref_flat[2 + 3*(k+1)] if k + 1 < N else ego_ref_flat[2 + 3*(N-1)]
                    ego_x_center_next, ego_y_center_next = rear_axle_to_center_casadi(
                        ego_x_rear_next, ego_y_rear_next, ego_yaw_next
                    )
                    ego_capsule_next = get_capsule_from_cog(
                        ego_x_center_next, ego_y_center_next, ego_yaw_next, self.ego_length, self.ego_width
                    )

                for nei_idx in range(n_nei):
                    # Neighbor at timestep k+1 (already center-referenced)
                    nei_base = nei_traj_start + nei_idx * (N + 1) * 3
                    nei_t = nei_base + (k + 1) * 3
                    nei_x, nei_y, nei_yaw = self.P[nei_t], self.P[nei_t+1], self.P[nei_t+2]

                    # Neighbor dimensions
                    nei_dim_idx = nei_dims_start + nei_idx * 2
                    nei_length, nei_width = self.P[nei_dim_idx], self.P[nei_dim_idx+1]

                    # TODO: increase d-margine based on the diagonal distance to the corner?
                    # Distance (h_k = dist - d_margin)
                    h_k = compute_distance(
                        self.distance_type,
                        ego_x_center, ego_y_center, ego_yaw, self.ego_length, self.ego_width,
                        nei_x, nei_y, nei_yaw, nei_length, nei_width,
                        ego_capsule=ego_capsule
                    ) - self.d_margin

                    if self.safety_mode == 'direct':
                        # Hard constraint: h_k >= 0
                        g.append(h_k)
                        # g.append(h_k + slack_vars[k*n_nei + nei_idx])
                        self.lbg.append(0)
                        self.ubg.append(ca.inf)

                    elif self.safety_mode == 'cbf':
                        # TODO: can improve cbf performance by caching h_k_next.
                        # CBF: h_{k+1} - h_k >= -gamma * h_k
                        # Equivalently: h_{k+1} >= (1 - gamma) * h_k
                        if k < N - 1:
                            # Next ego state (shift to center) - recompute for non-capsule modes
                            if self.distance_type != 'capsule':
                                ego_x_rear_next, ego_y_rear_next = X[k+1][0], X[k+1][1]
                                ego_yaw_next = ego_ref_flat[2 + 3*(k+1)] if k + 1 < N else ego_ref_flat[2 + 3*(N-1)]
                                ego_x_center_next, ego_y_center_next = rear_axle_to_center_casadi(
                                    ego_x_rear_next, ego_y_rear_next, ego_yaw_next
                                )

                            # Next neighbor state
                            nei_t_next = nei_base + (k + 2) * 3
                            nei_x_next = self.P[nei_t_next]
                            nei_y_next = self.P[nei_t_next + 1]
                            nei_yaw_next = self.P[nei_t_next + 2]

                            h_k_next = compute_distance(
                                self.distance_type,
                                ego_x_center_next, ego_y_center_next, ego_yaw_next, self.ego_length, self.ego_width,
                                nei_x_next, nei_y_next, nei_yaw_next, nei_length, nei_width,
                                ego_capsule=ego_capsule_next
                            ) - self.d_margin

                            # CBF constraint: h_{k+1} - h_k + gamma * h_k >= 0
                            # NOTE: Non-linear? 
                            cbf_constraint = h_k_next + (self.cbf_gamma-1) * h_k
                            g.append(cbf_constraint)
                            self.lbg.append(0)
                            self.ubg.append(ca.inf)
                        else:
                            # Terminal constraint: h_k >= 0
                            g.append(h_k)
                            self.lbg.append(0)
                            self.ubg.append(ca.inf)

        
        # Build NLP
        g = ca.vertcat(*g)
        self.opt_vars = opt_vars
        nlp = {'x': opt_vars, 'f': J, 'g': g, 'p': self.P}

        # IPOPT
        opts = {
            'print_time': 0,
            'ipopt': {
                'print_level': 0,
                'max_iter': 200,
                'tol': 1e-4,
                'acceptable_tol': 1e-3,
                'acceptable_obj_change_tol': 1e-3,
            }
        }
        if self.use_jit:
            opts['jit'] = True
            opts['jit_options'] = {'flags': ['-O3']}
            opts['compiler'] = 'shell'
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        
        self.n_params = n_params
        self.nei_traj_start = nei_traj_start
        self.nei_dims_start = nei_dims_start

    def reset_warm_start(self):
        """Reset MPC state for new scenario."""
        self.warm_start = None

    def solve(self, v0, delta0, u_prev, ego_ref, neighbor_trajs=None, neighbor_dims=None,
              neighbor_mask=None):
        """
        Solve MPC problem.

        Args:
            v0: Initial velocity [m/s]
            delta0: Initial steering angle [rad]
            u_prev: [2] previous control (steering_rate, accel)
            ego_ref: [N+1, 4] reference trajectory (x, y, cos, sin) at REAR AXLE
                     x0 is extracted from ego_ref[0], reference points from ego_ref[1:]
            neighbor_trajs: [n_neighbors, N+1, 4] neighbor trajectories (x, y, cos, sin) at CENTER
            neighbor_dims: [n_neighbors, 2] dimensions (length, width)
            neighbor_mask: [n_neighbors] bool, True = inactive

        Returns:
            X_opt: [N+1, 4] optimal trajectory (x, y, cos, sin) at REAR AXLE
            U_opt: [N, 2] optimal controls (steering_rate, accel)
            solve_info: dict with solve_time, status, cost
        """
        t_total = time.perf_counter()
        N = self.N
        n_nei = self.n_neighbors

        # Convert to numpy
        if isinstance(ego_ref, torch.Tensor):
            ego_ref = ego_ref.detach().cpu().numpy()
        if isinstance(u_prev, torch.Tensor):
            u_prev = u_prev.detach().cpu().numpy()

        u_prev = np.asarray(u_prev, dtype=np.float64).flatten()

        assert ego_ref.shape == (N + 1, 4), f"Expected ego_ref shape ({N + 1}, 4), got {ego_ref.shape}"
        assert u_prev.shape == (2,), f"Expected u_prev shape (2,), got {u_prev.shape}"

        # Extract x0 from ego_ref[0], use ego_ref[1:] for reference points
        x0 = ego_ref[0]
        ego_ref_points = ego_ref[1:]  # [N, 4] for timesteps 1..N

        # Convert (x, y, cos, sin) to (x, y, yaw) - vectorized
        x0_yaw = np.arctan2(x0[3], x0[2])
        x0_xyz = np.array([x0[0], x0[1], x0_yaw])

        ego_ref_yaw = np.arctan2(ego_ref_points[:, 3], ego_ref_points[:, 2])
        ego_ref_xyz = np.column_stack([ego_ref_points[:, 0], ego_ref_points[:, 1], ego_ref_yaw])
        ego_ref_flat = ego_ref_xyz.ravel()

        # Process neighbor trajectories
        if neighbor_trajs is None:
            nei_trajs_flat = np.full(n_nei * (N + 1) * 3, 1e6)
            nei_dims_flat = np.ones(n_nei * 2)
        else:
            if isinstance(neighbor_trajs, torch.Tensor):
                neighbor_trajs = neighbor_trajs.detach().cpu().numpy()
            if isinstance(neighbor_dims, torch.Tensor):
                neighbor_dims = neighbor_dims.detach().cpu().numpy()

            neighbor_trajs = neighbor_trajs.copy()

            # Apply mask - set masked neighbors far away
            if neighbor_mask is not None:
                if isinstance(neighbor_mask, torch.Tensor):
                    neighbor_mask = neighbor_mask.cpu().numpy()
                mask_expanded = neighbor_mask[:, None, None]
                neighbor_trajs[:len(neighbor_mask), :, :2] = np.where(
                    mask_expanded, 1e6, neighbor_trajs[:len(neighbor_mask), :, :2]
                )

            # Convert (x, y, cos, sin) to (x, y, yaw) - vectorized
            n_actual = min(neighbor_trajs.shape[0], n_nei)
            nei_trajs_converted = np.zeros((n_nei, N + 1, 3))
            nei_trajs_converted[:n_actual, :, 0] = neighbor_trajs[:n_actual, :, 0]
            nei_trajs_converted[:n_actual, :, 1] = neighbor_trajs[:n_actual, :, 1]
            nei_trajs_converted[:n_actual, :, 2] = np.arctan2(
                neighbor_trajs[:n_actual, :, 3], neighbor_trajs[:n_actual, :, 2]
            )
            nei_trajs_converted[n_actual:, :, :2] = 1e6
            nei_trajs_flat = nei_trajs_converted.ravel()

            # Neighbor dimensions
            nei_dims_flat = np.ones(n_nei * 2)
            n_dims = min(neighbor_dims.shape[0], n_nei)
            nei_dims_flat[:n_dims*2] = neighbor_dims[:n_dims].ravel()

        p_val = np.concatenate([
            x0_xyz, [v0], [delta0], u_prev, ego_ref_flat, nei_trajs_flat, nei_dims_flat
        ])

        # Initialize trajectory to ref_trajectory
        # TODO: also try initializing control input and its delta to help convergence. 
        X_init = np.zeros((N, 5))
        X_init[:, :3] = ego_ref_xyz[:, :3]  # initialize x, y, yaw with reference
        X_init[:, 3] = v0  # initialize velocity with initial velocity
        X_init[:, 4] = delta0  # initialize steering angle with current
        U_init = np.zeros((N, 2))
        x0_nlp = np.concatenate([X_init.ravel(), U_init.ravel()])
        # n_slack_vars = N*n_nei
        # x0_nlp = np.concatenate([X_init.ravel(), U_init.ravel(), np.zeros(n_slack_vars)])

        # Solve
        # print("Calling solver...")
        t_start = time.perf_counter()
        sol = self.solver(
            x0=x0_nlp, p=p_val,
            lbx=self.lbx, ubx=self.ubx,
            lbg=self.lbg, ubg=self.ubg,
        )
        solve_time = (time.perf_counter() - t_start) * 1000
        # print(f"  self.solver time: {solve_time:.2f} ms", flush=True)

        opt_sol = sol['x'].full().flatten()
        status = self.solver.stats()['return_status']

        # Parse solution
        n_states = N * 5
        X_raw = opt_sol[:n_states].reshape(N, 5)  # [x, y, yaw, v, delta]

        # Build X_opt with x0, convert back to (x, y, cos, sin)
        X_opt = np.zeros((N + 1, 4))
        X_opt[0] = x0
        X_opt[1:, 0] = X_raw[:, 0]
        X_opt[1:, 1] = X_raw[:, 1]
        X_opt[1:, 2] = np.cos(X_raw[:, 2])
        X_opt[1:, 3] = np.sin(X_raw[:, 2])

        U_opt = opt_sol[n_states:n_states + N*2].reshape(N, 2)

        solve_info = {
            'solve_time_ms': solve_time,
            'status': status,
            'cost': float(sol['f']),
        }

        # pprint(solve_info)

        return X_opt, U_opt, solve_info


# Global MPC Singleton
_global_mpc = None

def get_mpc_cbf(**kwargs):
    """Get or create global MPC instance (lazy initialization)."""
    global _global_mpc
    if _global_mpc is None:
        _global_mpc = MPC(**kwargs)
    return _global_mpc

def reset_mpc():
    """Reset MPC warm start for new scenario."""
    if _global_mpc is not None:
        _global_mpc.reset_warm_start()
