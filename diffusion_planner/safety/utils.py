import torch
import cvxpy as cp
import numpy as np
import time
from diffusion_planner.model.guidance.collision import COG_TO_REAR
from torch.func import jacrev

from diffusion_planner.model.guidance.collision import (
    distance_between_ego_and_neighbors, center_rect_to_points, batch_signed_distance_rect, COG_TO_REAR
)
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters

#### TIME ####
def syncd_time(enabled=True):
    if enabled:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time()
    return 0

def log_times(time_lst, name="", verbose=True):
    if not verbose:
        return
    
    time_lst.append(syncd_time(verbose))
    for i in range(1, len(time_lst)):
        ith_time = time_lst[i] - time_lst[i-1]
        print(f"{i}th_time: {ith_time:.4f}", flush=True)
    total_time = time_lst[-1] - time_lst[0]
    print(f"{name} total time: {total_time:.3f}", flush=True)
    
#### CBF ####
def gamma(t, T, c_gamma, temp=1):
    """
    Relaxation variable. 
    Goes to 0 when t = 0
    """
    out = torch.cos((T-t)/T * torch.pi / 2) ** temp
    if out < 1e-6: # avoid numerical stability.
        return torch.tensor(0)
    out = c_gamma * out
    return out

def shift_cog_ego_only(x, rev=False):
    """
    Changes only ego trajectory from rear-coordinate frame to cog-coordinate frame. 
    
    :param x: [B, P, H+1, D]
    :param rev: do cog to rear instead.
    """
    if not rev:
        x[:, 0, :, 0] += x[:, 0, :, 2] * COG_TO_REAR # cos
        x[:, 0, :, 1] += x[:, 0, :, 3] * COG_TO_REAR # sin
    else:
        x[:, 0, :, 0] -= x[:, 0, :, 2] * COG_TO_REAR # cos
        x[:, 0, :, 1] -= x[:, 0, :, 3] * COG_TO_REAR # sin
    return x

def shift_cog_all(x, rev=False):
    """
    Changes all trajectory from rear-coordinate frame to cog-coordinate frame. 
    
    :param x: [B, P, H+1, D]
    :param rev: do cog to rear instead.
    """
    if not rev:
        x[..., 0] += x[..., 2] * COG_TO_REAR # cos
        x[..., 1] += x[..., 3] * COG_TO_REAR # sin
    else:
        x[..., 0] -= x[..., 2] * COG_TO_REAR # cos
        x[..., 1] -= x[..., 3] * COG_TO_REAR # sin
    return x

def barrier_safety_diffusion(x, inputs, R):
    distance = distance_between_ego_and_neighbors(x, inputs)
    b = distance - R
    return b, (b,) # additional output for jacrev's use_aux argument

def compute_barriers_and_grads(
        x_denoised_except_ego, x_denoised, inputs, barrier_names, R
    ):
    """
    Compute various barrier functions and its gradients.
    
    Args
    barrier_names: names of barrier functions you want to compute
    """
    barrier_val_dict = {}
    barrier_grad_dict = {}

    for barrier_name in barrier_names:
        if barrier_name == "safety_diffusion":
            db_dx, (b,) = jacrev(barrier_safety_diffusion, has_aux=True)(x_denoised_except_ego, inputs, R)
            db_dx_ego = db_dx[:, 0, 0, 1:, :2]

        barrier_val_dict[barrier_name] = b
        barrier_grad_dict[barrier_name] = db_dx_ego

    return barrier_val_dict, barrier_grad_dict


def solve_QP(x_denoised_except_ego, x_denoised, inputs, barrier_val_dict, 
             barrier_grad_dict, t, T, dt, c_gamma, slack_scale, cbf_gamma):
    """
    Docstring for solve_QP
    
    :param x_denoised_except_ego: [B P H+1 D]
    :param x_denoised: [B P H+1 D]
    :param inputs: Description
    :param barrier_val_dict: Description
    :param barrier_grad_dict: Description
    :param t: Description
    :param T: Description
    :param dt: Description
    """
    dtype = x_denoised.dtype
    dev = x_denoised.device
    B, P, H_p1, D = x_denoised.shape
    H = H_p1 - 1 # horizon except current state
    Pn = (~inputs["neighbor_current_mask"]).sum().item()
    # MAX_STEERING_RATE = 1
    # MAX_ACCELERATION = 1

    gamma_t = gamma(t, T, c_gamma).cpu().numpy()
    dx_ref = (x_denoised - x_denoised_except_ego)[:, 0, 1:, :2].flatten().detach().cpu().numpy()  # [H*2]
    
    r_lst = []
    cons = []

    dx_ego_pos = cp.Variable([H, 2])
    # dx_ego_yaw = cp.Variable([H, 1])
    dx_ego_pos = dx_ego_pos.flatten(order='C')
    # dx_ego_yaw = dx_ego_yaw.flatten(order='C')
    # ego_theta = barrier_val_dict["theta"] # H 1

    if "safety_diffusion" in barrier_val_dict.keys():
        b_safety = barrier_val_dict["safety_diffusion"].detach().cpu().numpy()
        dsafety_dx_ego = barrier_grad_dict["safety_diffusion"]

        dsafety_dx_np = dsafety_dx_ego.flatten(start_dim=1).detach().cpu().numpy()

        r_s = cp.Variable(b_safety.size) # slack variable
        r_lst.append(r_s)
        cons.append(
            dsafety_dx_np @ dx_ego_pos + cbf_gamma*b_safety + slack_scale*r_s + gamma_t 
            >= 0
        )
        cons.append(r_s >= 0)
        
    r_all = cp.hstack(r_lst)
    obj = 0.5 * (
        cp.sum_squares(dx_ego_pos - dx_ref)
        + cp.sum_squares(r_all)
    )
    prob = cp.Problem(cp.Minimize(obj), cons)

    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=1000, polish=True)

    # check feasibility
    if prob.status == "optimal":
        x_opt = x_denoised_except_ego.clone()
        dpos = torch.from_numpy(np.asarray(dx_ego_pos.value)).to(device=dev, dtype=dtype)
        x_opt[:, 0, 1:, :2] += dpos.reshape(B, H, 2)
        # raise RuntimeError()
    else:
        # Falling back to x_denoised
        x_opt = x_denoised
        print(f"QP SOLVER FAILED at t={t:.3f}. Status: {prob.status}", flush=True)

    return x_opt, prob.status