import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters

ego_size = [get_pacifica_parameters().length, get_pacifica_parameters().width]

COG_TO_REAR = 1.67
CLIP_DISTANCE = 1.0
INFLATION = 1.0

def og_batch_signed_distance_rect(rect1, rect2):
    '''
    rect1: [B, 4, 2]
    rect2: [B, 4, 2]
    
    return [B] (signed distance between two rectangles)
    '''
    B, _, _ = rect1.shape
    norm_vec = torch.stack([rect1[:, 0] - rect1[:, 1], 
                             rect1[:, 1] - rect1[:, 2], 
                             rect2[:, 0] - rect2[:, 1], 
                             rect2[:, 1] - rect2[:, 2]], dim=1) # [B, 4, 2]
    norm_vec = norm_vec / torch.norm(norm_vec, dim=2, keepdim=True)
    
    proj1 = torch.einsum('bij,bkj->bik', norm_vec, rect1) # [B, 4, 2] * [B, 4, 2] -> [B, 4, 4]
    proj1_min, proj1_max = proj1.min(dim=2)[0], proj1.max(dim=2)[0] # [B, 4] [B, 4]
    
    proj2 = torch.einsum('bij,bkj->bik', norm_vec, rect2) # [B, 4, 2] * [B, 4, 2] -> [B, 4, 4]
    proj2_min, proj2_max = proj2.min(dim=2)[0], proj2.max(dim=2)[0] # [B, 4] [B, 4]
    
    overlap = torch.cat([proj1_min - proj2_max, proj2_min - proj1_max], dim=1) # [B, 8]
    
    positive_distance = torch.where(overlap < 0, 1e5, overlap)
    
    is_overlap = (overlap < 0).all(dim=1)
    distance = torch.where(is_overlap, overlap.max(dim=1).values, positive_distance.min(dim=1).values)   
    
    return distance

def batch_signed_distance_rect(rect1, rect2):
    '''
    rect1: [B, 4, 2]
    rect2: [B, 4, 2]
    
    return [B] (signed distance between two rectangles)
    '''
    # SAT theorem: 
    # Fact: the line that separates two convex shapes must be parallel to one of the
    # edges of the two shapes.
    B, _, _ = rect1.shape

    # get two pairs of normed axes -> B 4 2
    norm_vec = torch.stack([rect1[:, 0] - rect1[:, 1], 
                            rect1[:, 1] - rect1[:, 2], 
                            rect2[:, 0] - rect2[:, 1], 
                            rect2[:, 1] - rect2[:, 2]], dim=1) 
    norm_vec = norm_vec / torch.norm(norm_vec, dim=2, keepdim=True)

    # assert torch.allclose(norm_vec[0, 0] @ norm_vec[0, 1], torch.zeros(B)) # axes are orthogonal
    # assert torch.allclose(norm_vec[0, 2] @ norm_vec[0, 3], torch.zeros(B)) # axes are orthogonal
    # assert torch.allclose(norm_vec[:, 0].T @ norm_vec[:, 1], torch.zeros(B)) # axes are orthogonal

    # project 8 rect corners onto 4 axes -> B 2 4 4
    eight_corners = torch.stack([rect1, rect2], dim=1) # B 2 4 2
    # B 2 4 4 = B n_rect n_rect_corners n_axes
    proj_corners = torch.matmul(eight_corners, norm_vec.unsqueeze(1).transpose(-1, -2))

    # find min gap between rect1 to rect2 and rect2 to rect1 -> B 4
    gaps1 = proj_corners[:, 0].min(dim=1).values - proj_corners[:, 1].max(dim=1).values
    gaps2 = proj_corners[:, 1].min(dim=1).values - proj_corners[:, 0].max(dim=1).values

    # find overall min -> B 2 2 = B n_rect n_axes
    min_overall_gap = torch.stack([gaps1, gaps2], dim=1).max(dim=1).values # find direction of separation.
    # compute negative distance
    overlap_dist = min_overall_gap.max(dim=1).values # .amax(dim=(1,2)) # shortest overlap
    min_overall_gap = min_overall_gap.reshape(B, 2, 2) # shape into two pairs of orthogonal axes (projected val).

    # compute positive distance
    # zero out the negatives (unless overlapped)
    gap_relu = F.relu(min_overall_gap) # relu'd overlap
    # compute the euclidean distance with min gaps. B 2 2 -> B 2
    possible_dist = gap_relu.square().sum(dim=-1).sqrt()
    # extract max dist between two pairs of projection axes B 2 -> B
    nonoverlap_dist = possible_dist.max(dim=-1).values

    # DEBUG
    # SAT_axis_idx = min_overall_gap[26].argmin()
    # SAT_axis_idx = min_overall_gap[26].argmax() # need argmax for collision dist?
    # SAT_axis = norm_vec[26, SAT_axis_idx]
    # print(f"SAT_axis: {SAT_axis}", flush=True)

    # filter negative, positive distance
    # use euclidean distance when not overlapped and shortest 1d gap if overlapped
    is_overlap = (min_overall_gap < 0).all(dim=1).all(dim=1) # dim=1).all(dim=1)
    signed_dist = torch.where(is_overlap, overlap_dist, nonoverlap_dist)

    # rect1[dist == 0][0], rect2[dist == 0][0]

    return signed_dist

def center_rect_to_points(rect):
    '''
    rect: [B, 6] (x, y, cos_h, sin_h, l, w)
    
    return [B, 4, 2] (4 points of the rectangle)
    '''
    
    B, _ = rect.shape
    xy, cos_h, sin_h, lw = rect[:, :2], rect[:, 2], rect[:, 3], rect[:, 4:]
    
    rot = torch.stack([cos_h, -sin_h, sin_h, cos_h], dim=1).reshape(-1, 2, 2) # [B, 2, 2]
    lw = torch.einsum('bj,ij->bij', lw, torch.tensor([[1., 1], [-1, 1], [-1, -1], [1, -1]], device=lw.device) / 2) # [B, 2] * [4, 2] -> [B, 4, 2]
    lw = torch.einsum('bij,bkj->bik', lw, rot) # [B, 4, 2] * [B, 2, 2] -> [B, 4, 2]
    
    rect = xy[:, None, :] + lw # [B, 4, 2]
    
    return rect

def collision_guidance_fn(x, t, cond, inputs, *args, **kwargs) -> torch.Tensor:
    """
    x: [B * Pn+1, T + 1, 4]
    t: [B, 1],
    inputs: Dict[str, torch.Tensor]
    """
    B, P, T, _ = x.shape
    neighbor_current_mask = inputs["neighbor_current_mask"] # [B, Pn]
    
    x: torch.Tensor = x.reshape(B, P, -1, 4)
    mask_diffusion_time = (t < 0.1 and t > 0.005)
    x = torch.where(mask_diffusion_time, x, x.detach())
    
    x = torch.cat([x[:, :, :, :2], 
                    x[:, :, :, 2:].detach() / torch.norm(x[:, :, :, 2:].detach(), dim=-1, keepdim=True)
                ], dim=-1) # [B, P + 1, T, 4]
    
    ego_pred = x[:, :1, 1:, :] # [B, 1, T, 4]
    cos_h, sin_h = ego_pred[..., 2:3], ego_pred[..., 3:4]
    ego_pred = torch.cat([ego_pred[..., 0:1] + cos_h * COG_TO_REAR, ego_pred[..., 1:2] + sin_h * COG_TO_REAR, ego_pred[..., 2:]], dim=-1)
    
    neighbors_pred = x[:, 1:, 1:, :] # [B, P, T, 4]
    
    B, Pn, T, _ = neighbors_pred.shape

    predictions = torch.cat([ego_pred, neighbors_pred.detach()], dim=1) # [B, P + 1, T, 4]
    
    lw = torch.cat([torch.tensor(ego_size, device=predictions.device)[None, None, :].repeat(B, 1, 1),
                    inputs["neighbor_agents_past"][:, :Pn, -1, [7, 6]]], dim=1) # [B, P, 2]
    
    bbox = torch.cat([
        predictions,
        lw.unsqueeze(2).expand(-1, -1, T, -1) + INFLATION
    ], dim=-1) # [B, P, T, 6]
    
    bbox = center_rect_to_points(bbox.reshape(-1, 6)).reshape(B, Pn + 1, T, 4, 2)
    
    ego_bbox = bbox[:, :1, :, :, :].expand(-1, Pn, -1, -1, -1)[~neighbor_current_mask].reshape(-1, 4, 2)
    neighbor_bbox = bbox[:, 1:, :, :, :][~neighbor_current_mask].reshape(-1, 4, 2)
    
    distances = batch_signed_distance_rect(ego_bbox, neighbor_bbox)
    clip_distances = torch.maximum(1 - distances / CLIP_DISTANCE, torch.tensor(0.0, device=distances.device))
            
    reward = - (torch.sum(clip_distances[clip_distances > 1]) / (torch.sum((clip_distances[clip_distances > 1].detach() > 0).float()) + 1e-5) +
                torch.sum(clip_distances[clip_distances <= 1]) / (torch.sum((clip_distances[clip_distances <= 1].detach() > 0).float()) + 1e-5)).exp()
    
    x_aux = torch.autograd.grad(reward.sum(), x, retain_graph=True, allow_unused=True)[0][:, 0, :, :2] # [B, T, 2]
    
    T += 1
    x_mat = torch.einsum("btd,nd->btn", x[:, 0, :, 2:], torch.tensor([[1., 0], [0, 1], [0, -1], [1, 0]], device=x.device)).reshape(B, T, 2, 2)
    
    x_aux = torch.einsum("btij,btj->bti", x_mat, x_aux)
    # x_aux = torch.cat([x_aux[:, :5], torch.zeros_like(x_aux[:, 5:])], dim=1)
    
    x_aux = torch.stack([  
        torch.einsum("bt,it->bi", x_aux[..., 0], torch.tril((-torch.linspace(0, 1, T, device=x.device)).exp().unsqueeze(0).repeat(T, 1))) * 0,
        F.conv1d(
            F.pad(x_aux[:, None, :, 1], (10, 10), mode='replicate'), 
            torch.ones(1, 1, 21, device=x.device) * \
            (- torch.linspace(-2, 2, 21, device=x.device) ** 2 / 4).exp()
        )[:, 0] * 1.0
    ], dim=2)
    x_aux = torch.einsum("btji,btj->bti", x_mat, x_aux) # [B, T, 2]
    
    reward = torch.sum(x_aux.detach() * x[:, 0, :, :2], dim=(1, 2))
    
    return 3.0 * reward

def distance_between_ego_and_neighbors(x, inputs, shift_cog=False) -> torch.Tensor:
    """

    x: [B P H D]
    inputs: Dict[str, torch.Tensor]

    returns: float
    """
    B, P, T, _ = x.shape
    neighbor_current_mask = inputs["neighbor_current_mask"] # [B, Pn]
    
    x: torch.Tensor = x.reshape(B, P, -1, 4)

    # trying guidance at all time. 
    # mask_diffusion_time = (t < 0.1 and t > 0.005)
    # x = torch.where(mask_diffusion_time, x, x.detach())
    
    # attach proper gradient to heading. 
    # BUG: tan happens on 1 value. Think about if we need heading...? how would it help with feasibility? 
    # yaw = torch.tan(x[:, :, :, 2:])
    # yaw_xy = torch.atan(yaw)
    # x2 = torch.cat([x[:, :, :, :2], yaw_xy], dim=-1) # [B, P + 1, T, 4]
    
    # NOTE: if sin_h and cos_h is naively detached, then QP will always minimize sin_h, 
    # cos_h to avoid collision.
    x = torch.cat([
        x[:, :, :, :2], 
        x[:, :, :, 2:].detach() / torch.norm(x[:, :, :, 2:].detach(), dim=-1, keepdim=True)
    ], dim=-1) # [B, P + 1, T, 4]
    
    ego_pred = x[:, :1, 1:, :] # [B, 1, T, 4]
    if shift_cog:
        cos_h, sin_h = ego_pred[..., 2:3], ego_pred[..., 3:4]
        ego_pred = torch.cat([ego_pred[..., 0:1] + cos_h * COG_TO_REAR, ego_pred[..., 1:2] + sin_h * COG_TO_REAR, ego_pred[..., 2:]], dim=-1)
    neighbors_pred = x[:, 1:, 1:, :] # [B, P, T, 4]
        
    B, Pn, T, _ = neighbors_pred.shape

    predictions = torch.cat([ego_pred, neighbors_pred.detach()], dim=1) # [B, P + 1, T, 4]
    
    lw = torch.cat([torch.tensor(ego_size, device=predictions.device)[None, None, :].repeat(B, 1, 1),
                    inputs["neighbor_agents_past"][:, :Pn, -1, [7, 6]]], dim=1) # [B, P, 2]
    
    bbox = torch.cat([
        predictions,
        lw.unsqueeze(2).expand(-1, -1, T, -1)
    ], dim=-1) # [B, P, T, 6]
    
    bbox = center_rect_to_points(bbox.reshape(-1, 6)).reshape(B, Pn + 1, T, 4, 2)
    
    ego_bbox = bbox[:, :1, :, :, :].expand(-1, Pn, -1, -1, -1)[~neighbor_current_mask].reshape(-1, 4, 2)
    neighbor_bbox = bbox[:, 1:, :, :, :][~neighbor_current_mask].reshape(-1, 4, 2)
    # ego_bbox = bbox[:, :1, :, :, :].expand(-1, Pn, -1, -1, -1).reshape(-1, 4, 2)
    # neighbor_bbox = bbox[:, 1:, :, :, :].reshape(-1, 4, 2)
    
    distances = batch_signed_distance_rect(ego_bbox, neighbor_bbox) # [(B Pn H)]
    # distances = og_batch_signed_distance_rect(ego_bbox, neighbor_bbox) # [(B Pn H)]

    return distances

def distance_between_ego_and_neighbors_numpy(agents_array, shift_cog=True):
    """
    NumPy wrapper for distance_between_ego_and_neighbors.
    Computes collision-aware distance from ego to each agent using bounding box geometry.

    Args:
        agents_array: [T, N, 8] numpy array where:
            - T: number of timesteps (history)
            - N: number of agents
            - 8: [x, y, cos_h, sin_h, vx, vy, width, length]
        shift_cog: whether to shift ego position forward (default True for ego at rear axle)

    Returns:
        [N] numpy array of signed distances from ego to each agent
    """
    # Use the last timestep for distance calculation
    last_frame = agents_array[-1]  # [N, 8]
    N = last_frame.shape[0]

    if N == 0:
        return np.array([])

    # Use CPU for data processing
    device = torch.device('cpu')

    # Prepare x in the format expected by distance_between_ego_and_neighbors
    # x: [B, P, T, D] where B=1, P=N+1 (ego + N neighbors), T=2 (need t=0 and t=1), D=4 (x, y, cos_h, sin_h)
    B = 1
    T = 1  # We only use 1 timestep (current state)
    P = N + 1  # ego + neighbors

    # Create x tensor: ego at origin + agents
    x = torch.zeros((B, P, T + 1, 4), device=device, dtype=torch.float32)

    # Ego at timestep 0 and 1 (at origin in ego frame)
    x[:, 0, 0, :] = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device)  # ego at t=0
    x[:, 0, 1, :] = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device)  # ego at t=1

    # Agents at timestep 0 (dummy, not used)
    x[:, 1:, 0, :] = 0.0

    # Agents at timestep 1 (using last frame from agents_array)
    x[:, 1:, 1, 0] = torch.from_numpy(last_frame[:, 0]).to(device)  # x
    x[:, 1:, 1, 1] = torch.from_numpy(last_frame[:, 1]).to(device)  # y
    x[:, 1:, 1, 2] = torch.from_numpy(last_frame[:, 2]).to(device)  # cos_h
    x[:, 1:, 1, 3] = torch.from_numpy(last_frame[:, 3]).to(device)  # sin_h

    # Create inputs dict
    # neighbor_current_mask: [B, Pn] - False means agent exists
    neighbor_current_mask = torch.zeros((B, N), dtype=torch.bool, device=device)

    # neighbor_agents_past: [B, Pn, T_past, D] where we need [:, :, -1, [7, 6]] for length, width
    # agents_array has [x, y, cos_h, sin_h, vx, vy, width, length] at indices [0-7]
    # We need to provide width at index 6 and length at index 7
    neighbor_agents_past = torch.zeros((B, N, 1, 11), device=device, dtype=torch.float32)
    neighbor_agents_past[:, :, 0, 6] = torch.from_numpy(last_frame[:, 6]).to(device)  # width at index 6
    neighbor_agents_past[:, :, 0, 7] = torch.from_numpy(last_frame[:, 7]).to(device)  # length at index 7

    inputs = {
        "neighbor_current_mask": neighbor_current_mask,
        "neighbor_agents_past": neighbor_agents_past
    }

    # Call the PyTorch function
    with torch.no_grad():
        distances_tensor = distance_between_ego_and_neighbors(x, inputs, shift_cog=shift_cog)

    # Convert back to numpy
    distances_numpy = distances_tensor.cpu().numpy()

    return distances_numpy