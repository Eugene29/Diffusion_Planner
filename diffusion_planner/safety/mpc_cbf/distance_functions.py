"""
Distance computation functions for collision avoidance using CasADi.

Supports multiple distance representations:
- Capsule: Line segment + radius representation
- Circles: 3-circle approximation along vehicle axis
- SAT: Separating Axis Theorem for rectangles
"""
import casadi as ca
import numpy as np

from diffusion_planner.safety.mpc_cbf.vehicle_params import REAR_AXLE_TO_CENTER


# ============================================================
# Capsule Geometry Functions
# ============================================================
def get_capsule_from_cog(x, y, yaw, length, width):
    """
    Represent vehicle as a capsule (line segment + radius) using CasADi symbols.
    Reference point (x, y) is at geometric CENTER.

    Returns: (p1, p2, radius) where p1, p2 are spine endpoints
    """
    radius = width / 2
    half_spine = length / 2
    p1 = ca.vertcat(x - half_spine * ca.cos(yaw), y - half_spine * ca.sin(yaw))
    p2 = ca.vertcat(x + half_spine * ca.cos(yaw), y + half_spine * ca.sin(yaw))
    return p1, p2, radius

def get_capsule_from_rear(x, y, yaw, length, width):
    """
    Represent vehicle as a capsule (line segment + radius) using CasADi symbols.
    Reference point (x, y) is at REAR-AXIS.

    Returns: (p1, p2, radius) where p1, p2 are spine endpoints
    """
    radius = width / 2
    half_spine = length / 2
    p1 = ca.vertcat(
        x - (half_spine - REAR_AXLE_TO_CENTER) * ca.cos(yaw), 
        y - (half_spine - REAR_AXLE_TO_CENTER) * ca.sin(yaw)
    )
    p2 = ca.vertcat(
        x + (half_spine + REAR_AXLE_TO_CENTER) * ca.cos(yaw), 
        y + (half_spine + REAR_AXLE_TO_CENTER) * ca.sin(yaw))
    return p1, p2, radius

def segment_distance_sq_casadi(p1, p2, q1, q2):
    """
    CasADi squared distance between two line segments.

    Uses the standard segment-segment distance algorithm with clamping.
    """
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1

    a = ca.dot(u, u)
    b = ca.dot(u, v)
    c = ca.dot(v, v)
    d = ca.dot(u, w)
    e = ca.dot(v, w)

    eps = 1e-10
    denom = a * c - b * b + eps

    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom

    # Clamp s and t to [0, 1]
    s = ca.fmax(0, ca.fmin(1, s))
    t = (b * s + e) / (c + eps)
    t = ca.fmax(0, ca.fmin(1, t))
    s = (b * t - d) / (a + eps)
    s = ca.fmax(0, ca.fmin(1, s))

    closest_on_1 = p1 + s * u
    closest_on_2 = q1 + t * v
    diff = closest_on_1 - closest_on_2
    return ca.dot(diff, diff)


def capsule_distance_casadi(p1, p2, r1, x2, y2, yaw2, l2, w2):
    """
    Compute surface-to-surface distance between two capsules (both center-referenced).
    Returns: spine distance minus both radii (positive = separated, negative = overlapping)
    """
    q1, q2, r2 = get_capsule_from_cog(x2, y2, yaw2, l2, w2)
    spine_dist_sq = segment_distance_sq_casadi(p1, p2, q1, q2)
    spine_dist = ca.sqrt(spine_dist_sq + 1e-10)
    return spine_dist - r1 - r2


# ============================================================
# Circle-based Distance Functions (3 circles per vehicle)
# ============================================================
def get_vehicle_circles_casadi(x, y, yaw, length, width):
    """
    Represent vehicle as 3 circles along its longitudinal axis.
    Reference point (x, y) is at geometric CENTER.

    Returns: list of (cx, cy, radius) tuples
    """
    radius = width / 2
    # Offsets from center: rear, center, front
    half_len = length / 2
    offsets = [-half_len + radius, 0.0, half_len - radius]

    circles = []
    for off in offsets:
        cx = x + off * ca.cos(yaw)
        cy = y + off * ca.sin(yaw)
        circles.append((cx, cy, radius))
    return circles


def circles_min_distance_casadi(ego_x, ego_y, ego_yaw, ego_l, ego_w,
                                 nei_x, nei_y, nei_yaw, nei_l, nei_w):
    """
    Compute minimum surface-to-surface distance between two vehicles using 3-circle representation.
    Both vehicles are center-referenced.

    Returns: minimum distance across all 9 circle pairs (positive = separated, negative = overlapping)
    """
    ego_circles = get_vehicle_circles_casadi(ego_x, ego_y, ego_yaw, ego_l, ego_w)
    nei_circles = get_vehicle_circles_casadi(nei_x, nei_y, nei_yaw, nei_l, nei_w)

    # Compute distances for all 9 pairs
    min_dist = ca.inf
    for (ex, ey, er) in ego_circles:
        for (nx, ny, nr) in nei_circles:
            # Euclidean distance between circle centers minus radii
            center_dist = ca.sqrt((ex - nx)**2 + (ey - ny)**2 + 1e-10)
            surface_dist = center_dist - er - nr
            min_dist = ca.fmin(min_dist, surface_dist)

    return min_dist

def euclidean_distance_casadi(ego_x, ego_y, ego_l, ego_w,
                                 nei_x, nei_y, nei_l, nei_w):
    # Euclidean distance between circle centers minus radii
    r1 = ((ego_l/2)**2 + (ego_w/2)**2)**0.5
    r2 = ((nei_l/2)**2 + (nei_w/2)**2)**0.5
    barrier = (ego_x - nei_x)**2 +  (ego_y - nei_y)**2 - (r1 + r2)**2
    return barrier

def rear_axle_to_center_casadi(x_rear, y_rear, yaw):
    """
    Convert rear axle position to center position.
    """
    x_center = x_rear + REAR_AXLE_TO_CENTER * ca.cos(yaw)
    y_center = y_rear + REAR_AXLE_TO_CENTER * ca.sin(yaw)
    return x_center, y_center


# ============================================================
# SAT (Separating Axis Theorem) Distance Functions
# ============================================================
def get_rect_corners_casadi(x, y, yaw, length, width):
    """
    Get 4 corner points of a rectangle using CasADi symbols.
    Reference point (x, y) is at geometric CENTER.

    Returns: list of 4 (x, y) tuples in order: FL, FR, BR, BL
    """
    cos_h = ca.cos(yaw)
    sin_h = ca.sin(yaw)
    half_l = length / 2
    half_w = width / 2

    # Corners: Front-Left, Front-Right, Back-Right, Back-Left
    corners = [
        (x + half_l * cos_h - half_w * sin_h, y + half_l * sin_h + half_w * cos_h),  # FL
        (x + half_l * cos_h + half_w * sin_h, y + half_l * sin_h - half_w * cos_h),  # FR
        (x - half_l * cos_h + half_w * sin_h, y - half_l * sin_h - half_w * cos_h),  # BR
        (x - half_l * cos_h - half_w * sin_h, y - half_l * sin_h + half_w * cos_h),  # BL
    ]
    return corners


def sat_distance_casadi(x1, y1, yaw1, l1, w1, x2, y2, yaw2, l2, w2):
    """
    Compute signed distance between two rectangles using SAT (CasADi version).
    Original SAT: uses single-axis penetration for negative distance.

    Args:
        x1, y1, yaw1, l1, w1: First rectangle (center-referenced)
        x2, y2, yaw2, l2, w2: Second rectangle (center-referenced)

    Returns:
        Signed distance (positive = separated, negative = overlapping)
    """
    # Get corners
    corners1 = get_rect_corners_casadi(x1, y1, yaw1, l1, w1)
    corners2 = get_rect_corners_casadi(x2, y2, yaw2, l2, w2)

    # Get 4 axis normals (2 from each rectangle's edges)
    # Rect1 axes: edge FL-FR (along length) and edge FR-BR (along width)
    # Normalized edge vectors become axis normals
    cos1, sin1 = ca.cos(yaw1), ca.sin(yaw1)
    cos2, sin2 = ca.cos(yaw2), ca.sin(yaw2)

    # Axes are perpendicular to edges, so we use (cos, sin) and (-sin, cos)
    axes = [
        (cos1, sin1),      # rect1 length axis
        (-sin1, cos1),     # rect1 width axis
        (cos2, sin2),      # rect2 length axis
        (-sin2, cos2),     # rect2 width axis
    ]

    # Project all corners onto each axis and compute gaps
    gaps = []
    for ax, ay in axes:
        # Project rect1 corners
        projs1 = [ax * cx + ay * cy for cx, cy in corners1]
        min1 = ca.fmin(ca.fmin(projs1[0], projs1[1]), ca.fmin(projs1[2], projs1[3]))
        max1 = ca.fmax(ca.fmax(projs1[0], projs1[1]), ca.fmax(projs1[2], projs1[3]))

        # Project rect2 corners
        projs2 = [ax * cx + ay * cy for cx, cy in corners2]
        min2 = ca.fmin(ca.fmin(projs2[0], projs2[1]), ca.fmin(projs2[2], projs2[3]))
        max2 = ca.fmax(ca.fmax(projs2[0], projs2[1]), ca.fmax(projs2[2], projs2[3]))

        # Gap: positive = separated on this axis, negative = overlapping
        gap = ca.fmax(min1 - max2, min2 - max1)
        gaps.append(gap)

    # Reshape gaps into pairs: [rect1_pair, rect2_pair]
    # rect1_pair = (gaps[0], gaps[1]), rect2_pair = (gaps[2], gaps[3])
    gap_rect1_0, gap_rect1_1 = gaps[0], gaps[1]
    gap_rect2_0, gap_rect2_1 = gaps[2], gaps[3]

    # Check if overlapping (all gaps negative)
    all_negative = ca.logic_and(
        ca.logic_and(gap_rect1_0 < 0, gap_rect1_1 < 0),
        ca.logic_and(gap_rect2_0 < 0, gap_rect2_1 < 0)
    )

    # Overlap distance: max of all gaps (closest to zero = min penetration)
    overlap_dist = ca.fmax(ca.fmax(gap_rect1_0, gap_rect1_1), ca.fmax(gap_rect2_0, gap_rect2_1))

    # Non-overlap distance: euclidean from relu'd gaps
    gap_rect1_0_relu = ca.fmax(0, gap_rect1_0)
    gap_rect1_1_relu = ca.fmax(0, gap_rect1_1)
    gap_rect2_0_relu = ca.fmax(0, gap_rect2_0)
    gap_rect2_1_relu = ca.fmax(0, gap_rect2_1)

    dist_rect1 = ca.sqrt(gap_rect1_0_relu**2 + gap_rect1_1_relu**2 + 1e-10)
    dist_rect2 = ca.sqrt(gap_rect2_0_relu**2 + gap_rect2_1_relu**2 + 1e-10)
    nonoverlap_dist = ca.fmax(dist_rect1, dist_rect2)

    # Select based on overlap
    signed_dist = ca.if_else(all_negative, overlap_dist, nonoverlap_dist)

    return signed_dist


def sat_distance_euclidean_casadi(x1, y1, yaw1, l1, w1, x2, y2, yaw2, l2, w2):
    """
    Compute signed distance between two rectangles using SAT with euclidean negative (CasADi).
    For overlapping case, uses sqrt(pen_axis1² + pen_axis2²) instead of single-axis.

    Args:
        x1, y1, yaw1, l1, w1: First rectangle (center-referenced)
        x2, y2, yaw2, l2, w2: Second rectangle (center-referenced)

    Returns:
        Signed distance (positive = separated, negative = overlapping with euclidean depth)
    """
    # Get corners
    corners1 = get_rect_corners_casadi(x1, y1, yaw1, l1, w1)
    corners2 = get_rect_corners_casadi(x2, y2, yaw2, l2, w2)

    # Get 4 axis normals
    cos1, sin1 = ca.cos(yaw1), ca.sin(yaw1)
    cos2, sin2 = ca.cos(yaw2), ca.sin(yaw2)

    axes = [
        (cos1, sin1),      # rect1 length axis
        (-sin1, cos1),     # rect1 width axis
        (cos2, sin2),      # rect2 length axis
        (-sin2, cos2),     # rect2 width axis
    ]

    # Project and compute gaps
    gaps = []
    for ax, ay in axes:
        projs1 = [ax * cx + ay * cy for cx, cy in corners1]
        min1 = ca.fmin(ca.fmin(projs1[0], projs1[1]), ca.fmin(projs1[2], projs1[3]))
        max1 = ca.fmax(ca.fmax(projs1[0], projs1[1]), ca.fmax(projs1[2], projs1[3]))

        projs2 = [ax * cx + ay * cy for cx, cy in corners2]
        min2 = ca.fmin(ca.fmin(projs2[0], projs2[1]), ca.fmin(projs2[2], projs2[3]))
        max2 = ca.fmax(ca.fmax(projs2[0], projs2[1]), ca.fmax(projs2[2], projs2[3]))

        gap = ca.fmax(min1 - max2, min2 - max1)
        gaps.append(gap)

    gap_rect1_0, gap_rect1_1 = gaps[0], gaps[1]
    gap_rect2_0, gap_rect2_1 = gaps[2], gaps[3]

    # Check if overlapping
    all_negative = ca.logic_and(
        ca.logic_and(gap_rect1_0 < 0, gap_rect1_1 < 0),
        ca.logic_and(gap_rect2_0 < 0, gap_rect2_1 < 0)
    )

    # ============================================================
    # Overlap distance: EUCLIDEAN using best rect pair
    # ============================================================
    # Find which rect pair has the axis closest to zero (max gap = min penetration)
    max_gap_rect1 = ca.fmax(gap_rect1_0, gap_rect1_1)
    max_gap_rect2 = ca.fmax(gap_rect2_0, gap_rect2_1)

    # Penetrations (convert negative gaps to positive)
    pen_rect1_0 = -gap_rect1_0
    pen_rect1_1 = -gap_rect1_1
    pen_rect2_0 = -gap_rect2_0
    pen_rect2_1 = -gap_rect2_1

    # Euclidean penetration for each rect pair
    eucl_pen_rect1 = ca.sqrt(pen_rect1_0**2 + pen_rect1_1**2 + 1e-10)
    eucl_pen_rect2 = ca.sqrt(pen_rect2_0**2 + pen_rect2_1**2 + 1e-10)

    # Select the rect pair with axis closest to zero (max gap)
    # If max_gap_rect1 > max_gap_rect2, use rect1's pair
    overlap_dist = ca.if_else(
        max_gap_rect1 > max_gap_rect2,
        -eucl_pen_rect1,
        -eucl_pen_rect2
    )

    # ============================================================
    # Non-overlap distance: same as original
    # ============================================================
    gap_rect1_0_relu = ca.fmax(0, gap_rect1_0)
    gap_rect1_1_relu = ca.fmax(0, gap_rect1_1)
    gap_rect2_0_relu = ca.fmax(0, gap_rect2_0)
    gap_rect2_1_relu = ca.fmax(0, gap_rect2_1)

    dist_rect1 = ca.sqrt(gap_rect1_0_relu**2 + gap_rect1_1_relu**2 + 1e-10)
    dist_rect2 = ca.sqrt(gap_rect2_0_relu**2 + gap_rect2_1_relu**2 + 1e-10)
    nonoverlap_dist = ca.fmax(dist_rect1, dist_rect2)

    # Select based on overlap
    signed_dist = ca.if_else(all_negative, overlap_dist, nonoverlap_dist)

    return signed_dist

def compute_distance(distance_type, ego_x, ego_y, ego_yaw, ego_l, ego_w,
                        nei_x, nei_y, nei_yaw, nei_l, nei_w,
                        ego_capsule=None):
    """
    Compute distance between ego and neighbor using the configured distance type.

    Args:
        ego_capsule: Optional precomputed (p1, p2, r1) tuple for capsule mode.
                        If provided, avoids recomputing ego capsule geometry.
    """
    if distance_type == 'capsule':
        if ego_capsule is not None:
            p1, p2, r1 = ego_capsule
        else:
            p1, p2, r1 = get_capsule_from_cog(ego_x, ego_y, ego_yaw, ego_l, ego_w)
        return capsule_distance_casadi(
            p1, p2, r1,
            nei_x, nei_y, nei_yaw, nei_l, nei_w
        )
    elif distance_type == 'sat':
        return sat_distance_casadi(
            ego_x, ego_y, ego_yaw, ego_l, ego_w,
            nei_x, nei_y, nei_yaw, nei_l, nei_w
        )
    elif distance_type == 'sat_euclidean':
        return sat_distance_euclidean_casadi(
            ego_x, ego_y, ego_yaw, ego_l, ego_w,
            nei_x, nei_y, nei_yaw, nei_l, nei_w
        )
    elif distance_type == 'circles':
        return circles_min_distance_casadi(
            ego_x, ego_y, ego_yaw, ego_l, ego_w,
            nei_x, nei_y, nei_yaw, nei_l, nei_w
        )
    elif distance_type == 'euclidean':
        return euclidean_distance_casadi(
            ego_x, ego_y, ego_l, ego_w,
            nei_x, nei_y, nei_l, nei_w
        )