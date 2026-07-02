"""
Paper-quality capsule distance diagram for vehicle collision checking.
Capsule covers entire vehicle (spine = full length, r = width/2).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Arc
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 14,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

# ── Vehicle parameters ──────────────────────────────────────────────
EGO_LENGTH, EGO_WIDTH = 5.176, 2.297
NBR_LENGTH, NBR_WIDTH = 5.176, 2.297

def capsule_params(length, width):
    r = width / 2
    hs = length / 2  # spine extends to full front/rear ends
    return hs, r

# ── Pose ────────────────────────────────────────────────────────────
ego_x, ego_y, ego_yaw = 0.0, 0.0, np.deg2rad(5)
nbr_x, nbr_y, nbr_yaw = 1.5, 4.0, np.deg2rad(20)

# ── Helpers ──────────────────────────────────────────────────────────
def rotation_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])

def rectangle_corners(cx, cy, yaw, length, width):
    R = rotation_matrix(yaw)
    hl, hw = length / 2, width / 2
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    return (R @ corners.T).T + np.array([cx, cy])

def spine_endpoints(cx, cy, yaw, half_spine):
    dx = half_spine * np.cos(yaw)
    dy = half_spine * np.sin(yaw)
    return np.array([cx - dx, cy - dy]), np.array([cx + dx, cy + dy])

def closest_points_on_segments(p1, p2, q1, q2):
    u, v, w = p2 - p1, q2 - q1, p1 - q1
    a, b, c = np.dot(u, u), np.dot(u, v), np.dot(v, v)
    d, e = np.dot(u, w), np.dot(v, w)
    eps = 1e-10
    denom = a * c - b * b + eps
    s = np.clip((b * e - c * d) / denom, 0, 1)
    t = np.clip((b * s + e) / (c + eps), 0, 1)
    s = np.clip((b * t - d) / (a + eps), 0, 1)
    return p1 + s * u, q1 + t * v

def draw_capsule(ax, p1, p2, r, yaw, color, lw=2.0, alpha=0.9):
    """Draw capsule: two half-circle arcs at spine endpoints + tangent lines."""
    perp = np.array([-np.sin(yaw), np.cos(yaw)])
    for sign in [1, -1]:
        s, e = p1 + sign * r * perp, p2 + sign * r * perp
        ax.plot([s[0], e[0]], [s[1], e[1]], color=color, lw=lw, alpha=alpha,
                solid_capstyle='round')
    yaw_deg = np.degrees(yaw)
    ax.add_patch(Arc(p1, 2*r, 2*r, angle=yaw_deg, theta1=90, theta2=270,
                     edgecolor=color, lw=lw, alpha=alpha))
    ax.add_patch(Arc(p2, 2*r, 2*r, angle=yaw_deg, theta1=-90, theta2=90,
                     edgecolor=color, lw=lw, alpha=alpha))

# ── Compute geometry ────────────────────────────────────────────────
hs_e, r_e = capsule_params(EGO_LENGTH, EGO_WIDTH)
hs_n, r_n = capsule_params(NBR_LENGTH, NBR_WIDTH)

p1_e, p2_e = spine_endpoints(ego_x, ego_y, ego_yaw, hs_e)
p1_n, p2_n = spine_endpoints(nbr_x, nbr_y, nbr_yaw, hs_n)

closest_e, closest_n = closest_points_on_segments(p1_e, p2_e, p1_n, p2_n)
D_spine = np.linalg.norm(closest_e - closest_n)
d_capsule = D_spine - r_e - r_n

direction = (closest_n - closest_e) / D_spine
surface_e = closest_e + r_e * direction
surface_n = closest_n - r_n * direction

# ── Figure ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_aspect('equal')

RECT_COLOR    = '#5b9bd5'
CAPSULE_COLOR = '#d95319'
SPINE_COLOR   = '#a2142f'
DIST_COLOR    = '#00853e'
RADIUS_COLOR  = '#7e2f8e'

fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# --- Draw each vehicle ---
for (cx, cy, yaw, L, W, hs, r, label, p1, p2) in [
    (ego_x, ego_y, ego_yaw, EGO_LENGTH, EGO_WIDTH, hs_e, r_e,
     'Ego', p1_e, p2_e),
    (nbr_x, nbr_y, nbr_yaw, NBR_LENGTH, NBR_WIDTH, hs_n, r_n,
     'Neighbor', p1_n, p2_n),
]:
    # Rectangle footprint
    corners = rectangle_corners(cx, cy, yaw, L, W)
    ax.add_patch(plt.Polygon(corners, closed=True, fill=True,
                              facecolor=RECT_COLOR, alpha=0.15,
                              edgecolor=RECT_COLOR, lw=1.2, ls='--'))

    # Capsule
    draw_capsule(ax, p1, p2, r, yaw, CAPSULE_COLOR, lw=2.2)

    # Spine
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
            color=SPINE_COLOR, lw=1.8, ls='-', zorder=3)
    ax.plot(*p1, 'o', color=SPINE_COLOR, ms=4.5, zorder=4)
    ax.plot(*p2, 'o', color=SPINE_COLOR, ms=4.5, zorder=4)

    # Radius annotation
    perp = np.array([-np.sin(yaw), np.cos(yaw)])
    mid_spine = (p1 + p2) / 2
    r_end = mid_spine + r * perp
    ax.annotate('', xy=r_end, xytext=mid_spine,
                arrowprops=dict(arrowstyle='<->', color=RADIUS_COLOR,
                                lw=1.3, shrinkA=0, shrinkB=0))
    r_label_pos = mid_spine + 0.55 * r * perp
    r_label = '$r_e$' if label == 'Ego' else '$r_n$'
    offset = (10, 0) if label == 'Ego' else (-14, 0)
    ax.annotate(r_label, r_label_pos, textcoords="offset points",
                xytext=offset, fontsize=15, color=RADIUS_COLOR,
                fontweight='bold', ha='center', va='center')

# --- Surface-to-surface distance (d_capsule) only ---
ax.annotate('', xy=surface_n, xytext=surface_e,
            arrowprops=dict(arrowstyle='<->', color=DIST_COLOR, lw=2.5,
                            shrinkA=0, shrinkB=0))
mid_surface = (surface_e + surface_n) / 2
ax.annotate(r'$d_{\mathrm{capsule}}$', mid_surface, textcoords="offset points",
            xytext=(-55, -10), fontsize=16, color=DIST_COLOR, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=DIST_COLOR, lw=0.8,
                            connectionstyle='arc3,rad=-0.15'),
            ha='center', va='center')

# --- r segments along projection (subtle) ---
ax.plot([closest_e[0], surface_e[0]], [closest_e[1], surface_e[1]],
        color=RADIUS_COLOR, lw=1.2, ls='--', alpha=0.5)
ax.plot([closest_n[0], surface_n[0]], [closest_n[1], surface_n[1]],
        color=RADIUS_COLOR, lw=1.2, ls='--', alpha=0.5)

# --- Legend ---
legend_elements = [
    patches.Patch(facecolor=RECT_COLOR, alpha=0.15, edgecolor=RECT_COLOR,
                  ls='--', label='Vehicle footprint'),
    Line2D([0], [0], color=CAPSULE_COLOR, lw=2.2, label='Capsule boundary'),
    Line2D([0], [0], color=SPINE_COLOR, lw=1.8, label='Capsule spine'),
    Line2D([0], [0], color=DIST_COLOR, lw=2.5,
           label=r'$d_{\mathrm{capsule}}$'),
    Line2D([0], [0], color=RADIUS_COLOR, lw=1.3, ls='--',
           label='Capsule radius $r$'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=11,
          framealpha=0.95, edgecolor='#cccccc', fancybox=True)

# --- Axes ---
ax.set_xlim(-5, 7)
ax.set_ylim(-3.5, 7.5)
ax.set_xlabel('$x$ [m]', fontsize=14)
ax.set_ylabel('$y$ [m]', fontsize=14)
ax.tick_params(labelsize=12, direction='in', top=True, right=True)
ax.grid(True, alpha=0.2, lw=0.5, color='#aaaaaa')

for spine in ax.spines.values():
    spine.set_linewidth(0.6)
    spine.set_color('#666666')

plt.tight_layout()
plt.savefig('fig/capsule_distance_diagram.png', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.savefig('fig/capsule_distance_diagram.pdf', bbox_inches='tight',
            facecolor='white')
print(f"D_spine = {D_spine:.3f} m, r_e = {r_e:.3f} m, r_n = {r_n:.3f} m")
print(f"d_capsule = {d_capsule:.3f} m")
plt.show()
