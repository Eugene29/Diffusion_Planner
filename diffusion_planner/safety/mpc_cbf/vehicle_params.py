"""Vehicle parameters for NuPlan Pacifica."""

# NuPlan Pacifica vehicle parameters
EGO_WHEELBASE = 3.089       # [m] from NuPlan
EGO_LENGTH = 5.176      # [m] total length
EGO_WIDTH = 2.297       # [m]
# Distance from rear axle to center of gravity
REAR_AXLE_TO_CENTER = 1.67  # cog_position_from_rear_axle from nuplan

# NuPlan control limits (from ilqr_tracker.yaml)
MAX_STEERING_ANGLE = 1.047197  # [rad] ~60 degrees (pi/3)
MAX_STEERING_RATE = 0.5        # [rad/s]
MAX_EGO_ACCELERATION = 3