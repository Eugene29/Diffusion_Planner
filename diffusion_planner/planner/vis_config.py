from dataclasses import dataclass


@dataclass
class VisConfig:
    """Configuration for planner rollout visualization."""
    enabled: bool = True
    # Output subdirectory under <PROJECT_ROOT>/fig for saved videos.
    dir: str = ""
    # Render the diffusion denoising intermediates (writes a separate video and exits).
    diffusion: bool = False
