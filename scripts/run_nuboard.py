#!/usr/bin/env python3
"""
Launch nuBoard for visualizing simulation results.

Usage:
    python run_nuboard.py [RESULT_FOLDER]

If RESULT_FOLDER is not provided, uses the default configured in the script.
"""

import os
import sys

# Set environment variables BEFORE importing nuplan
DEVKIT_ROOT = "<YOUR NUPLAN DEVKIT PATH>" # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
os.environ['NUPLAN_DATA_ROOT'] = f"{DEVKIT_ROOT}/dataset"  # nuplan dataset absolute path (e.g. "/data")
os.environ['NUPLAN_MAPS_ROOT'] = f"{DEVKIT_ROOT}/dataset/maps" # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")
os.environ['NUPLAN_EXP_ROOT'] = f"{DEVKIT_ROOT}/exp" # nuplan experiment absolute path (e.g. "/data/nuplan-v1.1/exp")

from pathlib import Path
import hydra
from nuplan.planning.script.run_nuboard import main as main_nuboard
import glob

base_path = os.path.join(DEVKIT_ROOT, "exp/exp/simulation")


def main():
    # Use command-line argument if provided, otherwise use default
    RESULT_FOLDER = sys.argv[1] if len(sys.argv) > 1 else None

    # If None, find the latest model directory
    if RESULT_FOLDER is None:
        model_dirs = glob.glob(os.path.join(base_path, "**", "model_*"), recursive=True)
        if model_dirs:
            # Sort by the timestamp in the directory name (model_YYYY-MM-DD-HH-MM-SS)
            RESULT_FOLDER = sorted(model_dirs, key=lambda x: os.path.basename(x))[-1]
            print(f"Auto-detected latest result folder: {RESULT_FOLDER}")
        else:
            raise FileNotFoundError("No simulation result folders found")

    # If RESULT_FOLDER is just a name (not a full path), search for it under base_path
    if not os.path.isabs(RESULT_FOLDER) and not Path(RESULT_FOLDER).exists():
        found = None
        for dirpath, dirnames, _ in os.walk(base_path):
            if RESULT_FOLDER in dirnames:
                found = os.path.join(dirpath, RESULT_FOLDER)
                break
            # Don't descend into model_* folders (they contain thousands of log files)
            dirnames[:] = [d for d in dirnames if not d.startswith("model_")]
        if found:
            RESULT_FOLDER = found
            print(f"Found result folder: {RESULT_FOLDER}")
        else:
            raise FileNotFoundError("No simulation result folders found")

    # check if RESULT_FOLDER exists
    if not Path(RESULT_FOLDER).exists():
        raise FileNotFoundError(f"Result folder does not exist: {RESULT_FOLDER}")

    # Location of path with all nuBoard configs
    CONFIG_PATH = os.path.join(DEVKIT_ROOT, 'planning/script/config/nuboard')
    CONFIG_NAME = 'default_nuboard'

    # ===========================
    # Initialize Hydra
    # ===========================

    # Clear any existing Hydra instance
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize_config_dir(config_dir=CONFIG_PATH)

    # Find the .nuboard file in the result folder
    ml_planner_simulation_folder = RESULT_FOLDER
    ml_planner_simulation_folder = [
        os.path.abspath(dp) for dp, _, fn in os.walk(ml_planner_simulation_folder)
        if True in ['.nuboard' in x for x in fn]
    ]

    print(f"Using simulation folder: {ml_planner_simulation_folder}")

    # Compose the configuration
    cfg = hydra.compose(
        config_name=CONFIG_NAME,
        overrides=[
            'scenario_builder=nuplan',
            f'simulation_path={ml_planner_simulation_folder}',
            'hydra.searchpath=[pkg://diffusion_planner.config.scenario_filter, pkg://diffusion_planner.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]',
            'port_number=6600'
        ]
    )

    # ===========================
    # Run nuBoard
    # ===========================

    print("Starting nuBoard...")
    main_nuboard(cfg)


if __name__ == "__main__":
    main()
