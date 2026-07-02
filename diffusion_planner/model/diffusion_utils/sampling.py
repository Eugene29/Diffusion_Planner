from typing import Dict, List, Tuple, Union
import torch
import diffusion_planner.model.diffusion_utils.dpm_solver_pytorch as dpm
import os

def dpm_sampler(
        model: torch.nn.Module,
        x_T,
        other_model_params: Dict={},
        diffusion_steps=10,

        noise_schedule_params: Dict = {},
        model_wrapper_params: Dict = {},
        dpm_solver_params: Dict = {},
        sample_params: Dict = {},
        cfg = None,
        return_intermediate: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor], List[float]]]:
    """DPM-Solver++ sampler.

    Args:
        return_intermediate: If True, returns (x, intermediates, timesteps) for visualization.

    Returns:
        If return_intermediate=False: x (final sample)
        If return_intermediate=True: (x, intermediates, timesteps)
    """
    with torch.no_grad():
        noise_schedule = dpm.NoiseScheduleVP(
            schedule='linear',
            **noise_schedule_params
        )

        model_fn = dpm.model_wrapper(
            model,
            noise_schedule,
            model_type=model.model_type,
            model_kwargs=other_model_params,
            **model_wrapper_params
        )

        dpm_solver = dpm.DPM_Solver(
            model_fn, noise_schedule, algorithm_type="dpmsolver++",
            cfg=cfg, inputs=model_wrapper_params["classifier_kwargs"]["inputs"], **dpm_solver_params)

        result = dpm_solver.sample(
            x_T,
            steps=diffusion_steps,
            order=2,
            skip_type="logSNR",
            method="multistep",
            denoise_to_zero=True,
            return_intermediate=return_intermediate,
            **sample_params
        )

    return result