import torch

from diffusion_planner.safety.utils import compute_barriers_and_grads, solve_QP


def safe_diffuser(diffusion_func):
    """
    Applies CBF on the denoising process to impose forward invariance of various desired properties.
    """
    def wrapped_func(self, *args, **kwargs):
        # 1. Run original denoising function
        is_last_denoise = len(args) == 2
        if is_last_denoise:
            x_normed, t = args
            x_denoised_normed = diffusion_func(self, x_normed, t)
            # The semantic of t changes between the last denoise and earlier denoise. 
            # On the last denoise step, t is where you start from (going to 0) and previous denoise t are where you are headed. 
            dt = t.clone()
            t = torch.tensor(0)
        else:
            x_normed, model_prev_list, t_prev_list, t, step = args
            solver_type = kwargs["solver_type"]
            x_denoised_normed = diffusion_func(self, x_normed, model_prev_list, t_prev_list, t, step, solver_type)
            dt = t_prev_list[-1] - t

        safe_diffuser_enabled = self.cfg.safe_diffuser.enabled
        assert not (safe_diffuser_enabled and self.cfg.cbf.enabled), \
            'only one cbf can be enabled at a time.'

        if not safe_diffuser_enabled:
            return x_denoised_normed
        
        B, P, HD = x_normed.shape # B P (H 4)
        D = 4
        assert HD % D == 0
        H = HD // D
        T = self.timesteps[0]
        
        # 2. Unnormalize trajectories and inputs
        state_normalizer = self.cfg.state_normalizer
        observation_normalizer = self.cfg.observation_normalizer
        inputs_normed = self.inputs
        inputs = observation_normalizer.inverse(inputs_normed)
        x = state_normalizer.inverse(x_normed.reshape(B, P, H, 4))
        x[..., 2:] /= x[..., 2:].norm(dim=-1, keepdim=True)
        x_denoised = state_normalizer.inverse(x_denoised_normed.reshape(B, P, H, 4))
        # normalize heading 
        x_denoised[..., 2:] /= x_denoised[..., 2:].norm(dim=-1, keepdim=True)
        x_denoised[:, :, 0, :] = x[:, :, 0, :] # fix initial state
        x_denoised_except_ego = x_denoised.clone()
        x_denoised_except_ego[:, 0, :, :2] = x[:, 0, :, :2] # fix ego pos
        # no shift_cog necessary for SafeDiffuser as it is included in the distance fn.

        # 3. Apply CBF
        if safe_diffuser_enabled:
            # For robust version
            slack_scale = 0
            c_gamma = 0
            if self.cfg.safe_diffuser.version == 'relaxed':
                strict_time_step = self.timesteps[-self.cfg.safe_diffuser.n_strict]
                if t >= strict_time_step:
                    slack_scale = 1
            elif self.cfg.safe_diffuser.version == 'time-varying':
                c_gamma = self.cfg.safe_diffuser.c_gamma

            x_out = denoise_ego_with_CBF(
                x_denoised_except_ego, x_denoised, inputs, t, dt, T, c_gamma, slack_scale,
                cbf_gamma=self.cfg.safe_diffuser.cbf_gamma
            )
            
        else:
            x_out = x_denoised

        # 4. Normalize trajectory
        x_out_normed = state_normalizer(x_out).reshape(B, P, -1)

        return x_out_normed

    return wrapped_func


def denoise_ego_with_CBF(x_denoised_except_ego, x_denoised, inputs, t, dt, T,
                         c_gamma, slack_scale, cbf_gamma, R=torch.tensor(0.1)):
    # 1. Compute barrier values and its gradients
    barrier_names = ["safety_diffusion"]
    barrier_val_dict, barrier_grad_dict = compute_barriers_and_grads(
        x_denoised_except_ego, x_denoised, inputs, barrier_names, R=R, 
    )

    # 2. perform QP
    x_denoised_QP, qp_status = solve_QP(x_denoised_except_ego, x_denoised, inputs, 
                                        barrier_val_dict, barrier_grad_dict, t, T, dt, 
                                        c_gamma, slack_scale, cbf_gamma)

    return x_denoised_QP