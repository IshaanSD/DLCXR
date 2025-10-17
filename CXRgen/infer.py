import torch
import torch.nn as nn

# -----------------------------
# Perturb input for training
# -----------------------------
def perturb_input(alpha_cum, x0, t, noise=None):
    """
    alpha_cum: (T,) Cummulative porducts of alpha
    x0: (B,C,H,W) original images
    t: (B,) timestep indices
    noise: optional noise tensor
    """
    if noise is None:
        noise = torch.randn_like(x0)
    a_t = alpha_cum[t-1].view(-1,1,1,1)
    return torch.sqrt(a_t)*x0 + torch.sqrt(1-a_t)*noise

# -----------------------------
# DDIM-style fast sampler
# -----------------------------
@torch.no_grad()
def ddim_sample(timesteps, alpha_cum, model, n_samples, context, n_steps=20, img_size=64, device='cuda'):
    """
    timesteps: Number of time steps
    alpha_cum: (T,) Cummulative porducts of alpha
    """
    x = torch.randn(n_samples, 1, img_size, img_size).to(device)  # start from noise
    step_size = timesteps // n_steps

    for t in reversed(range(0, timesteps, step_size)):
        t_tensor = torch.tensor([t+1]/timesteps).float().to(device)
        eps = model(x, t_tensor, context)
        
        a_t = alpha_cum[t].view(-1,1,1,1)
        a_prev = alpha_cum[max(t-step_size,0)].view(-1,1,1,1)
        x = torch.sqrt(a_prev)*((x - torch.sqrt(1-a_t)*eps)/torch.sqrt(a_t)) + torch.sqrt(1-a_prev)*eps

    return x