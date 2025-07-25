import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=256, device="cuda"):
        """
        Initialize the diffusion process with hyperparameters.
        """
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        # Define beta schedule
        self.betas = self.linear_beta_schedule()
        # Pre-compute values for diffusion
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def linear_beta_schedule(self):
        """
        Linear beta schedule as described in original DDPM paper.
        """
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps, device=self.device)

    def add_noise(self, x, t):
        """
        Add noise to input x at timestep t.
        Returns noisy x and the noise that was added.
        """
        noise = torch.randn_like(x)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return sqrt_alphas_cumprod_t * x + sqrt_one_minus_alphas_cumprod_t * noise, noise

    def sample_timesteps(self, n):
        """
        Sample random timesteps for training.
        """
        return torch.randint(low=1, high=self.noise_steps, size=(n,), device=self.device)

    @torch.no_grad()
    def sample(self, model, n, timesteps=None, x_T=None):
        """
        DDIM sampling to generate new images from noise.
        """
        model.eval()
        if timesteps is None:
            timesteps = self.noise_steps
        
        # Set the number of steps for DDIM sampling
        skip = self.noise_steps // timesteps
        seq = list(range(0, self.noise_steps, skip))
        
        # Sample initial noise
        if x_T is None:
            x_T = torch.randn((n, 3, self.img_size, self.img_size), device=self.device)
        
        x_t = x_T
        
        for i in tqdm(reversed(range(1, len(seq))), desc='DDIM Sampling'):
            t_curr = torch.full((n,), seq[i], device=self.device, dtype=torch.long)
            t_next = torch.full((n,), seq[i-1], device=self.device, dtype=torch.long)
            
            # Predict noise at current step
            predicted_noise = model(x_t, t_curr)
            
            # Get parameters for DDIM update
            alpha_cumprod_curr = self.alphas_cumprod[t_curr].reshape(-1, 1, 1, 1)
            alpha_cumprod_next = self.alphas_cumprod[t_next].reshape(-1, 1, 1, 1)
            
            # Predict original image
            x0_pred = (x_t - torch.sqrt(1 - alpha_cumprod_curr) * predicted_noise) / torch.sqrt(alpha_cumprod_curr)
            
            # Clip predicted x0 between -1 and 1
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            
            # Get direction pointing to x_t
            dir_xt = torch.sqrt(1. - alpha_cumprod_next) * predicted_noise
            
            # DDIM deterministic update
            x_t = torch.sqrt(alpha_cumprod_next) * x0_pred + dir_xt
        
        model.train()
        return (x_t + 1) / 2  # Scale from [-1, 1] to [0, 1]

    def noise_images(self, x, t):
        """
        Add noise to a batch of images at timestep t.
        """
        return self.add_noise(x, t)
