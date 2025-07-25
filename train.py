import gc
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import argparse
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from model import UNet
from diffusion import Diffusion
from dataset import get_data_loader


def train(args):
    # Set device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create directories for checkpoints and samples
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    # Select base_channels and img_size for high-res or low-res
    base_channels = args.base_channels if hasattr(args, 'base_channels') else (24 if args.img_size >= 256 else 16)
    print(f"Model base_channels: {base_channels}, img_size: {args.img_size}")

    # Load model with correct config
    model = UNet(memory_efficient=True, n_heads=2, base_channels=base_channels, time_dim=128).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    diffusion = Diffusion(img_size=args.img_size, device=device)

    # Load data
    dataloader = get_data_loader(args.data_dir, batch_size=args.batch_size,
                                 img_size=args.img_size, num_workers=args.num_workers)

    # Load checkpoint if it exists
    start_epoch = 0
    if args.resume:
        ckpt_path = os.path.join(args.checkpoint_dir, "latest.pt")
        if os.path.exists(ckpt_path):
            print(f"Loading checkpoint from {ckpt_path}")
            checkpoint = torch.load(ckpt_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resuming from epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        pbar = tqdm(dataloader)
        epoch_loss = 0.0

        # Initialize automatic mixed precision if enabled
        scaler = torch.amp.GradScaler('cuda') if args.mixed_precision else None
        optimizer.zero_grad()

        # Clear cache before training loop
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        for i, images in enumerate(pbar):
            # Force garbage collection every 10 iterations
            if i % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

            images = images.to(device)

            # Sample random timesteps
            t = diffusion.sample_timesteps(images.shape[0])

            # Add noise according to the timestep
            x_t, noise = diffusion.noise_images(images, t)

            # Print debug info about tensor shapes if requested
            if args.debug and i == 0:
                print(f"Input image shape: {images.shape}")
                print(f"Noisy image shape: {x_t.shape}")
                print(f"Noise shape: {noise.shape}")
                print(f"Time shape: {t.shape}")

            # Use mixed precision training if enabled
            if args.mixed_precision:
                with torch.amp.autocast('cuda'):
                    predicted_noise = model(x_t, t)
                    loss = mse(predicted_noise, noise) / args.gradient_accumulation
                    if args.debug and i == 0:
                        print(f"Predicted noise shape: {predicted_noise.shape}")
                scaler.scale(loss).backward()
                if (i + 1) % args.gradient_accumulation == 0 or (i + 1) == len(pbar):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                predicted_noise = model(x_t, t)
                if args.debug and i == 0:
                    print(f"Predicted noise shape: {predicted_noise.shape}")
                loss = mse(predicted_noise, noise) / args.gradient_accumulation
                loss.backward()
                if (i + 1) % args.gradient_accumulation == 0 or (i + 1) == len(pbar):
                    optimizer.step()
                    optimizer.zero_grad()

            epoch_loss += loss.item() * args.gradient_accumulation
            pbar.set_description(f"Epoch {epoch} | Loss: {loss.item() * args.gradient_accumulation:.4f}")

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch} | Average Loss: {avg_loss:.4f}")

        # Save checkpoint every `save_every` epochs
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            print(f"Saving checkpoint at epoch {epoch}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(args.checkpoint_dir, f"epoch_{epoch}.pt"))
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(args.checkpoint_dir, "latest.pt"))
            if args.generate_samples:
                model.eval()
                with torch.no_grad():
                    n_sample = min(8, args.batch_size)
                    x_T = torch.randn((n_sample, 3, args.img_size, args.img_size)).to(device)
                    samples = diffusion.sample(model, n=n_sample, x_T=x_T, timesteps=100)
                    samples_path = os.path.join(args.sample_dir, f"samples_epoch_{epoch}.png")
                    save_image(samples, samples_path, nrow=4)
                    print(f"Saved samples to {samples_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a diffusion model on the Printscape dataset")
    
    # Dataset parameters
    parser.add_argument("--data_dir", type=str, default="dataset", 
                        help="Directory containing the processed dataset images")
    parser.add_argument("--img_size", type=int, default=96,
                        help="Size of the images (96 for low-res, 256 for high-res)")
    parser.add_argument("--base_channels", type=int, default=None,
                        help="Base channels for UNet (16 for low-res, 24 for high-res)")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=500, 
                        help="Number of epochs to train for")
    parser.add_argument("--lr", type=float, default=3e-4, 
                        help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4, 
                        help="Number of workers for data loading")
    parser.add_argument("--device", type=str, default="cuda", 
                        help="Device to train on (cuda or cpu)")
    parser.add_argument("--gradient_accumulation", type=int, default=2,
                        help="Number of gradient accumulation steps")
    parser.add_argument("--mixed_precision", action="store_true", 
                        help="Use mixed precision training")
    parser.add_argument("--debug", action="store_true",
                        help="Print debug information about tensor shapes")
    
    # Checkpoint parameters
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", 
                        help="Directory to save checkpoints")
    parser.add_argument("--sample_dir", type=str, default="samples", 
                        help="Directory to save generated samples")
    parser.add_argument("--save_every", type=int, default=100, 
                        help="Save checkpoint every X epochs")
    parser.add_argument("--resume", action="store_true", 
                        help="Resume from latest checkpoint if available")
    parser.add_argument("--generate_samples", action="store_true", 
                        help="Generate samples during training")
    
    args = parser.parse_args()
    train(args)
