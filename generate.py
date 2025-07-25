import os
import torch
import torch._utils
from torchvision.utils import save_image
import argparse
from tqdm import tqdm
from datetime import datetime

from model import UNet
from diffusion import Diffusion

def generate_images(args):
    import torch
    # Set device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize model - using same tiny model as in training
    base_channels = 24  # Match the value used during training
    # Patch: Ensure kernel_size=3 for dw_conv in MemoryEfficientAttention to match notebook
    # If model.py does not allow this, you may need to update model.py as well
    model = UNet(memory_efficient=True, n_heads=2, base_channels=base_channels, time_dim=128).to(device)
    
    # Load checkpoint
    print(f"Loading model from {args.checkpoint}")
    # Patch torch._utils with dummy function to allow TPU checkpoint loading
    def _rebuild_device_tensor_from_cpu_tensor(*args, **kwargs):
        return args[0]
    import torch._utils
    torch._utils._rebuild_device_tensor_from_cpu_tensor = _rebuild_device_tensor_from_cpu_tensor
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    # Handle both dict with 'model_state_dict' and plain state_dict
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Initialize diffusion process
    diffusion = Diffusion(img_size=args.img_size, device=device)
    
    # Generate images
    print(f"Generating {args.num_images} images...")
    
    # Generate in batches for memory efficiency
    batch_size = args.batch_size
    num_batches = (args.num_images + batch_size - 1) // batch_size
    
    # Current timestamp for unique filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate images batch by batch
    for i in range(num_batches):
        # For the last batch, adjust batch size if needed
        current_batch_size = min(batch_size, args.num_images - i * batch_size)
        
        with torch.no_grad():
            # Generate random noise
            x_T = torch.randn((current_batch_size, 3, args.img_size, args.img_size)).to(device)
            
            # Sample from the model
            samples = diffusion.sample(
                model, 
                n=current_batch_size, 
                x_T=x_T, 
                timesteps=args.timesteps
            )
            
            # Save individual images
            for j in range(current_batch_size):
                img_path = os.path.join(
                    args.output_dir, 
                    f"generated_{timestamp}_{i * batch_size + j:04d}.png"
                )
                save_image(samples[j], img_path)
            
            # If specified, save the entire batch as a grid
            if args.save_grid and current_batch_size > 1:
                grid_path = os.path.join(
                    args.output_dir, 
                    f"grid_{timestamp}_batch_{i:02d}.png"
                )
                save_image(samples, grid_path, nrow=int(current_batch_size**0.5))
    
    print(f"Done! Generated images saved to {args.output_dir}")

    # --- FID Calculation ---
    if args.fid:
        print("Preprocessing images for FID calculation...")
        import tempfile
        import shutil
        import subprocess
        # Use temporary folders for resized images
        temp_real = tempfile.mkdtemp(prefix="fid_real_")
        temp_gen = tempfile.mkdtemp(prefix="fid_gen_")
        try:
            # Preprocess real images
            subprocess.run([
                "python", "preprocess_images_for_fid.py",
                "--input_dir", args.dataset_dir,
                "--output_dir", temp_real,
                "--img_size", str(args.img_size)
            ], check=True)
            # Preprocess generated images
            subprocess.run([
                "python", "preprocess_images_for_fid.py",
                "--input_dir", args.output_dir,
                "--output_dir", temp_gen,
                "--img_size", str(args.img_size)
            ], check=True)
            print("Calculating FID score...")
            result = subprocess.run([
                "python", "-m", "pytorch_fid", temp_real, temp_gen
            ], capture_output=True, text=True)
            print(result.stdout)
        except Exception as e:
            print("FID calculation failed. Make sure pytorch-fid and preprocess_images_for_fid.py are available.")
            print(e)
        finally:
            shutil.rmtree(temp_real)
            shutil.rmtree(temp_gen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images with a trained diffusion model")

    # Generation parameters
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the model checkpoint")
    parser.add_argument("--output_dir", type=str, default="generated",
                        help="Directory to save generated images")
    parser.add_argument("--num_images", type=int, default=4,
                        help="Number of images to generate")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for generation")
    parser.add_argument("--timesteps", type=int, default=100,
                        help="Number of sampling timesteps (fewer = faster but lower quality)")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Size of the generated images")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--save_grid", action="store_true",
                        help="Save images as a grid as well as individually")
    parser.add_argument("--fid", action="store_true",
                        help="Calculate FID score after generation")
    parser.add_argument("--dataset_dir", type=str, default="dataset_256",
                        help="Directory containing real images for FID calculation")

    args = parser.parse_args()
    generate_images(args)
