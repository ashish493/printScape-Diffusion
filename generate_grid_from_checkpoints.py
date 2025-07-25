import os
from torchvision.utils import save_image, make_grid
from model import UNet
from diffusion import Diffusion
from datetime import datetime
import argparse

def find_checkpoints(checkpoints_dir, num=4):
    # Select specific epochs
    epochs = [399, 739, 1359, 1739]
    files = [f for f in os.listdir(checkpoints_dir) if f.endswith('.pt')]
    selected = []
    for epoch in epochs:
        fname = f"epoch_{epoch}.pt"
        if fname in files:
            selected.append(fname)
    if len(selected) < 4:
        raise FileNotFoundError("Not all specified epoch checkpoints found.")
    return selected

def generate_from_checkpoints(args):
    import torch
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoints = find_checkpoints(args.checkpoints_dir, num=4)
    print("Selected checkpoints:", checkpoints)
    images = []
    labels = []
    import torch._utils
    def _rebuild_device_tensor_from_cpu_tensor(*args, **kwargs):
        return args[0]
    torch._utils._rebuild_device_tensor_from_cpu_tensor = _rebuild_device_tensor_from_cpu_tensor

    for ckpt in checkpoints:
        ckpt_path = os.path.join(args.checkpoints_dir, ckpt)
        # Always load checkpoint to CPU for consistency
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
        # Infer base_channels from state_dict shape
        if 'init_conv.weight' in state_dict:
            base_channels = state_dict['init_conv.weight'].shape[0]
        else:
            if '256' in ckpt:
                base_channels = 24
            else:
                base_channels = 16
        # Infer kernel_size for dw_conv from state_dict
        if 'down_attn1.dw_conv.weight' in state_dict:
            kernel_size = state_dict['down_attn1.dw_conv.weight'].shape[-1]
        else:
            kernel_size = 5  # default to 5 if not found
        model = UNet(memory_efficient=True, n_heads=2, base_channels=base_channels, time_dim=128)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            print(f"Error loading checkpoint {ckpt}: {e}")
            continue
        # Move model to GPU (or selected device) after loading weights
        model = model.to(device)
        model.eval()
        diffusion = Diffusion(img_size=args.img_size, device=device)
        with torch.no_grad():
            x_T = torch.randn((1, 3, args.img_size, args.img_size)).to(device)
            sample = diffusion.sample(model, n=1, x_T=x_T, timesteps=args.timesteps)[0]
            images.append(sample)
            labels.append(f"{ckpt} (base_channels={base_channels}, dw_conv_kernel_size={kernel_size})")
    # Add checkpoint names below each image in the grid
    import torchvision.transforms as T
    from PIL import Image, ImageDraw, ImageFont
    grid = make_grid(torch.stack(images), nrow=4)
    grid_np = grid.mul(255).byte().cpu().numpy().transpose(1,2,0)
    grid_img = Image.fromarray(grid_np)
    # Add text below each image
    font = ImageFont.load_default()
    draw = ImageDraw.Draw(grid_img)
    w, h = grid_img.size
    cell_w = w // 4
    cell_h = h
    new_h = h + 20
    new_img = Image.new("RGB", (w, new_h), (255,255,255))
    new_img.paste(grid_img, (0,0))
    for i, label in enumerate(labels):
        text = label.split()[0].replace('.pt','')
        # Use textbbox if available, else fallback to textsize
        try:
            bbox = draw.textbbox((0,0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = draw.textsize(text, font=font)
        x = i * cell_w + (cell_w-tw)//2
        y = h + 2
        draw = ImageDraw.Draw(new_img)
        draw.text((x, y), text, fill=(0,0,0), font=font)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    grid_path = os.path.join(args.output_dir, f"comparison_grid_{timestamp}.png")
    new_img.save(grid_path)
    print(f"Saved grid image to {grid_path}")
    # Optionally, save individual images with checkpoint names
    for img, ckpt in zip(images, labels):
        img_path = os.path.join(args.output_dir, f"generated_{timestamp}_{ckpt.split()[0].replace('.pt','')}.png")
        save_image(img, img_path)
        print(f"Saved image for checkpoint {ckpt} to {img_path}")
    print("Checkpoints used:", labels)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from 4 checkpoints and create a grid.")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Directory containing checkpoints")
    parser.add_argument("--output_dir", type=str, default="generated", help="Directory to save images")
    parser.add_argument("--img_size", type=int, default=256, help="Image size")
    parser.add_argument("--timesteps", type=int, default=100, help="Sampling timesteps")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    args = parser.parse_args()
    generate_from_checkpoints(args)
