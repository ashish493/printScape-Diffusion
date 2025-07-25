import os
from PIL import Image
import argparse

# Preprocess all images in a folder: resize and save as PNG
# Usage: python preprocess_images_for_fid.py --input_dir dataset_256 --output_dir dataset_256_resized --img_size 256

def preprocess_images(input_dir, output_dir, img_size):
    os.makedirs(output_dir, exist_ok=True)
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(image_files)} images in {input_dir}")
    for fname in image_files:
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, os.path.splitext(fname)[0] + '.png')
        try:
            img = Image.open(in_path).convert('RGB')
            img = img.resize((img_size, img_size), Image.LANCZOS)
            img.save(out_path)
        except Exception as e:
            print(f"Error processing {fname}: {e}")
    print(f"Preprocessing complete. Images saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess images for FID calculation (resize and convert to PNG)")
    parser.add_argument('--input_dir', type=str, required=True, help='Input folder with images')
    parser.add_argument('--output_dir', type=str, required=True, help='Output folder for processed images')
    parser.add_argument('--img_size', type=int, default=256, help='Target image size (default: 256)')
    args = parser.parse_args()
    preprocess_images(args.input_dir, args.output_dir, args.img_size)
