import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

def process_image(args, src_dir, dst_dir, img_size):
    idx, fname = args
    src_path = os.path.join(src_dir, fname)
    dst_fname = f"{idx:05d}.jpg"
    dst_path = os.path.join(dst_dir, dst_fname)
    try:
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(img_size, Image.LANCZOS)
            img.save(dst_path, "JPEG", quality=95)
        return f"Saved {dst_fname}"
    except Exception as e:
        return f"Error processing {fname}: {e}"

def main():
    parser = argparse.ArgumentParser(description="Process images for training a diffusion model")
    parser.add_argument("--src_dir", type=str, default="downloaded_images",
                        help="Source directory with original images")
    parser.add_argument("--dst_dir", type=str, default="dataset",
                        help="Destination directory for processed images")
    parser.add_argument("--img_size", type=int, default=96,
                        help="Size of the output images (square)")
    parser.add_argument("--num_workers", type=int, default=min(32, os.cpu_count() or 4),
                        help="Number of worker threads for processing")
    
    args = parser.parse_args()
    
    # Create destination directory
    os.makedirs(args.dst_dir, exist_ok=True)
    
    # Get all image files (jpg, jpeg, png)
    image_files = [f for f in os.listdir(args.src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    image_files.sort()  # Sort for reproducibility
    
    img_size = (args.img_size, args.img_size)
    
    print(f"Processing {len(image_files)} images to size {img_size}")
    
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = [
            executor.submit(
                process_image, 
                (idx, fname), 
                args.src_dir, 
                args.dst_dir, 
                img_size
            ) 
            for idx, fname in enumerate(image_files, 1)
        ]
        
        for future in as_completed(futures):
            print(future.result())
    
    print(f"Processed {len(image_files)} images. Output in '{args.dst_dir}' folder.")

if __name__ == "__main__":
    main()
