import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

SRC_DIR = "downloaded_images"
DST_DIR = "dataset"
IMG_SIZE = (256, 256)  # Standard size for deep learning
NUM_WORKERS = min(32, os.cpu_count() or 4)

os.makedirs(DST_DIR, exist_ok=True)

# Get all image files (jpg, jpeg, png)
image_files = [f for f in os.listdir(SRC_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
image_files.sort()  # Sort for reproducibility

def process_image(args):
    idx, fname = args
    src_path = os.path.join(SRC_DIR, fname)
    dst_fname = f"{idx:05d}.jpg"
    dst_path = os.path.join(DST_DIR, dst_fname)
    try:
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(IMG_SIZE, Image.LANCZOS)
            img.save(dst_path, "JPEG", quality=95)
        return f"Saved {dst_fname}"
    except Exception as e:
        return f"Error processing {fname}: {e}"

with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
    futures = [executor.submit(process_image, (idx, fname)) for idx, fname in enumerate(image_files, 1)]
    for future in as_completed(futures):
        print(future.result())

print(f"Processed {len(image_files)} images. Output in '{DST_DIR}' folder.")
