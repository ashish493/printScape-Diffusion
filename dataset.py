import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class PrintscapeDataset(Dataset):
    def __init__(self, img_dir, img_size=256):
        self.img_dir = img_dir
        self.img_size = img_size
        self.img_paths = [os.path.join(img_dir, f) for f in sorted(os.listdir(img_dir)) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.transform = transforms.Compose([
            transforms.ToTensor(),                    # Convert image to tensor
            transforms.Normalize([0.5], [0.5])        # Normalize to [-1, 1]
        ])
        
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        return image


def get_data_loader(img_dir, batch_size=8, img_size=256, num_workers=4, shuffle=True):
    """
    Create and return a dataloader for training.
    """
    dataset = PrintscapeDataset(img_dir, img_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    return dataloader
