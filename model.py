import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.up = up
        
        # For upsampling blocks, we first upsample and then convolve
        # This avoids the channel mismatch issue
        if up:
            self.transform = nn.ConvTranspose2d(in_ch, in_ch, 4, 2, 1)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
            
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        
    def forward(self, x, t):
        # Different flow for upsampling vs downsampling blocks
        if self.up:
            # Upsample first
            h = self.transform(x)
            # Then convolve
            h = self.conv1(h)
            h = self.relu(self.bnorm1(h))
        else:
            # Convolve first
            h = self.conv1(x)
            h = self.relu(self.bnorm1(h))
        
        # Time embedding
        time_emb = self.relu(self.time_mlp(t))
        # Add time channel
        time_emb = time_emb[(..., ) + (None, ) * 2]  # Add height, width dimensions
        h = h + time_emb
        
        # Second Conv
        h = self.conv2(h)
        h = self.relu(self.bnorm2(h))
        
        # Return h directly for upsampling blocks (already upsampled)
        # For downsampling blocks, apply the transform
        return h if self.up else self.transform(h)


class SimplifiedAttention(nn.Module):
    """
    Ultra memory-efficient attention mechanism that avoids large attention matrices.
    Instead of computing full attention, we use separable convolutions with normalization.
    """
    def __init__(self, in_channels, n_head=8):
        super().__init__()
        # Use a more adaptable number of groups - minimum of 4, or divide by 4
        # This ensures we don't have divisibility issues with small channel counts
        groups = min(8, in_channels // 4) if in_channels >= 8 else 1
        
        self.norm = nn.GroupNorm(groups, in_channels)
        self.proj_q = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.proj_k = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.proj_v = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.out = nn.Conv2d(in_channels, in_channels, 1)
        
        # Use depth-wise separable convolutions to simulate attention
        self.dw_conv = nn.Conv2d(
    in_channels, in_channels, 
    kernel_size=5, padding=2, 
    groups=in_channels, bias=False
)
        
    def forward(self, x):
        residual = x
        x = self.norm(x)
        
        # Project to q, k, v (but we won't do explicit attention computation)
        q = self.proj_q(x)
        k = self.proj_k(x)
        v = self.proj_v(x)
        
        # Spatial mixing with depthwise convolution
        attn = q * k.sigmoid()  # Simple gating mechanism
        attn = self.dw_conv(attn)  # Spatial mixing
        
        # Combine with values and project
        out = attn * v  # Element-wise multiplication instead of matrix multiplication
        out = self.out(out)
        
        return residual + out

# Use the simplified version to save memory
SelfAttention = SimplifiedAttention


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Use a more adaptable number of groups - minimum of 4, or divide by 4
        # This ensures we don't have divisibility issues
        in_groups = min(8, in_channels // 4) if in_channels >= 8 else 1
        out_groups = min(8, out_channels // 4) if out_channels >= 8 else 1
        
        self.block = nn.Sequential(
            nn.GroupNorm(in_groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(out_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
            
    def forward(self, x):
        return self.block(x) + self.shortcut(x)



class UNet(nn.Module):
    """
    UNet architecture for diffusion models supporting both high-res and low-res configs.
    Args:
        img_channels (int): Number of input image channels (default 3)
        time_dim (int): Dimension of time embedding (default 128)
        memory_efficient (bool): Use memory-efficient attention and channel configs
        n_heads (int): Number of attention heads (default 2)
        base_channels (int): Base number of channels (16 for low-res, 24 for high-res)
    """
    def __init__(self, img_channels=3, time_dim=128, memory_efficient=True, n_heads=2, base_channels=16):
        super().__init__()
        self.time_dim = time_dim
        self.memory_efficient = memory_efficient
        self.base_channels = base_channels
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.init_conv = nn.Conv2d(img_channels, self.base_channels, 7, padding=3)
        self.down1 = Block(self.base_channels, self.base_channels*2, time_dim)
        self.down_attn1 = SelfAttention(self.base_channels*2, n_head=n_heads)
        self.down_res1 = ResidualBlock(self.base_channels*2, self.base_channels*2)
        self.down2 = Block(self.base_channels*2, self.base_channels*4, time_dim)
        self.down_attn2 = SelfAttention(self.base_channels*4, n_head=n_heads)
        self.down_res2 = ResidualBlock(self.base_channels*4, self.base_channels*4)
        max_channels = self.base_channels*6 if self.memory_efficient else self.base_channels*8
        self.down3 = Block(self.base_channels*4, max_channels, time_dim)
        self.down_attn3 = SelfAttention(max_channels, n_head=n_heads)
        self.down_res3 = ResidualBlock(max_channels, max_channels)
        self.bot1 = ResidualBlock(max_channels, max_channels)
        self.bot_attn = SelfAttention(max_channels, n_head=n_heads)
        self.bot2 = ResidualBlock(max_channels, max_channels)
        self.up3 = Block(max_channels, self.base_channels*4, time_dim, up=True)
        self.up_attn3 = SelfAttention(self.base_channels*4, n_head=n_heads)
        self.up_res3 = ResidualBlock(self.base_channels*4 + self.base_channels*4, self.base_channels*4)
        self.up2 = Block(self.base_channels*4, self.base_channels*2, time_dim, up=True)
        self.up_attn2 = SelfAttention(self.base_channels*2, n_head=n_heads)
        self.up_res2 = ResidualBlock(self.base_channels*2 + self.base_channels*2, self.base_channels*2)
        self.up1 = Block(self.base_channels*2, self.base_channels, time_dim, up=True)
        self.up_attn1 = SelfAttention(self.base_channels, n_head=n_heads)
        self.up_res1 = ResidualBlock(self.base_channels + self.base_channels, self.base_channels)
        self.output = nn.Conv2d(self.base_channels, img_channels, 1)
    def forward(self, x, t):
        t = t.type(torch.float)
        t = self.time_mlp(t)
        x1 = self.init_conv(x)
        x2 = self.down1(x1, t)
        x2 = self.down_attn1(x2)
        x2 = self.down_res1(x2)
        x3 = self.down2(x2, t)
        x3 = self.down_attn2(x3)
        x3 = self.down_res2(x3)
        x4 = self.down3(x3, t)
        x4 = self.down_attn3(x4)
        x4 = self.down_res3(x4)
        x4 = self.bot1(x4)
        x4 = self.bot_attn(x4)
        x4 = self.bot2(x4)
        x = self.up3(x4, t)
        x = self.up_attn3(x)
        x = torch.cat((x, x3), dim=1)
        x = self.up_res3(x)
        x = self.up2(x, t)
        x = self.up_attn2(x)
        x = torch.cat((x, x2), dim=1)
        x = self.up_res2(x)
        x = self.up1(x, t)
        x = self.up_attn1(x)
        x = torch.cat((x, x1), dim=1)
        x = self.up_res1(x)
        return self.output(x)

# Example config for high-res training:
# model = UNet(img_channels=3, time_dim=128, memory_efficient=True, n_heads=2, base_channels=24)
