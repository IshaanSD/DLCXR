import torch
import torch.nn as nn

# ----------------------------------------
# Basic residual conv block
# ----------------------------------------
class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        
    def forward(self, x):
        return self.block(x) + self.skip(x)

# ----------------------------------------
# Down and up blocks
# ----------------------------------------
class UnetDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.model =  nn.Sequential(
            ResidualConvBlock(in_ch, out_ch),
            ResidualConvBlock(out_ch, out_ch),
            nn.AvgPool2d(2)
        )
    def forward(self, x):
        return self.model(x)

class UnetUp(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.model =  nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, 2),
            ResidualConvBlock(out_ch, out_ch),
            ResidualConvBlock(out_ch, out_ch),
        )
    def forward(self, x, skip):
        x = torch.cat((x, skip), 1)
        x = self.model(x)
        return x

# ----------------------------------------
# Embedding layers
# ----------------------------------------
class EmbedFC(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.input_dim = in_dim
        self.model = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
    def forward(self, x):
        x = x.view(-1, self.input_dim)
        return self.model(x)