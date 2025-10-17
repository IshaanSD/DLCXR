import torch
import torch.nn as nn
from model_utils import *
# ----------------------------------------
# Conditional UNet for diffusion
# ----------------------------------------
class ContextUnet(nn.Module):
    def __init__(self, in_channels=1, n_feats = [64,128,256], n_cfeat=15, img_size=64):
        super().__init__()
        self.n_cfeat = n_cfeat
        self.img_size = img_size
        n_feat = n_feats[0]
        self.n_feats = n_feats
        
        self.init_conv = ResidualConvBlock(in_channels, n_feat)

        # Downsample path
        self.down1 = UnetDown(n_feat, n_feat)
        self.down2 = UnetDown(n_feat, n_feats[1])
        self.down3 = UnetDown(n_feats[1], n_feats[2])
        
        # Latent vector
        self.to_vec = nn.Sequential(nn.AvgPool2d(4), nn.GELU())

        # Embeddings
        self.time_embed1 = EmbedFC(1, n_feats[2])
        self.time_embed2 = EmbedFC(1, n_feats[1])
        self.time_embed3 = EmbedFC(1, n_feats[0])
        self.context_embed1 = EmbedFC(n_cfeat, n_feats[2])
        self.context_embed2 = EmbedFC(n_cfeat, n_feats[1])
        self.context_embed3 = EmbedFC(n_cfeat, n_feats[0])

        # Upsample path
        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(n_feats[2], n_feats[2], img_size//4), # up-sample 
            nn.GroupNorm(8, n_feats[2]), # normalize                        
            nn.ReLU(),
        )
        self.up1 = UnetUp(2*n_feats[2], n_feats[1]) # multiply by two because we concatenate input and skip
        self.up2 = UnetUp(2*n_feats[1], n_feats[0])
        self.up3 = UnetUp(2*n_feats[0], n_feats[0])

        # Output conv
        self.out = nn.Sequential(
            nn.Conv2d(n_feat*2, n_feat, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(n_feat, in_channels, 3, 1, 1)
        )

    def forward(self, x, t, c=None):
        if c is None:
            c = torch.zeros(x.shape[0], self.n_cfeat).to(x.device)

        # Downsampling
        x0 = self.init_conv(x)
        d1 = self.down1(x0)
        print("d1.shape", d1.shape)
        d2 = self.down2(d1)
        print("d2.shape", d2.shape)
        d3 = self.down3(d2)
        print("d3.shape", d3.shape)

        # Latent vector
        latent = self.to_vec(d3)
        print("latent.shape", latent.shape)

        # Embeddings
        t1 = self.time_embed1(t).view(-1, self.n_feats[2],1,1)
        print("t1.shape", t1.shape)
        t2 = self.time_embed2(t).view(-1, self.n_feats[1],1,1)
        print("t2.shape", t2.shape)
        t3 = self.time_embed3(t).view(-1, self.n_feats[0],1,1)
        print("t3.shape", t3.shape)
        c1 = self.context_embed1(c).view(-1, self.n_feats[2],1,1)
        c2 = self.context_embed2(c).view(-1, self.n_feats[1],1,1)
        c3 = self.context_embed3(c).view(-1, self.n_feats[0],1,1)

        # Upsampling
        u0 = self.up0(latent)
        print("u0.shape", u0.shape)
        u1 = self.up1(u0 * c1 + t1, d3)
        print("u1.shape", u0.shape)
        u2 = self.up2(u1 * c2 + t2, d2)
        print("u2.shape", u2.shape)
        u3 = self.up3(u2 * c3 + t3, d1)
        print("u3.shape", u3.shape)

        out = self.out(torch.cat([u3, x0], dim=1))
        print("out.shape",out.shape)
        
        return out