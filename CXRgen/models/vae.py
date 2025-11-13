# Based on https://github.com/CSE203B-project/CelebABetaVAE
import torch
from torch import nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, image_size=(1,256,256), num_cnn=4, latent_channels=4, cond_dim=10, beta=4.0):
        super(VAE, self).__init__()
        self.num_cnn = num_cnn
        self.latent_channels = latent_channels
        self.h, self.w = image_size[1] // (2**num_cnn), image_size[2] // (2**num_cnn)

        self.encoder = Encoder(image_size, num_cnn, latent_channels)
        self.decoder = Decoder(image_size, num_cnn, latent_channels, cond_dim, self.h, self.w)
        self.beta = beta

    def forward(self, x, cond):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        output = self.decoder(z, cond)
        loss, kld = self.loss(mu, log_var, x, output)
        return {"loss": loss, "output": output, "kld": kld}

    def generate(self, N, cond_vec, device):
        with torch.no_grad():
            z = torch.randn(N, self.latent_channels, self.h, self.w).to(device)
        return self.decoder(z, cond_vec.to(device))

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def loss(self, mu, log_var, x, output):
        recon_loss = F.mse_loss(output, x, reduction="sum")
        kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        loss = recon_loss + self.beta * kld
        return loss / x.size(0), kld / x.size(0)


class Encoder(nn.Module):
    def __init__(self, image_size, num_cnn, latent_channels):
        super(Encoder, self).__init__()
        self.latent_channels = latent_channels
        in_ch = image_size[0]

        # dynamic hidden channels: start at 32, double each time
        hidden_dim = [32 * (2**i) for i in range(num_cnn)]

        modules = []
        for h in hidden_dim:
            modules.append(nn.Sequential(
                nn.Conv2d(in_ch, h, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(h),
                nn.LeakyReLU()
            ))
            in_ch = h
        self.cnn_layer = nn.Sequential(*modules)

        self.conv_out = nn.Conv2d(hidden_dim[-1], latent_channels*2, kernel_size=3, padding=1)

    def forward(self, x):
        h = self.cnn_layer(x)
        h = self.conv_out(h)
        mu, log_var = torch.chunk(h, 2, dim=1)
        return mu, log_var


class Decoder(nn.Module):
    def __init__(self, image_size, num_cnn, latent_channels, cond_dim, h, w):
        super(Decoder, self).__init__()
        self.latent_channels = latent_channels
        self.cond_dim = cond_dim
        self.num_cnn = num_cnn
        self.output_channels = image_size[0]
        self.h, self.w = h, w

        # project condition and broadcast spatially
        self.cond_proj = nn.Linear(cond_dim, latent_channels)
        self.fc = nn.Sequential(
            nn.Conv2d(latent_channels*2, latent_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # dynamic deconv channels
        hidden_dims = [latent_channels] + [max(32, latent_channels // (2**i)) for i in range(num_cnn-1)] + [self.output_channels]
        modules = []
        for i in range(len(hidden_dims)-1):
            modules.append(nn.Sequential(
                nn.ConvTranspose2d(hidden_dims[i], hidden_dims[i+1], kernel_size=3, stride=2, padding=1,
                                   output_padding=1 if i < len(hidden_dims)-2 else 0),
                nn.BatchNorm2d(hidden_dims[i+1]) if i < len(hidden_dims)-2 else nn.Identity(),
                nn.LeakyReLU() if i < len(hidden_dims)-2 else nn.Sigmoid()
            ))
        self.cnn_layer = nn.Sequential(*modules)

    def forward(self, z, cond):
        B, C, H, W = z.size()
        cond_broadcast = self.cond_proj(cond).view(B, C, 1, 1).expand(B, C, H, W)
        h = torch.cat([z, cond_broadcast], dim=1)
        h = self.fc(h)
        out = self.cnn_layer(h)
        return out
