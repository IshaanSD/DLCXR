import torch

# -----------------------------
# Minimal Training Loop
# -----------------------------
def train_diffusion(model, dataloader, n_epoch=10, lr=1e-3, device = 'cuda'):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(n_epoch):
        pbar = tqdm(dataloader)
        for x, c in pbar:
            x = x.to(device)
            c = c.to(device)
            
            # Sample random timesteps for batch
            t = torch.randint(1, timesteps+1, (x.shape[0],), device=device)
            
            # Optional: mask some context features
            mask = torch.bernoulli(torch.full((x.shape[0],),0.9)).to(device)
            c = c * mask.unsqueeze(-1)
            
            # Add noise
            noise = torch.randn_like(x)
            x_t = perturb_input(x, t, noise)

            # Predict noise
            t_tensor = t.float().unsqueeze(-1)/timesteps
            pred_noise = model(x_t, t_tensor, c=c)

            loss = F.mse_loss(pred_noise, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {ep}: loss={loss.item():.5f}")