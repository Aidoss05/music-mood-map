"""Қарапайым VAE және WGAN-GP (кестелік векторлар үшін)."""
import torch
import torch.nn as nn


def mlp(inp, out, hidden=64):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


# ---------------- VAE ----------------
class VAE(nn.Module):
    def __init__(self, dim, latent=2):
        super().__init__()
        self.enc = mlp(dim, 2 * latent)      # mu және log-variance
        self.dec = mlp(latent, dim)
        self.latent = latent

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        return mu, logvar

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # reparametrization trick
        return self.dec(z), mu, logvar

    def sample(self, n):
        with torch.no_grad():
            return self.dec(torch.randn(n, self.latent)).numpy()


def train_vae(X, beta=1.0, latent=2, epochs=30, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    model = VAE(X.shape[1], latent)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for b in torch.randperm(len(X)).split(256):
            xb = X[b]
            rec, mu, logvar = model(xb)
            rec_loss = ((rec - xb) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()
            loss = rec_loss + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        rec, mu, logvar = model(X)
        rec_loss = ((rec - X) ** 2).sum(1).mean().item()
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean().item()
    return model, rec_loss, kl


# ---------------- WGAN-GP ----------------
def train_wgan_gp(X, steps=2000, noise_dim=8, n_critic=5, gp_weight=10.0, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    G, D = mlp(noise_dim, X.shape[1]), mlp(X.shape[1], 1)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
    for _ in range(steps):
        for _ in range(n_critic):
            real = X[torch.randint(len(X), (256,))]
            fake = G(torch.randn(256, noise_dim)).detach()
            # gradient penalty: нақты мен жалған арасындағы нүктелерде градиент нормасы ~1 болуы керек
            eps = torch.rand(256, 1)
            mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
            grad = torch.autograd.grad(D(mix).sum(), mix, create_graph=True)[0]
            gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
            loss_d = D(fake).mean() - D(real).mean() + gp_weight * gp
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
        loss_g = -D(G(torch.randn(256, noise_dim))).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()

    def sample(n):
        with torch.no_grad():
            return G(torch.randn(n, noise_dim)).numpy()
    return sample
