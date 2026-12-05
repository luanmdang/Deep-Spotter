"""One small 1D CNN per device that maps a 5 s window to a 128-number embedding, trained to tell MM-Fit's known exercises
apart. In the configurations, src 'wrist' is the watch and src 'head' the earbud."""

import math
import os

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Shared settings of both encoders. The search (search.py) chose the width, the dilation (how far apart the last two
# layers look, which sets a 1.6 s field of view), each device's rotation range and the tempo change.
DESIGN = dict(width=64, kernel=3, dil=1, emb=128, dropout=0.1, scale_init=16.0, lr=0.002, wd=0.001, batch=256, epochs=15, ls=0.1,
              noise=0.03, tempo=0.0, rep='rawmag', family='cnn', depth=4, pool='avgmax', rot_mode='full')
DESIGN_ROT = {'wrist': 45, 'head': 180}   # rotation ranges (degrees) the search started from
CONFIGS = {
    'watch': dict(DESIGN, width=32, dil=3, tempo=0.15, src='wrist', rot_deg=20),
    'earbud_rot180': dict(DESIGN, width=32, dil=3, tempo=0.15, src='head', rot_deg=180),
}
for _deg in (0, 10, 20, 45, 90):   # earbud encoders trained with smaller rotation ranges (45 matches how the AirPods sit)
    CONFIGS[f'earbud_rot{_deg}'] = dict(CONFIGS['earbud_rot180'], rot_deg=_deg)
IN_CHANNELS = 8   # the 6 channels plus the magnitudes of specific force and rotation rate


def receptive_field(cfg):
    # How many input samples one output feature sees.
    k = cfg['kernel']
    return 1 + (max(k, 5) - 1) + (k - 1) + 1 + 2 * 2 * (k - 1) * cfg['dil']


def represent(x):
    # Add the length of the specific force and of the rotation rate: two channels that do not change when the device rotates.
    return torch.cat([x, x[:, :, :3].norm(dim=2, keepdim=True), x[:, :, 3:6].norm(dim=2, keepdim=True)], 2)


def _skew(ax):
    # The cross-product matrix of each unit axis, used to build rotations.
    K = torch.zeros(ax.shape[0], 3, 3, device=ax.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = ax[:, 2], -ax[:, 1], ax[:, 0]
    return K


def tempo_stretch(x, amount, g):
    """Replay each window up to `amount` faster or slower, as the same movement would measure: rotation rate scales with
    the speed, the moving part of the specific force with its square, and gravity (a 1 s moving average) only moves in time."""
    B, T, _ = x.shape
    s = 1 + amount * (2 * torch.rand(B, 1, device=x.device, generator=g) - 1)
    a = x[:, :, 0:3]
    grav = F.avg_pool1d(F.pad(a.transpose(1, 2), (10, 10), mode='reflect'), 21, 1).transpose(1, 2)
    # New sample positions, stretched about the window's center and mirrored back in at the edges.
    t = torch.arange(T, device=x.device, dtype=x.dtype)[None]
    c = (T - 1) / 2
    u = (t - c) / s + c
    u = (T - 1) - ((T - 1) - u.abs()).abs()
    i0 = u.floor().clamp(0, T - 2).long()
    f = (u - i0)[..., None]

    def take(z):   # linear interpolation at the new positions
        return torch.gather(z, 1, i0[..., None].expand(-1, -1, z.shape[2])) * (1 - f) + torch.gather(z, 1, (i0 + 1)[..., None].expand(-1, -1, z.shape[2])) * f

    G, A, W = take(grav), take(a - grav), take(x[:, :, 3:6])
    s3 = s[..., None]
    return torch.cat([G + A / s3 ** 2, W / s3], 2)


def augment(x, cfg, g):
    """Training-time changes that keep the exercise: a tempo change, a random rotation of the device by up to rot_deg
    degrees about a random axis (as if it sat differently), and a little noise."""
    if cfg['tempo'] > 0:
        x = tempo_stretch(x, cfg['tempo'], g)
    B = x.shape[0]
    eye = torch.eye(3, device=x.device)[None]
    ax = F.normalize(torch.randn(B, 3, device=x.device, generator=g), dim=1, eps=1e-8)
    th = torch.rand(B, device=x.device, generator=g) * math.radians(cfg['rot_deg'])
    K = _skew(ax)
    R = eye + torch.sin(th)[:, None, None] * K + (1 - torch.cos(th))[:, None, None] * (K @ K)
    x = torch.cat([torch.einsum('bij,btj->bti', R, x[:, :, 0:3]), torch.einsum('bij,btj->bti', R, x[:, :, 3:6])], 2)
    return x + cfg['noise'] * torch.randn(x.shape, device=x.device, generator=g)


class ConvBN(nn.Sequential):
    def __init__(self, ci, co, k, dil=1):
        super().__init__(nn.Conv1d(ci, co, k, 1, padding=dil * (k // 2), dilation=dil, bias=False), nn.BatchNorm1d(co), nn.ReLU())


class Encoder(nn.Module):
    """Four convolutions (width w, 2w, 2w, 4w. Halving the time steps after the second. The last two spread out by the
    dilation), the average and the maximum over time, and a linear map to a unit-length embedding. During training a
    cosine classifier over the known exercises sits on top."""
    def __init__(self, cfg, cin, ncls):
        super().__init__()
        w, k = cfg['width'], cfg['kernel']
        layers, c = [], cin
        for i, co in enumerate([w, 2 * w, 2 * w, 4 * w]):
            layers.append(ConvBN(c, co, k if i > 0 else max(k, 5), dil=cfg['dil'] if i >= 2 else 1))
            if i == 1:
                layers.append(nn.MaxPool1d(2))
            c = co
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(cfg['dropout'])
        self.proj = nn.Linear(2 * c, cfg['emb'])
        self.W = nn.Parameter(torch.randn(ncls, cfg['emb']) * 0.1)
        self.logs = nn.Parameter(torch.tensor(math.log(cfg['scale_init'])))

    def embed(self, x):
        h = self.body(x.transpose(1, 2))
        return F.normalize(self.proj(self.drop(torch.cat([h.mean(2), h.amax(2)], 1))), dim=1)

    def forward(self, x):
        # Cosine similarity to each class's weight vector, times a learned scale.
        z = self.embed(x)
        return self.logs.exp() * z @ F.normalize(self.W, dim=1).T, z


class Trained:
    """An encoder with the channel means and spreads of its training windows, which normalize its inputs."""
    def __init__(self, cfg, model, mu, sd):
        self.cfg, self.model, self.mu, self.sd = cfg, model, mu, sd

    def norm(self, a):
        return (represent(a) - self.mu) / self.sd

    @torch.inference_mode()
    def embed(self, X):
        X = X if torch.is_tensor(X) else torch.tensor(np.asarray(X), dtype=torch.float32, device=DEV)
        batch = int(os.environ.get('EMBED_BATCH', '4096'))
        return torch.cat([self.model.embed(self.norm(X[i:i + batch])) for i in range(0, len(X), batch)]).cpu().numpy().astype(np.float32, copy=False)

    def save(self, path):
        torch.save({'cfg': self.cfg, 'state': self.model.state_dict(), 'mu': self.mu, 'sd': self.sd, 'ncls': self.model.W.shape[0]}, path)

    @staticmethod
    def load(path):
        d = torch.load(path, map_location=DEV, weights_only=False)
        m = Encoder(d['cfg'], IN_CHANNELS, d['ncls']).to(DEV)
        m.load_state_dict(d['state'])
        m.eval()
        return Trained(d['cfg'], m, d['mu'], d['sd'])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_encoder(cfg, X, train_idx, val_idx, ylab, ncls, seed):
    """Train on X[train_idx] (a tensor on DEV) to classify ylab, and keep the weights of the best epoch on X[val_idx]
    among the second half of training. Returns the trained encoder and that accuracy."""
    seed_all(seed)
    g = torch.Generator(device=DEV).manual_seed(seed)
    tr, va, yl = torch.tensor(train_idx, device=DEV), torch.tensor(val_idx, device=DEV), torch.tensor(ylab, device=DEV)
    # Input normalization from the training windows.
    with torch.no_grad():
        R0 = represent(X[tr])
        mu, sd = R0.mean((0, 1)), R0.std((0, 1)).clamp_min(1e-6)

    def norm(a):
        return (represent(a) - mu) / sd

    # AdamW with a one-cycle learning rate, label smoothing, and fresh augmentation of every batch.
    model = Encoder(cfg, IN_CHANNELS, ncls).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    bs = cfg['batch']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg['lr'], total_steps=cfg['epochs'] * math.ceil(len(tr) / bs), pct_start=0.3)
    Xv, yv = norm(X[va]), yl[va]
    best, best_state = -1.0, None
    for ep in range(cfg['epochs']):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEV, generator=g)]
        for b in range(0, len(perm), bs):
            ib = perm[b:b + bs]
            if len(ib) < 8:   # skip a tiny last batch (unstable batch-norm statistics)
                continue
            logits, _ = model(norm(augment(X[ib], cfg, g)))
            loss = F.cross_entropy(logits, yl[ib], label_smoothing=cfg['ls'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if ep >= cfg['epochs'] // 2 or ep == cfg['epochs'] - 1:
            model.eval()
            with torch.no_grad():
                acc = (model(Xv)[0].argmax(1) == yv).float().mean().item()
            if acc >= best:
                best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return Trained(cfg, model, mu, sd), best
