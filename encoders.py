"""Visual encoders: Nature-CNN (last semester), Vision Transformer, ConvNeXt."""
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT = 256


class NatureCNN(nn.Module):
    """Last semester's encoder (Mnih et al., 2015), 64x64 input."""
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(1024, FEAT), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d, heads, mlp=2):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp), nn.GELU(), nn.Linear(d * mlp, d))
        self.last_attn = None

    def forward(self, x, keep_attn=False):
        h = self.n1(x)
        a, w = self.attn(h, h, h, need_weights=keep_attn, average_attn_weights=True)
        if keep_attn:
            self.last_attn = w.detach()
        x = x + a
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    """Small Vision Transformer (Dosovitskiy et al., 2021): 8x8 patches -> 64 tokens + [CLS]."""
    def __init__(self, in_ch, patch=8, dim=96, depth=2, heads=4):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, dim, patch, patch)
        n = (64 // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, FEAT), nn.ReLU())

    def forward(self, x, keep_attn=False):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for b in self.blocks:
            t = b(t, keep_attn)
        return self.head(self.norm(t[:, 0]))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


class CNXBlock(nn.Module):
    """ConvNeXt block (Liu et al., 2022): dw7x7 -> LN -> 1x1 (4x) -> GELU -> 1x1, residual."""
    def __init__(self, d):
        super().__init__()
        self.dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
        self.norm = LayerNorm2d(d)
        self.pw1 = nn.Conv2d(d, 4 * d, 1)
        self.pw2 = nn.Conv2d(4 * d, d, 1)
        self.gamma = nn.Parameter(torch.full((1, d, 1, 1), 1e-2))

    def forward(self, x):
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class ConvNeXt(nn.Module):
    """Scaled-down ConvNeXt: patchify stem 4x4/4 -> 16x16x32 -> 8x8x64 -> 4x4x128."""
    def __init__(self, in_ch, dims=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, dims[0], 4, 4), LayerNorm2d(dims[0]))
        layers = []
        for i, d in enumerate(dims):
            if i > 0:
                layers += [LayerNorm2d(dims[i - 1]), nn.Conv2d(dims[i - 1], d, 2, 2)]
            layers += [CNXBlock(d)]
        self.stages = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Sequential(nn.Linear(dims[-1] * 16, FEAT), nn.ReLU())

    def forward(self, x):
        f = self.stages(self.stem(x))
        f = self.norm(f.permute(0, 2, 3, 1)).flatten(1)
        return self.head(f)


def make_encoder(name, in_ch):
    return {"cnn": NatureCNN, "vit": ViT, "convnext": ConvNeXt}[name](in_ch)
