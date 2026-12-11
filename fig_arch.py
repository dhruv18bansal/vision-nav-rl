import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import *

plt.rcParams["axes.grid"] = False
fig, ax = plt.subplots(figsize=(11, 4.9))
ax.set_xlim(0, 110); ax.set_ylim(5, 56); ax.axis("off")


def box(x, y, w, h, txt, c, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1, color="#333"))


rows = [
    ("Nature-CNN\n(last semester)", 44, C_CNN,
     ["Conv 8x8/4\n32 ch", "Conv 4x4/2\n64 ch", "Conv 3x3/1\n64 ch", "Flatten\n4x4x64", "FC 256"]),
    ("ViT\n(Dosovitskiy 2021)", 26, C_VIT,
     ["Patchify 8x8\n64 tokens", "+[CLS] +pos\nemb, d=96", "Transformer\nblock x2\n(4-head MHSA)", "LayerNorm\n[CLS] token", "FC 256"]),
    ("ConvNeXt\n(Liu 2022)", 8, C_CNX,
     ["Stem 4x4/4\n16x16x32", "ConvNeXt blk\n(dw7x7, LN,\n1x1 x4, GELU)", "Down 2x2 +\nblk 8x8x64", "Down 2x2 +\nblk 4x4x128", "LN, flatten\nFC 256"]),
]
box(1, 22, 11, 14, "Input\n3 stacked\nRGB frames\n9x64x64", "#e8edf3", 8)
for name, y, c, blocks in rows:
    ax.text(16, y + 9.2, name, fontsize=8.5, weight="bold", color=c)
    x = 16
    arrow(12.4, 29, 15.6, y + 4)
    for b in blocks:
        box(x, y, 11.5, 8, b, matplotlib.colors.to_rgba(c, 0.18))
        if x > 16: arrow(x - 2.6, y + 4, x - 0.4, y + 4)
        x += 14
    arrow(x - 2.6, y + 4, 86.5, 29)
box(87, 22.5, 9, 13, "feature\n$f_t \\in \\mathbb{R}^{256}$", "#e8edf3", 8)
heads = [("DQN head\n$Q(s,\\cdot) \\in \\mathbb{R}^4$", C_DQN, 40), ("PPO heads\n$\\pi(a|s),\\ V(s)$", C_PPO, 25), ("SAC heads\n$\\pi(a|s),\\ Q_1, Q_2$", C_SAC, 10)]
for t, c, y in heads:
    box(99.5, y, 10, 8, t, matplotlib.colors.to_rgba(c, 0.25), 7.2)
    arrow(96.4, 29, 99.2, y + 4)
plt.tight_layout(); plt.savefig("figs/architectures.png", dpi=170); plt.close()
print("ok")
