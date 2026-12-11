"""Interpretability figures: value heatmaps, saliency (CNN/ConvNeXt), ViT attention."""
import numpy as np, torch, matplotlib, json, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from posteval import load
from train import to_t
from nav_env import NavEnv, STATIC_OBS, STATIC_R, GOAL, DYN_R
from style import *

torch.set_num_threads(2)


def value_map(tag, mode, dpos=None, res=0.25):
    ag = load(tag)
    env = NavEnv(1, mode, seed=0); env.reset()
    xs = np.arange(0.5, 9.51, res)
    V = np.full((len(xs), len(xs)), np.nan)
    pts, ths = [], []
    for i, y in enumerate(xs):
        for j, x in enumerate(xs):
            p = np.array([x, y])
            if np.any(np.linalg.norm(STATIC_OBS - p, axis=1) < STATIC_R + 0.25): continue
            if dpos is not None and np.any(np.linalg.norm(dpos - p, axis=1) < DYN_R + 0.25): continue
            pts.append((i, j, x, y)); ths.append(np.arctan2(GOAL[1] - y, GOAL[0] - x))
    pos = np.array([[p[2], p[3]] for p in pts], np.float32); th = np.array(ths, np.float32)
    vals = []
    for s in range(0, len(pos), 200):
        n = len(pos[s:s + 200])
        dp = None if dpos is None else np.repeat(dpos[None], n, 0).astype(np.float32)
        env.n_dyn = 0 if dpos is None else len(dpos)
        img = env.render(range(n), pos=pos[s:s + 200], th=th[s:s + 200], dpos=dp) if dp is not None else \
            env.render(range(n), pos=pos[s:s + 200], th=th[s:s + 200], dpos=None)
        o = np.concatenate([img] * 3, 1)
        vals.append(ag.value(o))
    vals = np.concatenate(vals)
    for (i, j, _, _), v in zip(pts, vals): V[i, j] = v
    return xs, V


def fig_values():
    dpos = np.array([[2.0, 5.0], [6.5, 1.5], [8.0, 5.0]], np.float32)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (tag, mode, dp, title) in zip(axs, [("ppo_cnn_static_s0", "static", None, "PPO-CNN, static arena"),
                                               ("ppo_cnn_dynamic_s0", "dynamic", dpos, "PPO-CNN, dynamic arena (snapshot)")]):
        xs, V = value_map(tag, mode, dp)
        arena_axes(ax)
        im = ax.imshow(V, origin="lower", extent=(0.375, 9.625, 0.375, 9.625), cmap="RdYlGn", zorder=0.5)
        if dp is not None:
            for p in dp: ax.add_patch(Circle(p, DYN_R, color=C_DYN, zorder=3))
        ax.set_title(title); plt.colorbar(im, ax=ax, fraction=0.046, label="V(s)  (agent facing goal)")
    plt.tight_layout(); plt.savefig("figs/value_heatmap.png", dpi=170); plt.close()


def saliency(ag, o):
    x = to_t(o).requires_grad_(True)
    v = ag.net(x)[2].sum()
    v.backward()
    s = x.grad.abs().reshape(len(o), 3, 3, 64, 64).sum(2)[:, -1]   # last frame
    return s.numpy()


def vit_attn(ag, o):
    enc = ag.net.enc
    with torch.no_grad():
        enc(to_t(o), keep_attn=True)
    a = enc.blocks[-1].last_attn[:, 0, 1:].reshape(len(o), 8, 8).numpy()
    return np.kron(a, np.ones((8, 8)))


def fig_attention(mode="dynamic"):
    env = NavEnv(4, mode, seed=5); env.reset()
    poses = np.array([[2.0, 1.8], [3.4, 2.9], [6.0, 5.0], [6.6, 7.3]], np.float32)
    ths = np.deg2rad([40, 45, 80, 30]).astype(np.float32)
    dpos = np.array([[[5.6, 6.9], [1.9, 4.1], [5.7, 1.7]]] * 4, np.float32)
    dpos[2, 0] = [5.4, 6.6]; dpos[1, 2] = [4.6, 3.3]
    img = env.render(range(4), pos=poses, th=ths, dpos=dpos)
    o = np.concatenate([img] * 3, 1)
    rows = [("Camera input", None)]
    maps = {}
    for enc in ["cnn", "convnext", "vit"]:
        ag = load(f"ppo_{enc}_{mode}_s0")
        maps[enc] = vit_attn(ag, o) if enc == "vit" else saliency(ag, o)
    fig, axs = plt.subplots(4, 4, figsize=(9, 9.2))
    names = ["Camera input", "Nature-CNN saliency |dV/dx|", "ConvNeXt saliency |dV/dx|", "ViT [CLS] attention (last layer)"]
    for i in range(4):
        axs[0, i].imshow(img[i].transpose(1, 2, 0))
        for r, enc in enumerate(["cnn", "convnext", "vit"], start=1):
            m = maps[enc][i]; m = m / (m.max() + 1e-9)
            axs[r, i].imshow(img[i].transpose(1, 2, 0).mean(2), cmap="gray", alpha=1)
            axs[r, i].imshow(m, cmap="inferno", alpha=0.65)
    for r in range(4):
        axs[r, 0].set_ylabel(names[r], fontsize=8.5)
        for i in range(4):
            axs[r, i].set_xticks([]); axs[r, i].set_yticks([]); axs[r, i].grid(False)
    plt.tight_layout(); plt.savefig("figs/attention_saliency.png", dpi=170); plt.close()


if __name__ == "__main__":
    what = sys.argv[1:] or ["values", "attn"]
    if "values" in what: fig_values()
    if "attn" in what: fig_attention()
    print("ok")
