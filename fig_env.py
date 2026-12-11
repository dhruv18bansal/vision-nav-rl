import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrow
from nav_env import *
from style import *

# ---------- Figure: arenas (static & dynamic) top-down
env = NavEnv(1, "dynamic", seed=3)
env.reset()
env.pos[0] = [2.0, 1.8]; env.th[0] = np.deg2rad(40)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, mode in zip(axs, ["static", "dynamic"]):
    arena_axes(ax)
    if mode == "dynamic":
        for j in range(3):
            p, v = env.dpos[0, j], env.dvel[0, j]
            ax.add_patch(Circle(p, DYN_R, color=C_DYN, alpha=0.9, zorder=3))
            ax.add_patch(FancyArrow(p[0], p[1], v[0] * 12, v[1] * 12, width=0.05, color=C_DYN, zorder=3))
    ax.add_patch(Rectangle_start())
    a = env.pos[0]; t = env.th[0]
    ax.plot(*a, "o", color=C_AGENT, ms=8, zorder=5)
    for s in (-1, 1):
        ax.plot([a[0], a[0] + 2.2 * np.cos(t + s * np.pi / 4)], [a[1], a[1] + 2.2 * np.sin(t + s * np.pi / 4)],
                "--", color=C_AGENT, lw=1)
    ax.set_title("Static arena (5 fixed obstacles)" if mode == "static"
                 else "Dynamic arena (5 fixed + 3 moving obstacles)")
handles = [plt.Line2D([], [], marker="o", ls="", color=C_STATIC, ms=10, label="Static obstacle"),
           plt.Line2D([], [], marker="o", ls="", color=C_DYN, ms=10, label="Moving obstacle (arrow = velocity x12)"),
           plt.Line2D([], [], marker="o", ls="", color=C_GOAL, ms=10, alpha=.5, label="Goal zone"),
           plt.Line2D([], [], marker="s", ls="", color="#9ab8de", ms=10, alpha=.6, label="Start region"),
           plt.Line2D([], [], ls="--", color=C_AGENT, label="Camera FOV (90°)")]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig("figs/arenas.png", dpi=170); plt.close()

# ---------- Figure: first-person camera frames
poses = [([2.0, 1.8], 40), ([3.3, 3.0], 45), ([6.0, 5.0], 80), ([6.8, 7.4], 30), ([5.5, 2.0], 120)]
pos = np.array([p for p, _ in poses], np.float32); th = np.deg2rad([t for _, t in poses]).astype(np.float32)
envs = NavEnv(5, "dynamic", seed=3); envs.reset()
envs.dpos[:] = env.dpos[0]
imgs = envs.render(range(5), pos=pos, th=th)
titles = ["Start pose", "Obstacle looming", "Moving obstacle", "Goal close", "Wall / side view"]
fig, axs = plt.subplots(1, 5, figsize=(11, 2.6))
for i in range(5):
    axs[i].imshow(imgs[i].transpose(1, 2, 0), interpolation="nearest")
    axs[i].set_title(titles[i], fontsize=9); axs[i].axis("off")
plt.tight_layout(); plt.savefig("figs/camera_frames.png", dpi=170); plt.close()

# ---------- Figure: frame stack of a moving obstacle approaching
e = NavEnv(1, "dynamic", seed=0); e.reset()
e.pos[0] = [5.0, 1.5]; e.th[0] = np.pi / 2
e.dpos[0, 0] = [3.2, 4.2]; e.dvel[0, 0] = [0.09, -0.02]
e.dpos[0, 1] = [9, 9]; e.dpos[0, 2] = [9, 1]
frames = []
for k in range(7):
    frames.append(e.render([0])[0])
    e.dpos[0] += e.dvel[0] * 3
fig, axs = plt.subplots(1, 4, figsize=(9, 2.6))
for i, k in enumerate([0, 2, 4]):
    axs[i].imshow(frames[k].transpose(1, 2, 0)); axs[i].axis("off"); axs[i].set_title(["stacked frame t-2", "stacked frame t-1", "stacked frame t"][i], fontsize=9)
diff = np.abs(frames[4].astype(int) - frames[0].astype(int)).sum(0)
axs[3].imshow(diff, cmap="magma"); axs[3].axis("off"); axs[3].set_title("|frame t - frame t-2|", fontsize=9)
plt.tight_layout(); plt.savefig("figs/frame_stack.png", dpi=170); plt.close()
print("ok")
