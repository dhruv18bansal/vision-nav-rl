import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from nav_env import STATIC_OBS, STATIC_R, GOAL, GOAL_R

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.facecolor": "#f7f8fa", "axes.grid": True, "grid.color": "#e3e6ea",
                     "grid.linewidth": 0.7, "legend.fontsize": 8, "legend.frameon": True,
                     "legend.framealpha": 0.9, "figure.dpi": 100})
C_DQN, C_PPO, C_SAC = "#e06c3c", "#2f6fdb", "#1f9e74"
C_CNN, C_VIT, C_CNX = "#2f6fdb", "#9c4fd6", "#d99a1e"
C_STATIC, C_DYN, C_GOAL, C_AGENT = "#8a93a3", "#e0663a", "#21a35a", "#1b4fb0"
ALGO_C = dict(dqn=C_DQN, ppo=C_PPO, sac=C_SAC)
ENC_C = dict(cnn=C_CNN, vit=C_VIT, convnext=C_CNX)
ALGO_N = dict(dqn="DQN", ppo="PPO", sac="SAC")
ENC_N = dict(cnn="Nature-CNN", vit="ViT", convnext="ConvNeXt")


def Rectangle_start():
    return Rectangle((1, 1), 2, 2, color="#9ab8de", alpha=0.35, zorder=1)


def arena_axes(ax, goal=True):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    ax.set_facecolor("#eef2f7")
    for o in STATIC_OBS:
        ax.add_patch(Circle(o, STATIC_R, color=C_STATIC, zorder=2))
    if goal:
        ax.add_patch(Circle(GOAL, GOAL_R, color=C_GOAL, alpha=0.35, zorder=1))
        ax.plot(*GOAL, "D", color=C_GOAL, ms=6, zorder=2)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
