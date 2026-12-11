import json, glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from style import *
from nav_env import DYN_R

R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("results/*_s0.json") if "posteval" not in f}
MODES = ["static", "dynamic"]
PE = json.load(open("results/posteval.json")) if os.path.exists("results/posteval.json") else {}
MODE_T = dict(static="Static obstacles", dynamic="Static + moving obstacles")


def binned(tag, col, bin_=5000, total=100000):
    e = np.array(R[tag]["episodes"])
    edges = np.arange(0, total + bin_, bin_)
    x, y = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (e[:, 0] > a) & (e[:, 0] <= b)
        if m.sum():
            x.append(b); y.append(e[m, col].mean())
    y = np.array(y, float)
    # light smoothing (3-bin moving average)
    ys = np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return np.array(x) / 1000, y, ys


def curves(tags_by_mode, colors, labels, col, ylabel, fname, pct=True, title=""):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, mode in zip(axs, MODES):
        for key, tag in tags_by_mode[mode].items():
            if tag not in R: continue
            x, y, ys = binned(tag, col)
            k = 100 if pct else 1
            ax.plot(x, y * k, color=colors[key], alpha=0.18, lw=1)
            ax.plot(x, ys * k, color=colors[key], lw=2, label=labels[key])
        ax.set_title(MODE_T[mode]); ax.set_xlabel("Environment steps (x1000)")
        ax.legend(loc="best")
    axs[0].set_ylabel(ylabel)
    if title: fig.suptitle(title, fontsize=11)
    plt.tight_layout(); plt.savefig(f"figs/{fname}", dpi=170); plt.close()


def algo_tags(mode): return {a: f"{a}_cnn_{mode}_s0" for a in ["dqn", "ppo", "sac"]}
def enc_tags(mode): return {e: f"ppo_{e}_{mode}_s0" for e in ["cnn", "vit", "convnext"]}


ALG = {m: algo_tags(m) for m in MODES}
ENC = {m: enc_tags(m) for m in MODES}

if __name__ == "__main__":
    what = sys.argv[1:] or ["algo", "enc", "traj", "internals", "actions"]
    if "algo" in what:
        curves(ALG, ALGO_C, ALGO_N, 3, "Success rate (%)", "algo_success.png")
        curves(ALG, ALGO_C, ALGO_N, 1, "Episode return", "algo_reward.png", pct=False)
        # collision + episode length
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
        for j, mode in enumerate(MODES):
            for a, tag in ALG[mode].items():
                if tag not in R: continue
                x, y, ys = binned(tag, 4); axs[0, j].plot(x, ys * 100, color=ALGO_C[a], lw=2, label=ALGO_N[a])
                x, y, ys = binned(tag, 2); axs[1, j].plot(x, ys, color=ALGO_C[a], lw=2, label=ALGO_N[a])
            axs[0, j].set_title(MODE_T[mode]); axs[1, j].set_xlabel("Environment steps (x1000)")
            axs[0, j].legend()
        axs[0, 0].set_ylabel("Collision rate (%)"); axs[1, 0].set_ylabel("Episode length (steps)")
        plt.tight_layout(); plt.savefig("figs/algo_collision_length.png", dpi=170); plt.close()
    if "enc" in what:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for e, tag in ENC["dynamic"].items():
            if tag not in R: continue
            x, y, ys = binned(tag, 3)
            ax.plot(x, y * 100, color=ENC_C[e], alpha=0.18); ax.plot(x, ys * 100, color=ENC_C[e], lw=2, label=ENC_N[e])
        ax.set_xlabel("Environment steps (x1000)"); ax.set_ylabel("Success rate (%)")
        ax.set_title("PPO with different encoders (moving obstacles)"); ax.legend()
        plt.tight_layout(); plt.savefig("figs/enc_success.png", dpi=170); plt.close()
    if "internals" in what:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
        for mode, ls in zip(MODES, ["-", "--"]):
            t = ALG[mode]
            if t["dqn"] in R:
                s = R[t["dqn"]]["stats"]; x = np.array([q["step"] for q in s]) / 1000
                axs[0].plot(x, [q["eps"] for q in s], ls, color=C_DQN, label=f"epsilon ({mode})")
                ax2 = axs[0].twinx() if mode == "static" else ax2
                q = np.array([q["q"] for q in s]); qs = np.convolve(q, np.ones(25) / 25, mode="same")
                ax2.plot(x, qs, ls, color="#555", lw=1, label=f"mean Q ({mode})")
                ax2.set_ylabel("mean Q(s,a)"); ax2.grid(False)
            if t["ppo"] in R:
                s = R[t["ppo"]]["stats"]; x = np.array([q["step"] for q in s]) / 1000
                axs[1].plot(x, [q["std"] for q in s], ls, color=C_PPO, label=f"policy std ({mode})")
            if t["sac"] in R:
                s = R[t["sac"]]["stats"]; x = np.array([q["step"] for q in s]) / 1000
                axs[2].plot(x, [q["alpha"] for q in s], ls, color=C_SAC, label=f"alpha ({mode})")
        axs[0].set_title("DQN: exploration rate and Q-value"); axs[0].set_ylabel("epsilon")
        axs[1].set_title("PPO: Gaussian policy std"); axs[1].set_ylabel("sigma (action units)")
        axs[2].set_title("SAC: entropy temperature"); axs[2].set_ylabel("alpha"); axs[2].set_yscale("log")
        for ax in axs: ax.set_xlabel("Environment steps (x1000)"); ax.legend(fontsize=7, loc="upper right")
        plt.tight_layout(); plt.savefig("figs/algo_internals.png", dpi=170); plt.close()
    if "traj" in what:
        fig, axs = plt.subplots(2, 3, figsize=(11, 7.4))
        for i, mode in enumerate(MODES):
            for j, a in enumerate(["dqn", "ppo", "sac"]):
                ax = axs[i, j]; arena_axes(ax); ax.add_patch(Rectangle_start())
                tag = ALG[mode][a]
                if tag not in R: continue
                trs = R[tag]["trajs"][:4]
                for k, tr in enumerate(trs):
                    p = np.array(tr["agent"])
                    c = C_SAC if tr["success"] else (C_DQN if tr["collision"] else "#999")
                    ax.plot(p[:, 0], p[:, 1], "-", color=c, lw=1.6, alpha=0.9, zorder=4)
                    ax.plot(*p[0], "o", color=C_AGENT, ms=4, zorder=5)
                    ax.plot(*p[-1], "x" if not tr["success"] else "*", color="k", ms=6, zorder=6)
                    if tr["dyn"] is not None and k == 0:
                        d = np.array(tr["dyn"])
                        for m in range(d.shape[1]):
                            ax.plot(d[:, m, 0], d[:, m, 1], ":", color=C_DYN, lw=1.2, zorder=3)
                            ax.add_patch(Circle(d[-1, m], DYN_R, color=C_DYN, alpha=0.75, zorder=3))
                sr = (PE[tag]["same"]["success"] if tag in PE else R[tag]["eval_summary"]["success"]) * 100
                ax.set_title(f"{ALGO_N[a]} - {MODE_T[mode].lower()}\n(eval success {sr:.0f}%)", fontsize=9)
        hs = [plt.Line2D([], [], color=C_SAC, label="successful episode"),
              plt.Line2D([], [], color=C_DQN, label="collision"),
              plt.Line2D([], [], color="#999", label="timeout"),
              plt.Line2D([], [], color=C_DYN, ls=":", label="moving-obstacle path (episode 1)")]
        fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False)
        plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("figs/trajectories.png", dpi=170); plt.close()
    if "actions" in what:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        sm = {}
        for a in ["dqn", "ppo", "sac"]:
            tag = ALG["static"][a]
            if tag not in R: continue
            turns, dturn = [], []
            for e in R[tag]["eval"]:
                acts = e["acts"]
                if a == "dqn":
                    t = np.array([22.5 if x == 2 else (-22.5 if x == 3 else 0.0) for x in acts])
                else:
                    t = np.clip(np.array(acts)[:, 1], -1, 1) * 22.5
                turns += list(t); dturn += list(np.abs(np.diff(t)))
            axs[0].hist(turns, bins=np.linspace(-23, 23, 47), color=ALGO_C[a], alpha=0.55, density=True, label=ALGO_N[a])
            sm[a] = np.mean(dturn)
        axs[0].set_xlabel("Heading change per step (deg)"); axs[0].set_ylabel("density"); axs[0].legend()
        axs[0].set_title("Steering command distribution (static, eval)")
        axs[1].bar([ALGO_N[a] for a in sm], [sm[a] for a in sm], color=[ALGO_C[a] for a in sm])
        for i, a in enumerate(sm): axs[1].text(i, sm[a] + 0.2, f"{sm[a]:.1f}", ha="center")
        axs[1].set_ylabel("mean |change in steering| (deg/step)"); axs[1].set_title("Steering jerk (lower = smoother)")
        plt.tight_layout(); plt.savefig("figs/actions.png", dpi=170); plt.close()
        json.dump(sm, open("results/smoothness.json", "w"))
    print("done", what)
