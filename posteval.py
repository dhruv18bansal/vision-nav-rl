"""Post-training analysis: collision type breakdown, cross-environment evaluation, latency."""
import json, glob, sys, time, os
import numpy as np
import torch
sys.argv = [sys.argv[0]]
import train
from train import DQN, PPO, SAC, to_t, IN_CH
from nav_env import NavEnv, STATIC_OBS, STATIC_R, DYN_R, AGENT_R, ARENA
from encoders import make_encoder

torch.set_num_threads(1)


class A:  # default args used by agent constructors
    lr = 3e-4; utd = 1; aug = 1; nstep = 3


train.ARGS = A


def load(tag):
    algo, enc = tag.split("_")[:2]
    ag = dict(dqn=DQN, ppo=PPO, sac=SAC)[algo](enc, 200000)
    sd = torch.load(f"models/{tag}.pt")
    for k, v in sd.items():
        getattr(ag, k).load_state_dict(v)
    return ag


class TrackEnv(NavEnv):
    def _reset_idx(self, idx):
        if not hasattr(self, "last"):
            self.last = {}
        for i in idx:
            self.last[i] = (self.pos[i].copy(), self.dpos[i, :self.n_dyn].copy() if self.n_dyn else None)
        super()._reset_idx(idx)


def ctype(pos, dpos):
    if np.any(pos < AGENT_R) or np.any(pos > ARENA - AGENT_R):
        return "wall"
    if dpos is not None and np.any(np.linalg.norm(dpos - pos, axis=1) < DYN_R + AGENT_R):
        return "moving"
    return "static"


def run_eval(agent, mode, n_eps=200, seed=777):
    env = TrackEnv(10, mode, discrete=agent.discrete, frame_stack=3, seed=seed)
    o = env.reset()
    per = n_eps // 10
    cnt = np.zeros(10, int)
    out = []
    while cnt.min() < per:
        a = agent.act(o, det=True)
        o, r, d, tr, _, infos = env.step(a)
        k = 0
        for i in np.nonzero(d)[0]:
            inf = infos[k]; k += 1
            if cnt[i] < per:
                if inf["collision"]:
                    inf["ctype"] = ctype(*env.last[i])
                out.append(inf)
            cnt[i] += 1
    s = lambda key: float(np.mean([e[key] for e in out]))
    ct = {c: float(np.mean([e.get("ctype") == c for e in out])) for c in ["wall", "static", "moving"]}
    return dict(success=s("success"), collision=s("collision"), timeout=s("timeout"), ret=s("ret"),
                steps_succ=float(np.mean([e["len"] for e in out if e["success"]])) if any(e["success"] for e in out) else None,
                ctypes=ct, n=len(out))


def latency(enc):
    e = make_encoder(enc, IN_CH).eval()
    x = torch.rand(1, IN_CH, 64, 64)
    with torch.no_grad():
        for _ in range(20): e(x)
        t = time.perf_counter()
        for _ in range(300): e(x)
    return (time.perf_counter() - t) / 300 * 1000


if __name__ == "__main__":
    res = {}
    for f in sorted(glob.glob("results/*_s0.json")):
        tag = os.path.basename(f)[:-5]
        if not os.path.exists(f"models/{tag}.pt"):
            continue
        ag = load(tag)
        mode = tag.split("_")[2]
        other = "dynamic" if mode == "static" else "static"
        res[tag] = dict(same=run_eval(ag, mode), cross=run_eval(ag, other))
        print(tag, res[tag]["same"]["success"], res[tag]["cross"]["success"], res[tag]["same"]["ctypes"], flush=True)
    res["latency_ms"] = {e: latency(e) for e in ["cnn", "vit", "convnext"]}
    res["params"] = {e: sum(p.numel() for p in make_encoder(e, IN_CH).parameters()) for e in ["cnn", "vit", "convnext"]}
    json.dump(res, open("results/posteval.json", "w"), indent=1)
    print(res["latency_ms"], res["params"])
