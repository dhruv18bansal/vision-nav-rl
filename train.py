"""DQN / PPO / SAC from pixels on the NavEnv arena.

usage: python train.py --algo sac --enc cnn --mode static --steps 60000 --seed 0
"""
import argparse, json, os, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nav_env import NavEnv
from encoders import make_encoder, FEAT

torch.set_num_threads(1)
N_ENVS = 8
STACK = 3
IN_CH = 3 * STACK


def to_t(o):
    return torch.as_tensor(o, dtype=torch.float32) / 255.0


def aug(x, pad=4):
    """DrQ random-shift augmentation (Yarats et al., 2021): pad 4 px (replicate) + random 64x64 crop."""
    n = x.shape[0]
    x = F.pad(x, (pad,) * 4, mode="replicate")
    eps = 1.0 / (64 + 2 * pad)
    ar = torch.linspace(-1 + eps, 1 - eps, 64 + 2 * pad)[:64]
    ar = ar[:, None].repeat(1, 64)[:, :, None]
    base = torch.cat([ar.transpose(1, 0), ar], 2)[None].repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2)).float() * 2.0 / (64 + 2 * pad)
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


ARGS = None


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class Replay:
    def __init__(self, cap, act_shape, act_dtype):
        self.o = np.zeros((cap, IN_CH, 64, 64), np.uint8)
        self.o2 = np.zeros((cap, IN_CH, 64, 64), np.uint8)
        self.a = np.zeros((cap,) + act_shape, act_dtype)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.i, self.full = cap, 0, False

    def add(self, o, a, r, o2, d):
        for k in range(len(o)):
            self.o[self.i], self.a[self.i], self.r[self.i], self.o2[self.i], self.d[self.i] = o[k], a[k], r[k], o2[k], d[k]
            self.i = (self.i + 1) % self.cap
            self.full |= self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, b):
        idx = np.random.randint(0, len(self), b)
        return (to_t(self.o[idx]), torch.as_tensor(self.a[idx]), torch.as_tensor(self.r[idx]),
                to_t(self.o2[idx]), torch.as_tensor(self.d[idx]))


# ======================================================================== DQN
class QNet(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = make_encoder(enc, IN_CH)
        self.head = mlp(FEAT, 4)

    def forward(self, x):
        return self.head(self.enc(x))


class DQN:
    discrete = True

    def __init__(self, enc, total):
        self.q = QNet(enc)
        self.qt = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=ARGS.lr)
        self.buf = Replay(20000, (), np.int64)
        self.eps, self.episodes, self.updates = 1.0, 0, 0
        self.total = total
        self.nq = [[] for _ in range(N_ENVS)]
        self._gam = np.zeros(20000, np.float32)
        self.stats = []

    def act(self, o, det=False):
        with torch.no_grad():
            a = self.q(to_t(o)).argmax(1).numpy()
        if not det:
            rnd = np.random.rand(len(a)) < self.eps
            a = np.where(rnd, np.random.randint(0, 4, len(a)), a)
        return a

    def observe(self, o, a, r, o2, term, done, step):
        n = ARGS.nstep
        for i in range(len(o)):                       # n-step return assembly per env
            self.nq[i].append((o[i], a[i], r[i]))
            if len(self.nq[i]) == n or done[i]:
                while self.nq[i]:
                    R = sum((0.99 ** k) * x[2] for k, x in enumerate(self.nq[i]))
                    self.buf.add([self.nq[i][0][0]], [self.nq[i][0][1]], [R], [o2[i]], [term[i]])
                    self._gam[self.buf.i - 1] = 0.99 ** len(self.nq[i])
                    self.nq[i].pop(0)
                    if not done[i]:
                        break
        frac = min(1.0, step / (0.3 * self.total))
        self.eps = 1.0 + frac * (0.05 - 1.0)          # linear decay to 0.05 over first 30% of steps
        if len(self.buf) < 1000:
            return
        for _ in range(ARGS.utd):
            idx = np.random.randint(0, len(self.buf), 64)
            ob, o2b = to_t(self.buf.o[idx]), to_t(self.buf.o2[idx])
            if ARGS.aug:
                ob, o2b = aug(ob), aug(o2b)
            ab = torch.as_tensor(self.buf.a[idx]); rb = torch.as_tensor(self.buf.r[idx])
            db = torch.as_tensor(self.buf.d[idx]); gb = torch.as_tensor(self._gam[idx])
            with torch.no_grad():
                a2 = self.q(o2b).argmax(1, keepdim=True)                       # Double DQN
                tgt = rb + gb * (1 - db) * self.qt(o2b).gather(1, a2)[:, 0]
            qv = self.q(ob).gather(1, ab[:, None])[:, 0]
            loss = F.smooth_l1_loss(qv, tgt)
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.q.parameters(), 10); self.opt.step()
            self.updates += 1
            if self.updates % 500 == 0:
                self.qt.load_state_dict(self.q.state_dict())
            if self.updates % 50 == 0:
                self.stats.append(dict(step=step, loss=loss.item(), eps=self.eps, q=qv.mean().item()))

    def value(self, o):
        with torch.no_grad():
            return self.q(to_t(o)).max(1).values.numpy()


# ======================================================================== PPO
class ACNet(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = make_encoder(enc, IN_CH)
        self.pi = mlp(FEAT, 2)
        self.v = mlp(FEAT, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def forward(self, x):
        f = self.enc(x)
        return self.pi(f), self.log_std.expand(len(f), 2), self.v(f)[:, 0]


class PPO:
    discrete = False

    def __init__(self, enc, total, T=256):
        self.net = ACNet(enc)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=ARGS.lr)
        self.T = T
        self.buf = []
        self.stats = []
        self.updates = 0

    def act(self, o, det=False):
        with torch.no_grad():
            mu, ls, v = self.net(to_t(o))
        mu, ls = mu.detach(), ls.detach()
        if det:
            return mu.clamp(-1, 1).numpy()
        a = mu + ls.exp() * torch.randn_like(mu)
        self._last = (a, torch.distributions.Normal(mu, ls.exp()).log_prob(a).sum(1), v)
        return a.numpy()

    def observe(self, o, a, r, o2_raw, term, trunc, step):
        a_t, lp, v = self._last
        # bootstrap value of truncated (timeout) episodes from the true final frame
        r = r.copy()
        if trunc.any():
            with torch.no_grad():
                vb = self.net(to_t(o2_raw[trunc]))[2].numpy()
            r[trunc] += 0.99 * vb
        self.buf.append((o.copy(), a_t, lp, v, torch.as_tensor(r), torch.as_tensor((term | trunc).astype(np.float32))))
        self._next_obs = o2_raw
        if len(self.buf) == self.T:
            self.update(step)
            self.buf = []

    def update(self, step, nxt=None):
        obs = np.stack([b[0] for b in self.buf])
        A = torch.stack([b[1] for b in self.buf]); LP = torch.stack([b[2] for b in self.buf])
        V = torch.stack([b[3] for b in self.buf]); R = torch.stack([b[4] for b in self.buf])
        D = torch.stack([b[5] for b in self.buf])
        with torch.no_grad():
            last_v = self.net(to_t(self.cur_obs))[2]
        adv = torch.zeros_like(R); g = 0
        for t in reversed(range(self.T)):
            nv = last_v if t == self.T - 1 else V[t + 1]
            delta = R[t] + 0.99 * nv * (1 - D[t]) - V[t]
            g = delta + 0.99 * 0.95 * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V
        n = self.T * obs.shape[1]
        obs = obs.reshape(n, IN_CH, 64, 64); A = A.reshape(n, 2); LP = LP.reshape(n)
        adv = adv.reshape(n); ret = ret.reshape(n)
        for ep in range(4):
            perm = np.random.permutation(n)
            for s in range(0, n, 256):
                idx = perm[s:s + 256]
                mu, ls, v = self.net(to_t(obs[idx]))
                dist = torch.distributions.Normal(mu, ls.exp())
                lp = dist.log_prob(A[idx]).sum(1)
                ratio = (lp - LP[idx]).exp()
                ad = adv[idx]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                vl = F.mse_loss(v, ret[idx])
                ent = dist.entropy().sum(1).mean()
                loss = pl + 0.5 * vl - 0.003 * ent
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
                self.updates += 1
        self.stats.append(dict(step=step, pl=pl.item(), vl=vl.item(), ent=ent.item(),
                               std=self.net.log_std.exp().mean().item()))

    def value(self, o):
        with torch.no_grad():
            return self.net(to_t(o))[2].numpy()


# ======================================================================== SAC
class Critic(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = make_encoder(enc, IN_CH)
        self.q1 = mlp(FEAT + 2, 1)
        self.q2 = mlp(FEAT + 2, 1)

    def forward(self, f, a):
        x = torch.cat([f, a], 1)
        return self.q1(x)[:, 0], self.q2(x)[:, 0]


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(FEAT, 4)

    def forward(self, f, det=False):
        mu, ls = self.net(f).chunk(2, 1)
        ls = ls.clamp(-5, 2)
        if det:
            return torch.tanh(mu), None
        u = mu + ls.exp() * torch.randn_like(mu)
        a = torch.tanh(u)
        lp = torch.distributions.Normal(mu, ls.exp()).log_prob(u).sum(1) - torch.log(1 - a ** 2 + 1e-6).sum(1)
        return a, lp


class SAC:
    discrete = False

    def __init__(self, enc, total):
        self.critic = Critic(enc)
        self.critic_t = copy.deepcopy(self.critic)
        self.actor = Actor()
        self.log_alpha = torch.tensor(np.log(0.1), requires_grad=True)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=ARGS.lr)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=ARGS.lr)
        self.al_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.buf = Replay(20000, (2,), np.float32)
        self.updates, self.stats = 0, []
        self.target_ent = -2.0

    def act(self, o, det=False):
        if not det and len(self.buf) < 1000:
            return np.random.uniform(-1, 1, (len(o), 2)).astype(np.float32)
        with torch.no_grad():
            a, _ = self.actor(self.critic.enc(to_t(o)), det)
        return a.numpy()

    def observe(self, o, a, r, o2, term, n_done, step):
        self.buf.add(o, a, r, o2, term)
        if len(self.buf) < 1000:
            return
        for _ in range(ARGS.utd):
            self._update(step)

    def _update(self, step):
        ob, ab, rb, o2b, db = self.buf.sample(64)
        if ARGS.aug:
            ob, o2b = aug(ob), aug(o2b)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            f2 = self.critic.enc(o2b)
            a2, lp2 = self.actor(f2)
            q1t, q2t = self.critic_t(self.critic_t.enc(o2b), a2)
            tgt = rb + 0.99 * (1 - db) * (torch.min(q1t, q2t) - alpha * lp2)
        f = self.critic.enc(ob)
        q1, q2 = self.critic(f, ab)
        cl = F.mse_loss(q1, tgt) + F.mse_loss(q2, tgt)
        self.c_opt.zero_grad(); cl.backward(); self.c_opt.step()
        self.updates += 1
        if self.updates % 2 == 0:   # delayed actor update, actor sees detached encoder features
            fd = f.detach()
            an, lp = self.actor(fd)
            q1n, q2n = self.critic(fd, an)
            al = (alpha * lp - torch.min(q1n, q2n)).mean()
            self.a_opt.zero_grad(); al.backward(); self.a_opt.step()
            alpha_loss = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
            self.al_opt.zero_grad(); alpha_loss.backward(); self.al_opt.step()
            with torch.no_grad():
                for p, pt in zip(self.critic.enc.parameters(), self.critic_t.enc.parameters()):
                    pt.mul_(0.95).add_(0.05 * p)
                for m, mt in ((self.critic.q1, self.critic_t.q1), (self.critic.q2, self.critic_t.q2)):
                    for p, pt in zip(m.parameters(), mt.parameters()):
                        pt.mul_(0.99).add_(0.01 * p)
            if self.updates % 50 == 0:
                self.stats.append(dict(step=step, cl=cl.item(), al=al.item(), alpha=alpha.item(),
                                       ent=-lp.mean().item(), q=q1.mean().item()))

    def value(self, o):
        with torch.no_grad():
            f = self.critic.enc(to_t(o))
            a, _ = self.actor(f, det=True)
            return torch.min(*self.critic(f, a)).numpy()


# ======================================================================== loop
def evaluate(agent, mode, n_eps=100, seed=12345, keep_traj=6):
    env = NavEnv(10, mode, discrete=agent.discrete, frame_stack=STACK, seed=seed)
    o = env.reset()
    per_env = n_eps // 10
    count = np.zeros(10, int)
    res, trajs = [], []
    cur = [[(env.pos[i].copy(), env.dpos[i, :env.n_dyn].copy() if env.n_dyn else None)] for i in range(10)]
    acts = [[] for _ in range(10)]
    while count.min() < per_env:
        a = agent.act(o, det=True)
        o, r, d, tr, _, infos = env.step(a)
        k = 0
        for i in range(10):
            acts[i].append(a[i].tolist() if not agent.discrete else int(a[i]))
            if d[i]:
                if count[i] < per_env:
                    info = infos[k]
                    info["path"] = float(sum(np.linalg.norm(cur[i][j + 1][0] - cur[i][j][0]) for j in range(len(cur[i]) - 1)))
                    info["acts"] = acts[i]
                    res.append(info)
                    if len(trajs) < keep_traj and count[i] == 0:
                        trajs.append(dict(agent=[c[0].tolist() for c in cur[i]],
                                          dyn=[c[1].tolist() for c in cur[i]] if env.n_dyn else None,
                                          success=info["success"], collision=info["collision"]))
                count[i] += 1
                k += 1
                cur[i] = [(env.pos[i].copy(), env.dpos[i, :env.n_dyn].copy() if env.n_dyn else None)]
                acts[i] = []
            else:
                cur[i].append((env.pos[i].copy(), env.dpos[i, :env.n_dyn].copy() if env.n_dyn else None))
    return res, trajs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="dqn"); p.add_argument("--enc", default="cnn")
    p.add_argument("--mode", default="static"); p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--utd", type=int, default=2)
    p.add_argument("--aug", type=int, default=1); p.add_argument("--nstep", type=int, default=3)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    global ARGS
    ARGS = args
    tag = f"{args.algo}_{args.enc}_{args.mode}_s{args.seed}{args.tag}"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    Agent = dict(dqn=DQN, ppo=PPO, sac=SAC)[args.algo]
    agent = Agent(args.enc, args.steps)
    env = NavEnv(N_ENVS, args.mode, discrete=agent.discrete, frame_stack=STACK, seed=args.seed)
    o = env.reset()
    eps_log = []
    t0 = time.time()
    step = 0
    while step < args.steps:
        a = agent.act(o)
        o2, r, d, tr, o2raw, infos = env.step(a)
        step += N_ENVS
        term = (d & ~tr).astype(np.float32)
        if args.algo == "ppo":
            agent.cur_obs = o2
            agent.observe(o, a, r, o2raw, d & ~tr, tr, step)
        elif args.algo == "dqn":
            agent.observe(o, a, r, o2raw, term, d, step)
        else:
            agent.observe(o, a, r, o2raw, term, len(infos), step)
        for inf in infos:
            eps_log.append([step, inf["ret"], inf["len"], int(inf["success"]), int(inf["collision"]), int(inf["timeout"])])
        o = o2
        if step % 8000 == 0:
            last = np.array(eps_log[-50:]) if eps_log else np.zeros((1, 6))
            print(f"{tag} step {step} eps {len(eps_log)} ret {last[:,1].mean():.1f} succ {last[:,3].mean():.2f} "
                  f"coll {last[:,4].mean():.2f} t {time.time()-t0:.0f}s", flush=True)
    train_time = time.time() - t0
    ev, trajs = evaluate(agent, args.mode)
    summ = dict(success=np.mean([e["success"] for e in ev]), collision=np.mean([e["collision"] for e in ev]),
                timeout=np.mean([e["timeout"] for e in ev]), ret=np.mean([e["ret"] for e in ev]),
                steps_succ=float(np.mean([e["len"] for e in ev if e["success"]])) if any(e["success"] for e in ev) else None,
                path_succ=float(np.mean([e["path"] for e in ev if e["success"]])) if any(e["success"] for e in ev) else None)
    print(tag, "EVAL", summ, f"train {train_time:.0f}s", flush=True)
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    nparams = sum(p.numel() for p in make_encoder(args.enc, IN_CH).parameters())
    json.dump(dict(tag=tag, args=vars(args), episodes=eps_log, stats=agent.stats, eval=ev, eval_summary=summ,
                   trajs=trajs, train_time=train_time, enc_params=nparams), open(f"results/{tag}.json", "w"))
    sd = {k: v.state_dict() for k, v in vars(agent).items() if isinstance(v, nn.Module)}
    torch.save(sd, f"models/{tag}.pt")


if __name__ == "__main__":
    main()
