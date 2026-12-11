"""
Vectorised first-person visual navigation arena.

Same layout as last semester's arena (10 m x 10 m, 5 cylindrical obstacles,
goal at (8, 8), start in [1,3]x[1,3]).  The agent observes ONLY a 64x64 RGB
first-person camera image (stacked over the last K frames).  Distances are
used internally for rendering and for the reward signal, never as policy input.

mode="static"  : 5 fixed obstacles
mode="dynamic" : 5 fixed obstacles + 3 moving obstacles (bounce off walls/obstacles)
"""
import numpy as np

ARENA = 10.0
STATIC_OBS = np.array([[4, 4], [6, 3], [3, 7], [7, 6.5], [5, 5.5]], dtype=np.float32)
STATIC_R = 0.5
N_DYN = 3
DYN_R = 0.4
GOAL = np.array([8.0, 8.0], dtype=np.float32)
GOAL_R = 0.6
AGENT_R = 0.25
MAX_STEPS = 200
STEP = 0.25                 # m per forward action
TURN = np.pi / 8            # 22.5 deg per turn action
DYN_SPEED = (0.06, 0.10)    # m per step

# camera
W = H = 64
FOV = np.deg2rad(90)
FOCAL = (W / 2) / np.tan(FOV / 2)
CAM_H = 0.35
OBJ_H = 1.0
GOAL_H = 1.6
WALL_H = 1.2
HORIZON = H / 2

# reward
R_PROGRESS = 2.0
R_GOAL = 20.0
R_COLLIDE = -10.0
R_TIME = -0.05

COL_STATIC = np.array([70, 70, 80], np.float32)
COL_DYN = np.array([210, 80, 40], np.float32)
COL_GOAL = np.array([40, 200, 80], np.float32)
COL_WALL_A = np.array([170, 175, 195], np.float32)
COL_WALL_B = np.array([140, 145, 170], np.float32)
COL_FLOOR_A = np.array([150, 150, 150], np.float32)
COL_FLOOR_B = np.array([120, 120, 120], np.float32)

_cols = np.arange(W)
REL_ANG = np.arctan((_cols + 0.5 - W / 2) / FOCAL)[::-1].astype(np.float32)  # left of image = +angle
_rows = np.arange(H, dtype=np.float32) + 0.5


class NavEnv:
    def __init__(self, n_envs=8, mode="static", discrete=True, frame_stack=3, seed=0):
        self.n = n_envs
        self.mode = mode
        self.discrete = discrete
        self.k = frame_stack
        self.rng = np.random.default_rng(seed)
        self.n_dyn = N_DYN if mode == "dynamic" else 0
        self.pos = np.zeros((self.n, 2), np.float32)
        self.th = np.zeros(self.n, np.float32)
        self.t = np.zeros(self.n, np.int32)
        self.dpos = np.zeros((self.n, max(self.n_dyn, 1), 2), np.float32)
        self.dvel = np.zeros((self.n, max(self.n_dyn, 1), 2), np.float32)
        self.frames = np.zeros((self.n, self.k, 3, H, W), np.uint8)
        self.ep_ret = np.zeros(self.n, np.float32)
        self.ep_info = []

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, idx):
        for i in idx:
            self.pos[i] = self.rng.uniform(1, 3, 2)
            self.th[i] = self.rng.uniform(0, np.pi / 2)
            self.t[i] = 0
            self.ep_ret[i] = 0
            for j in range(self.n_dyn):
                while True:
                    p = self.rng.uniform(1.0, 9.0, 2)
                    if (np.linalg.norm(p - self.pos[i]) > 2.0 and np.linalg.norm(p - GOAL) > 1.2 and
                            np.all(np.linalg.norm(STATIC_OBS - p, axis=1) > STATIC_R + DYN_R + 0.2) and
                            all(np.linalg.norm(self.dpos[i, m] - p) > 2 * DYN_R + 0.2 for m in range(j))):
                        break
                a = self.rng.uniform(-np.pi, np.pi)
                s = self.rng.uniform(*DYN_SPEED)
                self.dpos[i, j] = p
                self.dvel[i, j] = [s * np.cos(a), s * np.sin(a)]
        img = self.render(idx)
        for n, i in enumerate(idx):
            self.frames[i] = img[n][None]

    def reset(self):
        self._reset_idx(range(self.n))
        return self.obs()

    def obs(self):
        # NOTE: must return a copy - a view would be overwritten in place by the next step()
        return self.frames.reshape(self.n, self.k * 3, H, W).copy()

    # ------------------------------------------------------------------ dynamics
    def _move_dynamic(self):
        if self.n_dyn == 0:
            return
        p = self.dpos + self.dvel
        # walls
        for ax in range(2):
            lo = p[..., ax] < DYN_R
            hi = p[..., ax] > ARENA - DYN_R
            self.dvel[..., ax] = np.where(lo | hi, -self.dvel[..., ax], self.dvel[..., ax])
            p[..., ax] = np.clip(p[..., ax], DYN_R, ARENA - DYN_R)
        # static obstacles: reflect velocity about the contact normal
        for c in STATIC_OBS:
            d = p - c
            dist = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-6
            hit = (dist < STATIC_R + DYN_R)[..., 0]
            nrm = d / dist
            vn = np.sum(self.dvel * nrm, -1, keepdims=True)
            refl = self.dvel - 2 * np.minimum(vn, 0) * nrm
            self.dvel = np.where(hit[..., None], refl, self.dvel)
            p = np.where(hit[..., None], c + nrm * (STATIC_R + DYN_R), p)
        self.dpos = p.astype(np.float32)

    def step(self, act):
        act = np.asarray(act)
        if self.discrete:
            fwd = np.where(act == 0, STEP, np.where(act == 1, -STEP, 0.0))
            turn = np.where(act == 2, TURN, np.where(act == 3, -TURN, 0.0))
        else:
            a = np.clip(act, -1, 1)
            fwd = 0.075 + 0.175 * a[:, 0]          # [-0.10, 0.25] m
            turn = TURN * a[:, 1]                  # [-22.5, 22.5] deg
        d_old = np.linalg.norm(self.pos - GOAL, axis=1)
        self.th = (self.th + turn).astype(np.float32)
        self.pos = (self.pos + np.stack([np.cos(self.th), np.sin(self.th)], 1) * fwd[:, None]).astype(np.float32)
        self._move_dynamic()
        self.t += 1
        d_new = np.linalg.norm(self.pos - GOAL, axis=1)

        coll = np.any(np.linalg.norm(self.pos[:, None] - STATIC_OBS[None], axis=2) < STATIC_R + AGENT_R, 1)
        coll |= np.any((self.pos < AGENT_R) | (self.pos > ARENA - AGENT_R), 1)
        if self.n_dyn:
            coll |= np.any(np.linalg.norm(self.pos[:, None] - self.dpos, axis=2) < DYN_R + AGENT_R, 1)
        goal = (d_new < GOAL_R) & ~coll
        timeout = (self.t >= MAX_STEPS) & ~coll & ~goal

        r = R_PROGRESS * (d_old - d_new) + R_TIME
        r = r + np.where(goal, R_GOAL, 0) + np.where(coll, R_COLLIDE, 0)
        r = r.astype(np.float32)
        self.ep_ret += r
        done = coll | goal | timeout
        trunc = timeout.copy()

        img = self.render(range(self.n))
        self.frames[:, :-1] = self.frames[:, 1:]
        self.frames[:, -1] = img
        next_obs_raw = self.obs()   # true next obs (before auto-reset)
        infos = []
        done_idx = np.nonzero(done)[0]
        for i in done_idx:
            infos.append(dict(ret=float(self.ep_ret[i]), len=int(self.t[i]), success=bool(goal[i]),
                              collision=bool(coll[i]), timeout=bool(timeout[i])))
        if len(done_idx):
            self._reset_idx(done_idx)
        return self.obs(), r, done, trunc, next_obs_raw, infos

    # ------------------------------------------------------------------ rendering
    def render(self, idx, pos=None, th=None, dpos=None):
        idx = list(idx)
        m = len(idx)
        pos = self.pos[idx] if pos is None else pos
        th = self.th[idx] if th is None else th
        dpos = (self.dpos[idx] if self.n_dyn else None) if dpos is None else dpos
        ang = th[:, None] + REL_ANG[None]                  # (m, W)
        dx, dy = np.cos(ang), np.sin(ang)
        cosr = np.cos(REL_ANG)[None]

        # circles: (cx, cy, r, h, colour id)
        circ = [(STATIC_OBS[None, k].repeat(m, 0), STATIC_R, OBJ_H, 0) for k in range(5)]
        if dpos is not None and self.n_dyn:
            circ += [(dpos[:, k], DYN_R, OBJ_H, 1) for k in range(self.n_dyn)]
        circ += [(GOAL[None].repeat(m, 0), GOAL_R, GOAL_H, 2)]

        K = len(circ) + 1
        dist = np.full((m, W, K), np.inf, np.float32)
        top = np.zeros((m, W, K), np.float32)
        bot = np.zeros((m, W, K), np.float32)
        col = np.zeros((m, W, K, 3), np.float32)

        # wall
        tx = np.where(dx > 0, (ARENA - pos[:, :1]) / np.maximum(dx, 1e-6), -pos[:, :1] / np.minimum(dx, -1e-6))
        ty = np.where(dy > 0, (ARENA - pos[:, 1:]) / np.maximum(dy, 1e-6), -pos[:, 1:] / np.minimum(dy, -1e-6))
        tw = np.minimum(tx, ty)
        hx = pos[:, :1] + dx * tw
        hy = pos[:, 1:] + dy * tw
        u = np.where(tx < ty, hy, hx)
        stripe = (np.floor(u * 2) % 2)[..., None]
        wc = COL_WALL_A * stripe + COL_WALL_B * (1 - stripe)
        dist[..., 0] = tw
        col[:, :, 0] = wc
        heights = [WALL_H]
        for k, (c, r, h, cid) in enumerate(circ, start=1):
            ox = pos[:, :1] - c[:, :1]
            oy = pos[:, 1:] - c[:, 1:]
            b = ox * dx + oy * dy
            cc = ox ** 2 + oy ** 2 - r ** 2
            disc = b ** 2 - cc
            t = -b - np.sqrt(np.maximum(disc, 0))
            ok = (disc > 0) & (t > 1e-3)
            dist[..., k] = np.where(ok, t, np.inf)
            # lambert shading using surface normal
            nx = (ox + dx * t) / r
            ny = (oy + dy * t) / r
            shade = 0.55 + 0.45 * np.clip(-(nx * dx + ny * dy), 0, 1)
            base = [COL_STATIC, COL_DYN, COL_GOAL][cid]
            col[:, :, k] = base * shade[..., None]
            heights.append(h)
        heights = np.array(heights, np.float32)
        perp = dist * cosr[..., None]
        top = HORIZON - (heights[None, None] - CAM_H) * FOCAL / perp
        bot = HORIZON + CAM_H * FOCAL / perp
        fog = np.exp(-dist / 14.0)[..., None]
        col = col * (0.35 + 0.65 * fog)

        rows = _rows[None, :, None, None]                    # (1,H,1,1)
        cover = (rows >= top[:, None]) & (rows <= bot[:, None]) & np.isfinite(dist[:, None])
        dsel = np.where(cover, dist[:, None], np.inf)         # (m,H,W,K)
        kidx = np.argmin(dsel, -1)                            # (m,H,W)
        anyc = np.isfinite(np.min(dsel, -1))
        img = np.take_along_axis(col[:, None].repeat(H, 1), kidx[..., None, None], 3)[:, :, :, 0]

        # floor / sky
        yy = _rows[None, :, None] - HORIZON
        fd = np.where(yy > 0, CAM_H * FOCAL / np.maximum(yy, 1e-3), 0) / cosr[:, None]  # (1,H,W)
        fx = pos[:, None, None, 0] + np.cos(ang)[:, None] * fd
        fy = pos[:, None, None, 1] + np.sin(ang)[:, None] * fd
        chk = ((np.floor(fx) + np.floor(fy)) % 2)[..., None]
        floor = (COL_FLOOR_A * chk + COL_FLOOR_B * (1 - chk)) * (0.45 + 0.55 * np.exp(-fd / 10.0)[..., None])
        sky = np.array([185, 215, 240], np.float32) - _rows[None, :, None, None] * 0.8
        bg = np.where((yy > 0)[..., None], floor, np.broadcast_to(sky, floor.shape))
        img = np.where(anyc[..., None], img, bg)
        return np.clip(img, 0, 255).astype(np.uint8).transpose(0, 3, 1, 2)   # (m,3,H,W)
