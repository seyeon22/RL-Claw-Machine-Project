"""상위 정책(물체 + 집기 위치) PPO.   python hl_rl.py <C|D> <시드>   -> models/hl_<C|D>_s<시드>.pt

- 한 결정 = 집기 시도 1회. 할인은 그 시도에 실제로 걸린 제어 스텝 수 k 만큼 γ^k (γ = 0.997, SMDP)
- 네트워크: 물체마다 같은 인코더 + 후보마다 같은 점수 헤드 (물체 순서·개수와 무관). 마스크된 후보는 고를 수 없다
- C: 물체는 규칙(모델 A/B 와 같은 튜닝한 물체 점수)이 고르고, PPO 는 그 물체의 후보 9개 중 하나만 고른다
  D: PPO 가 (물체, 후보) 126개 중에서 고른다
- 하위 운반 = 튜닝한 규칙 (results/low_rule.json), 보상 = R3 (+20 / −10 / −5)
"""
import json
import os
import sys
import time
from multiprocessing import Pipe, get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402

R_SCALE = 0.1


class Net(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(cb.F_OBJ + cb.F_GLOB, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.cand = nn.Sequential(nn.Linear(h + cb.F_CAND, h), nn.ReLU())
        self.act = nn.Sequential(nn.Linear(h + 2 * h + cb.F_GLOB, h), nn.ReLU(), nn.Linear(h, 1))
        self.val = nn.Sequential(nn.Linear(2 * h + cb.F_GLOB, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, o):
        O, Cd, G, M = o
        om = M.any(-1)
        h = self.enc(torch.cat([O, G[:, None].expand(-1, O.shape[1], -1)], -1)) * om[..., None]
        mean = h.sum(1) / om.sum(1, keepdim=True).clamp(min=1)
        mx = h.masked_fill(~om[..., None], -1e4).max(1).values * om.any(1, keepdim=True)
        g = torch.cat([mean, mx, G], -1)
        hc = self.cand(torch.cat([h[:, :, None].expand(-1, -1, cb.NC, -1), Cd], -1))
        s = self.act(torch.cat([hc, g[:, None, None].expand(-1, O.shape[1], cb.NC, -1)], -1)).squeeze(-1)
        return s.masked_fill(~M, -1e8).flatten(1), self.val(g).squeeze(-1)


def batch(obs):
    return tuple(torch.as_tensor(np.stack([o[k] for o in obs])) for k in ("obj", "cand", "glob", "mask"))


def restrict(o, i):
    """모드 C: 규칙이 고른 물체 i 의 후보만 남긴다"""
    o = dict(o)
    M = np.zeros_like(o["mask"])
    M[i] = o["mask"][i]
    o["mask"] = M
    return o


def obj_rule():
    w = (cb.js(os.path.join(cb.RES, "hl_rules.json")) or {}).get("A", {}).get("w", cb.W_DEFAULT)
    return cb.rule_hl(w, "center")


def load_policy(spec):
    net = Net()
    net.load_state_dict(torch.load(spec["path"], map_location="cpu"))
    net.eval()
    mode = spec.get("mode", "D")
    base = cb.rule_hl(spec["w"], "center") if mode == "C" else None

    def act(o, env=None):
        if mode == "C":
            o = restrict(o, base(o) // cb.NC)
        with torch.no_grad():
            return int(net(batch([o]))[0].argmax(-1))
    return act


# ============================================================================================ 병렬 환경
def _worker(conn, seed0, mode, low, w):
    import torch as _t
    _t.set_num_threads(1)
    env = cb.make_env()
    env.low_pol = cb.build_low(low)
    base = cb.rule_hl(w, "center")
    nxt = [seed0]

    def reset():
        nxt[0] += 1
        return env.reset(nxt[0])

    def view(o):
        return restrict(o, base(o) // cb.NC) if mode == "C" else o
    o = view(reset())
    ret = succ = 0.0
    while True:
        cmd, a = conn.recv()
        if cmd == "obs":
            conn.send(o)
        elif cmd == "step":
            o2, r, d, ev = env.step(int(a))
            ret += r
            succ += ev["succ"]
            info = dict(k=max(1, round(ev["dt"] / 0.1)), succ=ev["succ"], miss=ev["miss"], air=ev["air"], j=ev["j"])
            if d:
                info["ep"] = (ret, succ, env.low.n_obj)
                ret = succ = 0.0
                o2 = reset()
            o = view(o2)
            conn.send((o, r, d, info))
        else:
            break


class VecEnv:
    def __init__(self, n, seed, mode, low, w):
        ctx = get_context("fork")
        self.c, self.p = [], []
        for k in range(n):
            a, b = Pipe()
            pr = ctx.Process(target=_worker, args=(b, 1_000_000 * (seed + 1) + 50_000 * k, mode, low, w), daemon=True)
            pr.start()
            self.c.append(a)
            self.p.append(pr)
        for c in self.c:
            c.send(("obs", None))
        self.o = [c.recv() for c in self.c]

    def step(self, A):
        for c, a in zip(self.c, A):
            c.send(("step", int(a)))
        R = [c.recv() for c in self.c]
        self.o = [x[0] for x in R]
        return R

    def close(self):
        for c in self.c:
            c.send(("close", None))


# ============================================================================================ PPO (SMDP)
def train(mode, seed, attempts, out, low, w, n_env=8, T=64, lr=3e-4, ent=0.01, epochs=6, mb=256, clip=0.2, lam=0.95, gamma=cb.GAMMA):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr)
    env = VecEnv(n_env, seed, mode, low, w)
    log, t, t0 = [], 0, time.time()
    while t < attempts:
        obs, A, R, Dn, LP, V, K = [], [], [], [], [], [], []
        for _ in range(T):
            o = batch(env.o)
            with torch.no_grad():
                lg, v = net(o)
                dist = torch.distributions.Categorical(logits=lg)
                a = dist.sample()
            res = env.step(a.numpy())
            t += n_env
            obs.append(o)
            A.append(a)
            LP.append(dist.log_prob(a))
            V.append(v)
            R.append(torch.tensor([x[1] * R_SCALE for x in res], dtype=torch.float32))
            Dn.append(torch.tensor([float(x[2]) for x in res]))
            K.append(torch.tensor([float(x[3]["k"]) for x in res]))
            for x in res:
                if "ep" in x[3]:
                    log.append((t, *x[3]["ep"]))
        with torch.no_grad():
            last = net(batch(env.o))[1]
        R, Dn, K, V, A, LP = map(torch.stack, (R, Dn, K, V, A, LP))
        g = gamma ** K
        Vx, adv, run = torch.cat([V, last[None]]), torch.zeros_like(R), torch.zeros(n_env)
        for s in reversed(range(T)):
            delta = R[s] + g[s] * Vx[s + 1] * (1 - Dn[s]) - Vx[s]
            run = delta + g[s] * lam * (1 - Dn[s]) * run
            adv[s] = run
        ret = (adv + V).flatten()
        O = tuple(torch.cat([o[k] for o in obs]) for k in range(4))
        A, LP, adv = A.flatten(), LP.flatten(), adv.flatten()
        for _ in range(epochs):
            for idx in torch.randperm(len(A)).split(mb):
                lg, v = net(tuple(x[idx] for x in O))
                dist = torch.distributions.Categorical(logits=lg)
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
                ratio = (dist.log_prob(A[idx]) - LP[idx]).exp()
                pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                loss = pg + 0.5 * F.mse_loss(v, ret[idx]) - ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if log and (t // (n_env * T)) % 10 == 0:
            L = log[-100:]
            print(f"t={t} ret={np.mean([x[1] for x in L]):.1f} picks={np.mean([x[2] for x in L]):.2f} "
                  f"{(time.time() - t0) / 60:.1f}min", flush=True)
    env.close()
    torch.save(net.state_dict(), out)
    with open(out.replace(".pt", ".csv"), "w") as f:
        f.write("t,ret,succ,n_obj\n" + "".join(f"{a},{b:.2f},{c},{d}\n" for a, b, c, d in log))
    json.dump(dict(mode=mode, seed=seed, attempts=t, low=low, w=w, minutes=(time.time() - t0) / 60), open(out.replace(".pt", ".json"), "w"))
    print(out, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def model_path(mode, seed):
    return os.path.join(cb.MODELS, f"hl_{mode}_s{seed}.pt")


if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    out = model_path(mode, seed)
    if os.path.exists(out):
        sys.exit(0)
    torch.set_num_threads(1)
    os.makedirs(cb.MODELS, exist_ok=True)
    low = cb.js(os.path.join(cb.RES, "low_rule.json"))["spec"]
    w = cb.js(os.path.join(cb.RES, "hl_rules.json"))["A"]["w"]
    train(mode, seed, int(os.environ.get("HL_ATTEMPTS", 60_000)), out, low, w, n_env=int(os.environ.get("HL_ENVS", 8)))
