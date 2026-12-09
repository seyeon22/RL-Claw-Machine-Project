"""
물체 선택 정책 학습: DQN / Double DQN / A2C(n-step) / PPO+GAE / BC / Offline DQN / CQL / IQL.
모든 방법이 같은 네트워크(물체마다 같은 인코더 + 마스크)를 쓴다. 한 스텝 = 집기 시도 1회, 할인율도 시도 단위.
"""
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pile_env import F_GLOB, F_OBJ, N_MAX

R_SCALE = 0.1


class Net(nn.Module):
    """물체별 점수(로짓 또는 Q) 와 상태 가치. 물체 순서를 바꿔도 결과가 같다."""

    def __init__(self, h=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(F_OBJ + F_GLOB, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.act = nn.Sequential(nn.Linear(3 * h + F_GLOB, h), nn.ReLU(), nn.Linear(h, 1))
        self.val = nn.Sequential(nn.Linear(2 * h + F_GLOB, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, o):
        O, G, m = o
        h = self.enc(torch.cat([O, G[:, None].expand(-1, O.shape[1], -1)], -1)) * m[..., None]
        mean, mx = h.sum(1) / m.sum(1, keepdim=True).clamp(min=1), h.max(1).values
        g = torch.cat([mean, mx, G], -1)
        s = self.act(torch.cat([h, g[:, None].expand(-1, O.shape[1], -1)], -1)).squeeze(-1)
        return s.masked_fill(~m, -1e8), self.val(g).squeeze(-1)


def batch(obs):
    return (torch.as_tensor(np.stack([o["obj"] for o in obs])), torch.as_tensor(np.stack([o["glob"] for o in obs])),
            torch.as_tensor(np.stack([o["mask"] for o in obs])))


def take(o, i):
    return tuple(x[i] for x in o)


def load_policy(spec):
    net = Net()
    net.load_state_dict(torch.load(spec["path"], map_location="cpu"))
    net.eval()

    def act(o, env=None):
        with torch.no_grad():
            return int(net(batch([o]))[0].argmax(-1))
    return act


class Data:
    """전이 저장소 (replay buffer = offline dataset 같은 형식)"""

    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        z = lambda *s, t=np.float32: np.zeros((cap, *s), t)
        self.d = dict(O=z(N_MAX, F_OBJ), G=z(F_GLOB), M=z(N_MAX, t=bool), a=z(t=np.int64), r=z(), O2=z(N_MAX, F_OBJ), G2=z(F_GLOB),
                      M2=z(N_MAX, t=bool), done=z(), dt=z(), ep=z(t=np.int64))

    def add(self, o, a, r, o2, done, dt=0.0, ep=0):
        d, i = self.d, self.i
        d["O"][i], d["G"][i], d["M"][i], d["a"][i], d["r"][i] = o["obj"], o["glob"], o["mask"], a, r
        d["O2"][i], d["G2"][i], d["M2"][i], d["done"][i], d["dt"][i], d["ep"][i] = o2["obj"], o2["glob"], o2["mask"], done, dt, ep
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def save(self, path):
        np.savez_compressed(path, **{k: v[:self.n] for k, v in self.d.items()})

    @staticmethod
    def load(path, cap=None):
        z = np.load(path)
        n = len(z["a"])
        D = Data(max(cap or n, n))
        for k in D.d:
            D.d[k][:n] = z[k]
        D.n, D.i = n, n % D.cap
        return D

    def sample(self, rng, bs):
        i = rng.integers(self.n, size=bs)
        t = {k: torch.as_tensor(self.d[k][i]) for k in self.d if k not in ("dt", "ep")}
        return (t["O"], t["G"], t["M"]), t["a"], t["r"] * R_SCALE, (t["O2"], t["G2"], t["M2"]), t["done"]


def soft(tgt, net, tau):
    with torch.no_grad():
        for a, b in zip(tgt.parameters(), net.parameters()):
            a.lerp_(b, tau)


def td_loss(net, tgt, b, gamma, double=True, cql=0.0):
    o, a, r, o2, done = b
    qs = net(o)[0]
    q = qs.gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():
        q2 = tgt(o2)[0]
        v2 = q2.gather(1, net(o2)[0].argmax(1, keepdim=True)).squeeze(1) if double else q2.max(1).values
        y = r + gamma * (1 - done) * torch.where(done > 0, torch.zeros_like(v2), v2)
    loss = F.smooth_l1_loss(q, y)
    if cql:
        loss = loss + cql * (torch.logsumexp(qs, 1) - q).mean()      # 데이터에 없는 행동의 Q 를 누른다
    return loss


class Envs:
    """한 프로세스 안의 환경 여러 개. 학습 시드마다 겹치지 않는 물체 배치를 쓴다."""

    def __init__(self, seed, n=4, **cfg):
        from tasks import make_env
        self.e = [make_env(**cfg) for _ in range(n)]
        self.next = 1_000_000 * (seed + 1)
        self.o = [self._reset(e) for e in self.e]
        self.ret = np.zeros(n)
        self.log = []
        self.t = 0

    def _reset(self, e):
        self.next += 1
        return e.reset(self.next)

    def step(self, i, a):
        o2, r, d, ev = self.e[i].step(int(a))
        self.t += 1
        self.ret[i] += r
        last = self.o[i]
        self.o[i] = o2
        if d:
            self.log.append((self.t, self.ret[i], sum(x["succ"] for x in self.e[i].log)))
            self.ret[i] = 0
            self.o[i] = self._reset(self.e[i])
        return last, r, o2, d, ev


class Ckpt:
    def __init__(self, out, every):
        self.out, self.every, self.next = out, every, every

    def __call__(self, net, t, final=False):
        if final:
            torch.save(net.state_dict(), self.out + ".pt")
        elif self.every and t >= self.next:
            torch.save(net.state_dict(), f"{self.out}_{self.next}.pt")
            self.next += self.every


def dqn(env, steps, ck, seed, gamma=0.99, double=False, lr=5e-4, bs=128, eps_end=0.05, eps_frac=0.3, eps0=1.0, tau=0.01,
        warm=500, updates=1, init=None, data=None, cql=0.0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net()
    if init:
        net.load_state_dict(torch.load(init))
    tgt, opt = copy.deepcopy(net), torch.optim.Adam(net.parameters(), lr)
    D = data or Data(steps)
    n0 = D.n
    while env.t < steps:
        i = env.t % len(env.e)
        o = env.o[i]
        eps = max(eps_end, eps0 - (eps0 - eps_end) * env.t / (eps_frac * steps))
        if rng.random() < eps:
            a = rng.choice(np.flatnonzero(o["mask"]))
        else:
            with torch.no_grad():
                a = int(net(batch([o]))[0].argmax())
        o, r, o2, d, ev = env.step(i, a)
        D.add(o, a, r, o2, d, ev["dt"])
        if D.n >= max(warm, n0):
            for _ in range(updates):
                loss = td_loss(net, tgt, D.sample(rng, bs), gamma, double, cql)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10)
                opt.step()
                soft(tgt, net, tau)
        ck(net, env.t)
    return net


def rollout(env, net, T):
    """환경마다 T 스텝 -> 텐서 [T, n_env]"""
    n = len(env.e)
    obs, A, R, D, LP, V = [], [], [], [], [], []
    for _ in range(T):
        o = batch(env.o)
        with torch.no_grad():
            lg, v = net(o)
            dist = torch.distributions.Categorical(logits=lg)
            a = dist.sample()
        rr = [env.step(i, int(a[i])) for i in range(n)]
        obs.append(o)
        A.append(a)
        LP.append(dist.log_prob(a))
        V.append(v)
        R.append(torch.tensor([x[1] * R_SCALE for x in rr], dtype=torch.float32))
        D.append(torch.tensor([float(x[3]) for x in rr]))
    with torch.no_grad():
        last = net(batch(env.o))[1]
    return tuple(torch.stack([o[k] for o in obs]) for k in range(3)), *map(torch.stack, (A, R, D, LP, V)), last


def nstep_returns(R, D, V, last, gamma, n):
    """n-step 목표값: r_t + ... + γ^n V(s_{t+n}) (에피소드 끝이나 rollout 끝에서 자른다)"""
    T = len(R)
    Vx = torch.cat([V, last[None]])
    out = torch.zeros_like(R)
    for t in range(T):
        g, alive, c = torch.zeros_like(last), torch.ones_like(last), 1.0
        for k in range(t, min(t + n, T)):
            g += c * alive * R[k]
            alive = alive * (1 - D[k])
            c *= gamma
        out[t] = g + c * alive * Vx[min(t + n, T)]
    return out


def gae(R, D, V, last, gamma, lam):
    Vx, adv, a = torch.cat([V, last[None]]), torch.zeros_like(R), 0.0
    for t in reversed(range(len(R))):
        delta = R[t] + gamma * Vx[t + 1] * (1 - D[t]) - Vx[t]
        a = delta + gamma * lam * (1 - D[t]) * a
        adv[t] = a
    return adv


def a2c(env, steps, ck, seed, gamma=0.99, n=1, T=8, lr=1e-3, ent=0.01, init=None):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr)
    while env.t < steps:
        o, A, R, D, _, V, last = rollout(env, net, T)
        ret = nstep_returns(R, D, V, last, gamma, n).flatten()
        lg, v = net(tuple(x.flatten(0, 1) for x in o))
        dist = torch.distributions.Categorical(logits=lg)
        adv = ret - v.detach()
        loss = -(dist.log_prob(A.flatten()) * adv).mean() + 0.5 * F.mse_loss(v, ret) - ent * dist.entropy().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        ck(net, env.t)
    return net


def ppo(env, steps, ck, seed, gamma=0.99, lam=0.95, T=128, lr=3e-4, ent=0.01, epochs=10, mb=128, clip=0.2, init=None, vwarm=0):
    torch.manual_seed(seed)
    net = Net()
    if init:
        net.load_state_dict(torch.load(init))
    opt = torch.optim.Adam(net.parameters(), lr)
    it = 0
    while env.t < steps:
        o, A, R, D, LP, V, last = rollout(env, net, T)
        adv = gae(R, D, V, last, gamma, lam)
        ret = (adv + V).flatten()
        o, A, LP, adv = tuple(x.flatten(0, 1) for x in o), A.flatten(), LP.flatten(), adv.flatten()
        it += 1
        for _ in range(epochs):
            for i in torch.randperm(len(A)).split(mb):
                lg, v = net(take(o, i))
                dist = torch.distributions.Categorical(logits=lg)
                ad = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-8)
                ratio = (dist.log_prob(A[i]) - LP[i]).exp()
                pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                if it <= vwarm:        # 사전학습 정책에서 시작할 때: 가치 함수부터 맞춘다
                    pg = pg * 0
                loss = pg + 0.5 * F.mse_loss(v, ret[i]) - (ent if it > vwarm else 0) * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        ck(net, env.t)
    return net


# ---------------------------------------------------------------------------------------------- offline
def offline(algo, D, seed, updates=10_000, gamma=0.99, lr=3e-4, bs=256, cql=1.0, tau_iql=0.7, beta=3.0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=1e-4 if algo == "bc" else 0.0)
    if algo == "iql":
        qn = Net()
        qt, qopt = copy.deepcopy(qn), torch.optim.Adam(qn.parameters(), lr)
    tgt = copy.deepcopy(net)
    for _ in range(updates):
        b = D.sample(rng, bs)
        o, a, r, o2, done = b
        if algo == "bc":
            loss = F.cross_entropy(net(o)[0], a)
        elif algo in ("dqn", "cql"):
            loss = td_loss(net, tgt, b, gamma, True, cql if algo == "cql" else 0.0)
        else:                          # IQL: V 는 기대분위 회귀, Q 는 r + γV(s'), 정책은 이득이 큰 행동을 더 모방
            with torch.no_grad():
                q = qt(o)[0].gather(1, a[:, None]).squeeze(1)
                y = r + gamma * (1 - done) * qn(o2)[1]
            qs, v = qn(o)
            u = q - v
            lv = ((tau_iql - (u < 0).float()).abs() * u ** 2).mean()
            lq = F.smooth_l1_loss(qs.gather(1, a[:, None]).squeeze(1), y)
            qopt.zero_grad()
            (lv + lq).backward()
            qopt.step()
            soft(qt, qn, 0.01)
            w = (beta * u.detach()).exp().clamp(max=100)
            loss = (w * F.cross_entropy(net(o)[0], a, reduction="none")).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10)
        opt.step()
        soft(tgt, net, 0.01)
    return net


ALGOS = dict(dqn=dqn, a2c=a2c, ppo=ppo)


def train(algo, out, seed, steps, env_cfg, hp, every=0):
    if os.path.exists(out + ".pt"):
        print("skip", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.set_num_threads(1)
    t0 = time.time()
    env = Envs(seed, **env_cfg)
    ck = Ckpt(out, every)
    net = ALGOS[algo](env, steps, ck, seed, **hp)
    ck(net, env.t, final=True)
    with open(out + ".csv", "w") as f:
        f.write("t,ret,succ\n" + "".join(f"{a},{b:.3f},{c}\n" for a, b, c in env.log))
    json.dump(dict(algo=algo, seed=seed, steps=env.t, env=env_cfg, hp={k: v for k, v in hp.items() if k != "data"}, minutes=(time.time() - t0) / 60), open(out + ".json", "w"))
    print(out, f"{(time.time() - t0) / 60:.1f} min", "last-200 ret", np.mean([x[1] for x in env.log[-200:]]).round(2), flush=True)
