"""물체 선택 규칙. 모두 학습 정책과 같은 관측(잡음 포함)만 쓴다. 예외: lookahead 는 시뮬레이터를 되감아 쓰는 참고용 상한."""
import numpy as np

X, Y, Z, SIZE, CUBE, _, TILT, DENS, ABOVE, BLOCK, DBIN, DHAND, FAILS = range(13)
# Optimized Heuristic 의 가중치 (tune_heuristic.py 가 튜닝 시드에서 고름 -> heuristic.json)
DEFAULT_W = dict(block=1.0, above=1.0, z=1.0, dbin=0.1, fails=0.3, edge=0.0)


def score(o, w):
    O = o["obj"]
    edge = np.abs(O[:, [X, Y]]).max(1)
    return (-w["block"] * O[:, BLOCK] - w["above"] * O[:, ABOVE] + w["z"] * O[:, Z] - w["dbin"] * O[:, DBIN]
            - w["fails"] * O[:, FAILS] + w["edge"] * edge)


def rule(name, w=None, seed=0):
    rng = np.random.default_rng(seed)

    def act(o, env=None):
        O, m = o["obj"], o["mask"]
        if name == "random":
            return int(rng.choice(np.flatnonzero(m)))
        s = {"nearest": lambda: -O[:, DBIN], "highest": lambda: O[:, Z],
             "accessible": lambda: -O[:, BLOCK] - O[:, ABOVE] + 1e-3 * O[:, Z],
             "heuristic": lambda: score(o, w or DEFAULT_W)}[name]()
        return int(np.argmax(np.where(m, s, -1e9)))
    return act


def lookahead(base, depth=3, samples=2, gamma=1.0):
    """후보마다 시뮬레이터에서 실제로 집어 보고, 이후 depth-1 번은 base 규칙으로 이어서 누적 보상이 가장 큰 물체를 고른다.
    잡음(충격·위치 오차)은 새로 뽑으므로 실제 미래를 훔쳐보지는 않지만, 물체의 정확한 위치와 물리를 안다."""
    cnt = [0]

    def act(o, env):
        st = env.save()
        best, bk = -1e9, -1
        for k in np.flatnonzero(o["mask"]):
            tot = 0.0
            for s in range(samples):
                cnt[0] += 1
                env.restore(st, noise_seed=10_000_019 * (s + 1) + cnt[0] * 0 + len(env.log) * 7919 + int(env.t() * 1e3))
                oo, r, d, _ = env.step(int(k))
                tot += r
                for j in range(1, depth):
                    if d:
                        break
                    oo, r, d, _ = env.step(base(oo, env))
                    tot += r * gamma ** j
            if tot > best:
                best, bk = tot, int(k)
        env.restore(st)
        env.free(st)
        return bk
    return act
