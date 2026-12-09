"""실험 1 보조: RL 을 빼고 '정보만' 비교한다.
튜닝한 규칙이 방문한 상태마다 한 수 앞 시뮬레이션(Lookahead 1)이 고른 물체를 정답으로 달고, 같은 상태·같은 정답으로
Partial 관측과 Full 관측 정책을 각각 지도학습(BC)한다.
  - BC-Full 이 Lookahead 에 가까우면: 정보와 네트워크는 충분하다 -> RL(A2C) 쪽 학습·최적화 문제
  - BC-Full 도 낮으면: 관측만으로는 시뮬레이션의 판단을 재현하기 어렵다 (미래 계산의 이점 / 표현 한계)
   python teacher_bc.py label   (상태 N_LAB 개에 정답 달기 -> data/teacher.npz)
   python teacher_bc.py fit     (Partial / Full x 시드 0~4 학습 -> models/bc_{partial,full}_s*.pt)"""
import os
import sys
from multiprocessing import get_context

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import c1206 as C  # noqa: E402
from rules import lookahead, rule  # noqa: E402

N_LAB = int(os.environ.get("N_LAB", 10_000))
DATA = os.path.join(HERE, "data", "teacher.npz")


def work(seeds):
    import torch
    torch.set_num_threads(1)
    env = C.make_env("full", level="mixed")
    beh = rule("heuristic", C.W)
    teach = lookahead(beh, depth=1, samples=4)
    out = []
    for s in seeds:
        env.reset(s)
        d = False
        while not d:
            of = env.obs()                          # Full (정확한 기하 + 물리)
            op = C.PileEnv.obs(env)                 # Partial (1204 관측, 잡음 포함)
            lab = teach(op, env)
            out.append((op, of, lab))
            _, _, d, _ = env.step(beh(op, env))
    return out


def label():
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    L = []
    with get_context("fork").Pool(int(os.environ.get("NPROC", 18))) as pool:
        for x in pool.imap_unordered(work, (range(9_000_000 + i, 9_000_000 + i + 2) for i in range(0, 10 ** 6, 2))):
            L += x
            if len(L) >= N_LAB:
                pool.terminate()
                break
    L = L[:N_LAB]
    np.savez_compressed(DATA, Op=np.stack([a["obj"] for a, _, _ in L]), Of=np.stack([b["obj"] for _, b, _ in L]),
                        G=np.stack([a["glob"] for a, _, _ in L]), M=np.stack([a["mask"] for a, _, _ in L]), a=np.array([c for *_, c in L]))
    print("labels", len(L))


def fit_one(a):
    mode, seed = a
    import torch
    torch.set_num_threads(1)
    z = np.load(DATA)
    O = z["Op"] if mode == "partial" else z["Of"]
    with C.f_obj(O.shape[-1]):
        D = C.rl.Data(len(O))
        for i in range(len(O)):
            o = dict(obj=O[i], glob=z["G"][i], mask=z["M"][i])
            D.add(o, int(z["a"][i]), 0.0, o, True)
        net = C.rl.offline("bc", D, seed, updates=6000)
    out = os.path.join(HERE, "models", f"bc_{mode}_s{seed}.pt")
    torch.save(net.state_dict(), out)
    # 학습에 안 쓴 정답과의 일치율은 따로 재지 않고, 평가는 evaluate.py 에서 한다
    return out


if __name__ == "__main__":
    if sys.argv[1] == "label":
        label()
    else:
        with get_context("fork").Pool(10) as pool:
            print(pool.map(fit_one, [(m, s) for m in ("partial", "full") for s in range(5)]))
