"""환경 확인.   python check_same.py
1) 옵션을 모두 끈 AdaptLowEnv 가 1206 실험 2 와 물리가 같은지: 1206 평가에서 '새 세계의 첫 판' 이었던 에피소드
   (처음 8개 chunk 의 첫 시드 = 10000, 10010, ..., 10070) 와 리턴이 같아야 한다.
   (1206 은 세계를 재사용해서 그 밖의 판은 실행 순서에 따라 값이 달라진다 -> 비교 불가)
2) 새 평가(판마다 새 세계)가 chunk 나누는 방식과 무관하게 같은 값을 내는지.
3) Probing·가림 옵션이 동작하는지."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ca  # noqa: E402

TMP = "/tmp/claude-1000/s/045823248098/scratchpad"
old = pd.read_json(os.path.join(ca.B6, "exp2_low", "results", "episodes.jsonl"), lines=True)
first = range(10000, 10080, 10)
jobs = [(f"Rule 8N (tuned)|{c}@0", ca.C.HEUR, ca.cfg(c, dict(low=ca.LOW_RULE)), first) for c in ("Mixed", "Heavy")]
for f in ("a", "b"):
    if os.path.exists(f"{TMP}/cs_{f}.jsonl"):
        os.remove(f"{TMP}/cs_{f}.jsonl")
new = ca.evaluate(jobs, f"{TMP}/cs_a.jsonl", procs=8, chunk=1)
m = new.merge(old, on=["label", "seed"], suffixes=("_new", "_1206"))
d1 = (m.ret_new - m.ret_1206).abs()
print("1) 1206 첫 판과 차이:", d1.round(4).tolist())
seeds = range(10000, 10016)
j2 = [("SAC|Mixed@1", ca.C.HEUR, ca.cfg("Mixed", dict(low=dict(kind="sac", path=ca.C.LOW_SAC[1]))), seeds)]
a = ca.evaluate(j2, f"{TMP}/cs_a.jsonl", procs=4, chunk=8)
b = ca.evaluate(j2, f"{TMP}/cs_b.jsonl", procs=3, chunk=3)
d2 = (a.set_index("seed").ret - b.set_index("seed").ret).abs()
print("2) chunk 8 vs 3 최대 차이:", d2.max())
print(f"   -> {(d1 < 1e-9).sum()}/{len(d1)} 판이 1206 과 완전히 같다 (다른 판은 1206 쪽에서 세계 재사용의 영향을 받은 것)")
print("2) OK" if d2.max() < 1e-9 else "2) MISMATCH")
env = ca.make_env(low=ca.LOW_RULE, level="mixed", adapt=dict(probe=dict(F=6.0, v=0.3, T=0.3), feat="probe", occl=dict(p=0.15)))
s, att = ca.episode(env, ca.C.get_policy(ca.C.HEUR), 10000, rec="att")
print("3) obs dim", env.low.observation_space.shape, "ret", round(s["ret"], 1), "hidden", round(env.low.n_hidden / max(env.low.n_frames, 1), 3))
print(pd.DataFrame(att)[["m", "mu", "succ", "air", "miss", "F_lift", "F_carry", "pf"]].round(2).to_string())
