"""평가와 선택.   python evaluate.py <단계>
  exp1_val : 실험 1 후보(A·B·C·D)를 검증 배치(700~899)에서 평가 -> 가장 많이 뽑은 상위 정책 1개 -> results/hl_choice.json
  exp1     : 실험 1 최종 평가 (300판)
  exp2_val : 실험 2 하위 정책을 검증 배치에서 평가 -> 실험 3 에 쓸 알고리즘 (PPO/SAC 중 많이 뽑은 쪽) -> results/low_choice.json
  exp2     : 실험 2 최종 평가
  exp3     : 실험 3 최종 평가 (보상 R1~R4)
  exp4     : 실험 4 일반화 (추가 학습 없음, 8개 조건)
  all      : exp1 exp2 exp3 exp4 의 최종 평가를 모두 (끝난 것은 캐시에서 건너뜀)
라벨 = "<상위> / <하위>|<조건>@<학습 시드>".  RL 이 둘 다 들어간 조합은 같은 번호의 시드끼리 묶는다.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb  # noqa: E402
import hl_rl  # noqa: E402
import train_low  # noqa: E402

EVAL = os.path.join(cb.RES, "episodes.jsonl")
VAL = os.path.join(cb.RES, "val.jsonl")
SEEDS3 = (0, 1, 2)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


# ------------------------------------------------------------------------------------------- 정책 목록
def hl_specs():
    """이름 -> {학습 시드: 상위 spec}"""
    R = cb.js(os.path.join(cb.RES, "hl_rules.json"))
    P = {"A": {0: dict(kind="rule", w=R["A"]["w"], mode="center")},
         "B": {0: dict(kind="rule", w=R["B"]["w"], mode="geo")}}
    for m in ("C", "D"):
        ms = {s: hl_rl.model_path(m, s) for s in SEEDS3}
        if all(os.path.exists(p) for p in ms.values()):
            P[m] = {s: dict(kind="net", path=p, mode=m, w=R["A"]["w"]) for s, p in ms.items()}
    ch = cb.js(os.path.join(cb.RES, "hl_choice.json"))
    if ch:
        P["HL*"] = {0: ch["spec"]}
    return P


LOW_NAMES = {"ppo": "PPO", "sac": "SAC", "rppo": "RPPO"}


def low_specs():
    """이름 -> {학습 시드: 하위 spec}"""
    P = {"Rule": {0: cb.js(os.path.join(cb.RES, "low_rule.json"))["spec"]}}
    for algo, n in LOW_NAMES.items():
        for rew in cb.REWARDS:
            ms = {s: train_low.model_path(algo, rew, s) for s in SEEDS3}
            if all(os.path.exists(p) for p in ms.values()):
                P[f"{n}-{rew}"] = {s: dict(kind="sb3", algo=algo, path=p) for s, p in ms.items()}
    # 추가 실험: PPO 장기 학습 (200만 스텝, 중간 저장 50만/100만/150만)
    for k, lab in ((500_000, "0.5M"), (1_000_000, "1M"), (1_500_000, "1.5M"), (None, "2M")):
        ms = {s: os.path.join(cb.MODELS, f"low_ppo2M_R3_s{s}" + (f"_{k}" if k else "") + ".zip") for s in SEEDS3}
        if all(os.path.exists(p) for p in ms.values()):
            P[f"PPO-R3 {lab}"] = {s: dict(kind="sb3", algo="ppo", path=p) for s, p in ms.items()}
    return P


def jobs(pairs, conds, seeds=cb.SEEDS, tag=""):
    """pairs: [(상위 이름, 하위 이름)]"""
    H, L = hl_specs(), low_specs()
    J = []
    for c in conds:
        for hn, ln in pairs:
            if hn not in H or ln not in L:
                print("skip (없음):", hn, ln)
                continue
            hs, ls = H[hn], L[ln]
            ts = sorted(set(hs) | set(ls))
            for s in ts:
                h, lo = hs.get(s, hs[min(hs)]), ls.get(s, ls[min(ls)])
                J.append((f"{hn} / {ln}|{c}{tag}@{s}", h, dict(cb.COND[c], low=lo), seeds))
    return J


def run(J, cache=EVAL):
    return cb.load(cb.evaluate(J, cache))


def show(d, cols=("picks", "picks_lo", "picks_hi", "frac", "cleared", "miss_rate", "drop_rate", "time_per_pick", "attempts", "ret",
                  "grip_F", "off_frac", "seed_sd")):
    s = cb.summarize(d)
    print(s[["policy", "cond", *cols]].round(3).to_string(index=False), flush=True)
    return s


# ------------------------------------------------------------------------------------------- 단계
EXP1 = [("A", "Rule"), ("B", "Rule"), ("C", "Rule"), ("D", "Rule")]


def exp1_val():
    d = run(jobs(EXP1, ["Main"], cb.VAL_SEEDS, "#val"), VAL)
    s = show(d)
    best = s.sort_values("picks", ascending=False).policy.iloc[0].split(" / ")[0]
    H = hl_specs()
    if len(H[best]) > 1:          # RL 상위 정책이면 검증 배치에서 가장 좋은 학습 시드 하나로 고정
        g = d[d.policy == f"{best} / Rule"].groupby("ts").succ.mean()
        ts = int(g.idxmax())
        print("시드별 검증 성공 개수:", g.round(3).to_dict())
    else:
        ts = 0
    json.dump(dict(name=best, seed=ts, spec=H[best][ts], val=s.to_dict("records")), open(os.path.join(cb.RES, "hl_choice.json"), "w"),
              indent=1, ensure_ascii=False)
    print("chosen HL:", best, "seed", ts)


def exp2_pairs():
    return [("HL*", n) for n in ("Rule", "PPO-R3", "SAC-R3", "RPPO-R3")]


def exp2_val():
    d = run(jobs(exp2_pairs(), ["Main"], cb.VAL_SEEDS, "#val"), VAL)
    s = show(d)
    rl = s[s.policy.str.contains("PPO-R3|SAC-R3") & ~s.policy.str.contains("RPPO")].sort_values("picks", ascending=False)
    best = rl.policy.iloc[0].split(" / ")[1].split("-")[0]
    algo = {v: k for k, v in LOW_NAMES.items()}[best]
    json.dump(dict(algo=algo, name=best, val=s.to_dict("records")), open(os.path.join(cb.RES, "low_choice.json"), "w"), indent=1,
              ensure_ascii=False)
    print("chosen low algo:", algo)


def exp3_pairs():
    ch = cb.js(os.path.join(cb.RES, "low_choice.json"))
    n = LOW_NAMES[ch["algo"]]
    return [("HL*", "Rule")] + [("HL*", f"{n}-{r}") for r in cb.REWARDS]


def exp4_pairs():
    P = [("A", "Rule"), ("B", "Rule"), ("HL*", "Rule"), ("HL*", "PPO-R3"), ("HL*", "SAC-R3")]
    ch = cb.js(os.path.join(cb.RES, "exp3_best.json"))
    if ch and ("HL*", ch["low"]) not in P:
        P.append(("HL*", ch["low"]))
    return P


def stage(name):
    if name == "exp1_val":
        return exp1_val()
    if name == "exp2_val":
        return exp2_val()
    if name == "exp1":
        return show(run(jobs(EXP1, ["Main"])))
    if name == "exp2":
        return show(run(jobs(exp2_pairs(), ["Main"])))
    if name == "exp3":
        d = run(jobs(exp3_pairs(), ["Main"]))
        s = show(d)
        # 실험 4 에 넣을 보상 변형: 최종 평가가 아니라 검증 배치 기준으로 고른다
        dv = run(jobs(exp3_pairs()[1:], ["Main"], cb.VAL_SEEDS, "#val"), VAL)
        sv = cb.summarize(dv).sort_values("picks", ascending=False)
        json.dump(dict(low=sv.policy.iloc[0].split(" / ")[1], val=sv.to_dict("records")), open(os.path.join(cb.RES, "exp3_best.json"), "w"),
                  indent=1, ensure_ascii=False)
        print(sv[["policy", "picks"]].round(3).to_string(index=False))
        return s
    if name == "exp4":
        return show(run(jobs(exp4_pairs(), list(cb.COND))))
    if name == "ppo_long":
        L = [("HL*", f"PPO-R3 {x}") for x in ("0.5M", "1M", "1.5M", "2M")]
        show(run(jobs(L, ["Main"])))
        return show(run(jobs([("HL*", "PPO-R3 2M")], list(cb.COND))))
    if name == "all":
        for k in ("exp1", "exp2", "exp3", "exp4"):
            print(f"\n######## {k}", flush=True)
            stage(k)
        return
    raise ValueError(name)


if __name__ == "__main__":
    stage(sys.argv[1])
