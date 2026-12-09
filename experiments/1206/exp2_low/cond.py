"""실험 2 공통: 평가 환경 8개와 운반 정책 후보."""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import c1206 as C  # noqa: E402
from pile_env import LEVELS  # noqa: E402

M0 = LEVELS["mixed"]
COND = {   # Heavy / Slippery / Strong shock / Combined 는 1204 실험 6 과 같은 설정
    "Easy": dict(level="easy"), "Medium": dict(level="medium"), "Hard": dict(level="hard"), "Mixed": dict(level="mixed"),
    "Heavy": dict(level=dict(M0, mass=(0.6, 1.0))), "Slippery": dict(level=dict(M0, friction=(0.12, 0.25))),
    "Strong shock": dict(level="mixed", low_over=dict(push_accel=[25.0, 50.0], push_prob=1.0)),
    "Combined": dict(level=dict(M0, pit=(0.09, 0.24), shapes=("sphere", "cube", "box", "cyl"), mass=(0.3, 0.8), friction=(0.2, 0.6)),
                     n_objects=[10, 12], low_over=dict(obs_delay=0.2, push_accel=[15.0, 35.0])),
}

RULE = C.tasks.RULE
SP0 = RULE["speeds"]


def fixed(F, speeds=SP0, react=None):
    return dict(kind="po_rule", F=float(F), speeds=speeds, **({"react": react} if react else {}))


# 1204 calib/tune_low.py 의 후보 28개 (Tuned rule = 이 중 mixed 튜닝 시드 1위 = 기본 속도 F8)
SP = {"기존": SP0, "하강 느리게": dict(SP0, v_descend=0.4), "들기 느리게": dict(SP0, lift_v0=0.2, lift_v1=0.5),
      "둘 다 느리게": dict(SP0, v_descend=0.4, lift_v0=0.2, lift_v1=0.5)}
POOL = {}
for (n, s), F, re in itertools.product(SP.items(), (4.0, 6.0, 8.0, 10.0), (0, 1)):
    if re and F == 10:
        continue
    POOL[f"{n} F{F:.0f}{' 반응' if re else ''}"] = fixed(F, s, RULE["react"] if re else None)

# 적응형 규칙 후보: 운반 중 측정된 미끄러짐이 thresh 를 넘으면 hold 초 동안 힘 +dF, 속도 v_slow (hold 3초 = 사실상 끝까지 유지)
ADAPT = {f"F{F} +{dF} th{th} hold{h}": fixed(F, SP0, dict(thresh=th, v_slow=0.4, dF=float(dF), hold=h))
         for F, dF, th, h in itertools.product((6, 8), (2, 4), (0.02, 0.04), (0.3, 3.0))}

LOW_RULE = json.load(open(os.path.join(C.B4, "low_rule.json")))["spec"]


def sac(path):
    return dict(kind="sac", path=path)


def cfg(cond, low):
    c = dict(COND[cond])
    c["low"] = low
    return c


def chosen(name):
    f = os.path.join(HERE, "results", name)
    return json.load(open(f)) if os.path.exists(f) else None
