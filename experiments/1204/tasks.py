"""1204 공통 설정.  시드: 학습 0~4 / 튜닝·설계 200~ / 최종 평가 10000~"""
import json
import os

from pile_env import EXP, LEVELS, PileEnv  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
PO = os.path.join(EXP, "partial_obs_1126")
from common.runner import model_env_kwargs  # noqa: E402

OLD_SAC = os.path.join(PO, "models", "history_s0.zip")      # 이전 실험의 운반 SAC (최근 4프레임, 흩어진 공으로 학습)
RULE = json.load(open(os.path.join(PO, "chosen_rule.json")))
OFFSET = 0.01      # 조준 오차 0~1cm (이전 과제는 0~3cm 였지만 3cm 는 공 반지름보다 커서 쌓인 더미에서는 옆 공을 집게 된다)


def low_kwargs(**over):
    kw = model_env_kwargs(OLD_SAC)
    kw["grasp_offset"] = OFFSET
    kw.update(over)
    return kw


_f = os.path.join(HERE, "low_rule.json")                     # 적재 환경에 맞게 튜닝한 운반 규칙 (calib/tune_low.py)
LOW = {"rule6N": {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]},
       "rule": dict(json.load(open(_f))["spec"]) if os.path.exists(_f) else {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"]},
       "old_sac": {"kind": "sac", "path": OLD_SAC}}


def make_env(level="hard", low="rule", low_over=None, **kw):
    spec = LOW[low] if isinstance(low, str) else low
    return PileEnv(spec, low_kwargs(**(low_over or {})), layout=LEVELS[level] if isinstance(level, str) else level, **kw)
