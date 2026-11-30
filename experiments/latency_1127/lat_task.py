"""관측 지연 실험의 공통 과제 설정. partial_obs_1126 의 과제와 같고 환경만 LatencyClawEnv 로 바꾼다."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
for p in (EXP, os.path.join(EXP, "partial_obs_1126")):
    if p not in sys.path:
        sys.path.insert(0, p)

from po_task import PO_TASK  # noqa: E402
import common.exp_env  # noqa: E402,F401  (프로젝트 루트를 sys.path 에 추가)

PO_MODELS = os.path.join(EXP, "partial_obs_1126", "models")
LAT_TASK = dict(PO_TASK, env="latency")      # 잡음 5mm, 기본 지연 50ms, 가속도 제한 12, 힘 1~10N


def lat_env(**over) -> dict:
    kw = dict(LAT_TASK)
    kw.update(over)
    return kw
