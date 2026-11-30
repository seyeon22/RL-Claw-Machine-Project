"""불완전 관측 실험의 공통 과제 설정 (학습/평가 모두 이 값을 쓴다)."""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
if EXP not in sys.path:
    sys.path.insert(0, EXP)

from common.runner import BASE_TASK  # noqa: E402

A_MAX = json.load(open(os.path.join(EXP, "exp2_accel_limit_1126", "chosen_accel.json")))["max_accel"]   # 12 m/s^2

# 기본 과제 (공, 충격 10~25, 위치 오차 0~3cm, 6~10개) + 힘 가변(1~10N, λF=0.5) + 가속도 제한 + 센서 모델
PO_TASK = dict(BASE_TASK, env="po", grip_force=None, max_accel=A_MAX, obs_noise=0.005, obs_delay=0.05)


def po_env(**over) -> dict:
    """평가용 환경 설정. 예) po_env(obs_mode='partial', history=4)"""
    kw = dict(PO_TASK)
    kw.update(over)
    return kw
