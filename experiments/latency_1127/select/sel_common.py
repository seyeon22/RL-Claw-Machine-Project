"""실험 3 공통: 상위 환경 설정 (하위 정책 = partial_obs_1126 의 SAC-Grasp 시드 0 / 규칙 + servo)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lat_task import PO_MODELS  # noqa: E402
from common.runner import model_env_kwargs  # noqa: E402

RULE = json.load(open(os.path.join(os.path.dirname(PO_MODELS), "chosen_rule.json")))
GRASP = os.path.join(PO_MODELS, "grasp_s0.zip")


def low_kwargs():
    kw = model_env_kwargs(GRASP)
    kw.pop("env", None)
    kw.pop("num_objects", None)
    return kw


LOW = {"sac_grasp": {"kind": "sac", "path": GRASP},
       "rule_servo": {"kind": "po_rule", "F": RULE["F"], "speeds": RULE["speeds"], "servo": True}}
