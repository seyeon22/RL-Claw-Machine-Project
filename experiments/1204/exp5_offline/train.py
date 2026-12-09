"""실험 5 학습:  python train.py <데이터> <방법> <시드> [이름표] [json 설정]     (환경 상호작용 없음)"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402
from rl import Data, offline  # noqa: E402

torch.set_num_threads(1)
data, algo, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else ""
f = os.path.join(HERE, "chosen_hp.json")
hp = json.loads(sys.argv[5]) if len(sys.argv) > 5 else (json.load(open(f)).get(algo, {}) if os.path.exists(f) else {})
out = os.path.join(HERE, "tune" if tag else "models", f"{data}_{algo}{tag}_s{seed}.pt")
os.makedirs(os.path.dirname(out), exist_ok=True)
if not os.path.exists(out):
    torch.save(offline(algo, Data.load(os.path.join(HERE, "data", data + ".npz")), seed, **hp).state_dict(), out)
