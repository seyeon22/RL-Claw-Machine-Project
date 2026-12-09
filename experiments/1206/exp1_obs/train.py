"""실험 1 학습: 상위(물체 선택) A2C 를 관측 모드만 바꿔 학습한다.  python train.py <clean|geometry|full|partial> <시드>
알고리즘·설정·학습량(집기 시도 2만 번)·보상·하위 운반 규칙·학습 시드별 배치는 1204 의 a2c_n1 과 같다.
partial 은 1204 의 models/a2c_n1_s*.pt 를 그대로 쓴다 (같은 설정이므로 다시 학습하지 않음)."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import c1206 as C  # noqa: E402

if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    C.tasks.make_env = C.make_env          # rl.Envs 가 tasks.make_env 로 환경을 만든다
    C.rl.F_OBJ = C.F_OF[mode]
    C.rl.train("a2c", os.path.join(HERE, "models", f"a2c_{mode}_s{seed}"), seed, int(os.environ.get("STEPS", 20_000)),
               dict(level="mixed", obs=mode), dict(C.A2C_HP), every=5000)
