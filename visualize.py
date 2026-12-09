from __future__ import annotations

import argparse
import os
import sys
import time

from baseline import rule_hl
from claw_env import CLOSE_CAMERA, COND, DIAGONAL_CAMERA, GANTRY_CAMERA, REWARDS, make_env
from evaluate import NAMES, load_low_policy, model_path

CAMERAS = {"machine": GANTRY_CAMERA,             # (거리, yaw, pitch, 목표점): 기계 전체를 정면에서 (상태 표시는 왼쪽 위 빈 곳)
           "close": CLOSE_CAMERA,                 # 통과 배출구 확대 (정면 위)
           "diagonal": DIAGONAL_CAMERA}           # 기계 전체를 비스듬히


def main():
    ap = argparse.ArgumentParser(description="학습된 Agent 의 인형뽑기를 GUI 로 보기")
    ap.add_argument("--algo", default="sac", choices=["sac", "ppo", "rppo", "rule"], help="하위 정책 (기본: 최종 SAC)")
    ap.add_argument("--reward", default="R3", choices=list(REWARDS), help="모델의 학습 보상 (기본 R3)")
    ap.add_argument("--train-seed", type=int, default=0, help="모델의 학습 시드 (models/<algo>_<reward>_s<시드>.zip)")
    ap.add_argument("--model", default=None, help="모델 파일을 직접 지정")
    ap.add_argument("--cond", default="Main", choices=list(COND), help="환경 조건 (기본 Main = 학습 분포)")
    ap.add_argument("--seed", type=int, default=10034, help="판 시드 (평가 시드 10000~10299 중 하나, 기본 10034: 물체 10개)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--fast", action="store_true", help="실시간 대기 없이 실행")
    ap.add_argument("--camera", default="machine", choices=list(CAMERAS), help="화면 구도 (기본 machine = 기계 전체 정면, close = 확대, diagonal = 비스듬히)")
    args = ap.parse_args()

    if args.algo == "rule":
        spec, label = dict(algo="rule"), "Tuned rule (F 10N, fast carry)"
    else:
        path = args.model or model_path(args.algo, args.reward, args.train_seed)
        if not os.path.exists(path):
            sys.exit(f"모델이 없습니다: {path}")
        spec = dict(algo=args.algo, path=path)
        label = f"{NAMES[args.algo]} ({os.path.basename(path)})"
    print(f"정책: 상위 = 튜닝한 규칙 (물체 선택), 하위 = {label}   조건: {args.cond}")
    env = make_env(args.cond, low_policy=load_low_policy(spec), render_mode="human", realtime=not args.fast)
    e = env.low
    e.hud_title = f"Algorithm: {label}" + ("" if args.cond == "Main" else f"   [{args.cond}]")
    e.pb.resetDebugVisualizerCamera(*CAMERAS[args.camera])
    hl = rule_hl()

    for k in range(args.episodes):
        seed = args.seed + k
        o, done = env.reset(seed), False
        e.draw_hud()
        print(f"\n[판 {k + 1}] 시드 {seed}: 직육면체 {e.n_obj}개, 제한 시간 {env.budget:.0f}초")
        while not done:
            a = hl(o, env)
            o, r, done, ev = env.step(a)
            res = "성공" if ev["succ"] else "집기 실패" if ev["miss"] else "낙하" if ev["air"] else "시간 종료"
            print(f"  {env.t():5.1f}s  시도 {len(env.log):2d}: 물체 #{ev['k']} -> {res:6s} (보상 {r:+.0f}, 평균 힘 {ev['F']:.1f}N)")
        e.draw_hud(done=True)
        print(f"[결과] 성공 {int(e.acquired.sum())}/{e.n_obj}개  집기 실패 {e.n_miss}회  낙하 {e.n_air + e.n_bounce}회  "
              f"시도 {len(env.log)}회  경과 {min(env.t(), env.budget):.1f}s  누적 보상 {e.episode_return():+.0f} ({e.reward})  "
              f"평균 집게 힘 {e.stats['force_sum'] / max(e.stats['grip_time'], 1e-9):.1f}N")
        if k + 1 < args.episodes:
            time.sleep(1.5)

    if sys.stdin.isatty():
        input("\nEnter 를 누르면 창을 닫습니다...")
    else:
        time.sleep(3)
    env.close()


if __name__ == "__main__":
    main()
