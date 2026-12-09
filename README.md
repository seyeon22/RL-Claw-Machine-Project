# 강화학습으로 인형뽑기: 쌓인 직육면체를 30초 안에 최대한 많이 뽑기

PyBullet으로 만든 3D 인형뽑기 기계에서, 통 안에 무작위로 쌓인 직육면체 6~10개를 **30초 안에 최대한 많이** 배출구로 옮긴다.
집게의 **힘 F와 이동 속도 v**를 강화학습(SAC, PPO, Recurrent PPO)으로 학습하고, 튜닝한 규칙 기반 정책과 같은 조건에서 비교했다.
물체의 질량과 마찰계수는 알려 주지 않는다. 같은 동작이라도 물체에 따라 결과가 달라지므로, 집게와 물체가 주고받는 반응을 보고 힘과 속도를 조절해야 한다.

![scenes](experiments/1207_cuboid/figures/scenes.png)

## 팀 · 보고서

| 학번 | 이름 |
|---|---|
| 120260282 | 최세연 |

- **보고서 (PPT)**: [report/RLproject_120260282_최세연.pptx](report/RLproject_120260282_최세연.pptx) ← 프로젝트 주제, 설계, 구현 방법, 실험 결과
- **학습된 모델 다운로드**: [아래 "학습된 모델" 절](#학습된-모델-다운로드) 참고
- GitHub: https://github.com/seyeon22/RL-Claw-Machine-Project

## 설치

Python 3.10, Ubuntu 22.04에서 테스트했다. GPU는 학습할 때만 필요하다 (시각화·평가는 CPU로 충분).

```bash
git clone https://github.com/seyeon22/RL-Claw-Machine-Project.git
cd RL-Claw-Machine-Project

python3 -m venv .venv && source .venv/bin/activate   # 선택
pip install -r requirements.txt
```

학습된 모델(`models/`)이 저장소에 함께 들어 있어서, clone만 하면 따로 내려받지 않아도 아래 명령이 바로 실행된다.

### 실험 환경

보고서의 모든 학습·평가는 아래 컴퓨터 한 대에서 실행했다.

| 항목 | 사양 |
|---|---|
| OS | Ubuntu 22.04.5 LTS (Linux 6.8) |
| CPU | Intel Core i7-12700 (12코어 20스레드) |
| GPU | NVIDIA GeForce RTX 3080 (10GB), Driver 590.48, CUDA 12.8 |
| RAM | 32GB |
| Python | 3.10.12 |
| 주요 라이브러리 | PyBullet 3.2.7, PyTorch 2.10.0, Stable-Baselines3 2.9.2, sb3-contrib 2.9.2, Gymnasium 1.4.0, NumPy 2.2.6 |

## 실행 방법

한눈에 보기 (모두 저장소 루트에서 실행):

```bash
python visualize.py                          # ① 학습된 SAC Agent 를 GUI 로 보기 (학습 없이 바로)
python evaluate.py --algo rule sac --episodes 50   # ② 규칙 vs SAC 성능 비교 (50판, 수 분)
python train_sac.py                          # ③ SAC 직접 학습 (50만 스텝, RTX 3080 약 40~50분) -> runs/sac_R3_s0.zip
python visualize.py --model runs/sac_R3_s0.zip     # ④ 직접 학습한 모델 보기
```

### ① 시각화: 학습된 모델로 바로 보기

```bash
python visualize.py                  # 학습된 SAC Agent 가 직육면체를 뽑는 모습 (GUI, 학습 없이 바로 실행)
python visualize.py --algo rule      # 튜닝한 규칙
python visualize.py --algo ppo       # PPO
python visualize.py --algo rppo      # Recurrent PPO
python visualize.py --camera close   # 통·배출구 확대 화면 (기본 machine = 기계 전체 정면, diagonal = 비스듬히)
```

GUI 화면 왼쪽 위에 **알고리즘, 경과 시간 / 제한 시간(30초)과 남은 시간, 획득 개수, 집기 실패·낙하 횟수, 현재 집게 힘·속도, 누적 보상, 현재 단계**가 실시간으로 표시된다.
터미널에는 시도마다 결과가 출력되고, 판이 끝나면 최종 결과가 출력된다.

기계 외관(기둥·지붕·바닥판·레일·유리벽의 보이는 크기·색)은 `claw_controller.CabinetVisual` 에서 바꾼다. 표시 전용이라 바꿔도 시뮬레이션 결과가 비트 단위로 같다 (body 개수·순서·충돌체는 물리 설정 `CabinetConfig` 로만 정함). 보이는 프레임(x 0.25 ~ 0.75, y −0.40 ~ 0.50 m)은 실제 집게 가동 범위에 맞춘 크기이고, 유리벽 충돌체는 물리 경계(x 0.15 ~ 0.85, y −0.50 ~ 0.52 m) 그대로다. 그래서 통 밖으로 크게 튕겨 나간 물체(평가 판의 약 8%)는 보이는 프레임 밖까지 굴러갈 수 있다.

```
[판 1] 시드 10034: 직육면체 10개, 제한 시간 30초
    2.5s  시도  1: 물체 #6 -> 성공     (보상 +20, 평균 힘 8.3N)
    5.7s  시도  2: 물체 #5 -> 성공     (보상 +20, 평균 힘 8.6N)
  ...
[결과] 성공 8/10개  집기 실패 1회  낙하 1회  시도 11회  경과 30.0s  누적 보상 +145 (R3)  평균 집게 힘 8.5N
```

| 옵션 | 설명 |
|---|---|
| `--algo sac\|ppo\|rppo\|rule` | 하위 정책 (기본 `sac`) |
| `--reward R1\|R2\|R3\|R4` | Reward Ablation 모델 선택 (기본 `R3`) |
| `--train-seed 0\|1\|2` | 학습 시드가 다른 모델 |
| `--cond Heavy` 등 | 일반화 조건 (`New layout`, `Unseen shapes`, `Cubes`, `High density`, `Heavy`, `Slippery`, `Noisy+occluded`) |
| `--seed 10005 --episodes 3` | 다른 판 (시드 = 물체 크기·배치·조준 오차) |
| `--model runs/sac_R3_s0.zip` | 직접 학습한 모델 |
| `--fast` | 실시간 대기 없이 빠르게 |

### ② 평가: 보고서 결과 재현 (학습된 모델 사용, 20코어 기준 실험 2 약 10분)

```bash
python evaluate.py --algo all                     # 실험 2: 규칙, PPO, SAC, RPPO (보상 R3, 학습 시드 3개 x 300판)
python evaluate.py --exp exp3                     # 실험 3: Reward Ablation (규칙 + SAC R1~R4)
python evaluate.py --exp exp4                     # 실험 4: 일반화 8개 조건
python evaluate.py --exp ppo_long                 # 추가 실험: PPO 200만 스텝
python evaluate.py --algo rule sac --episodes 50  # 빠르게 확인 (50판)
```

출력: 정책·조건별 판당 성공 개수(평균, 95% CI), 제거율, 시도당 집기 실패율·낙하율, 판당 집기 실패·낙하·시도 수, 평균 힘, R3 리턴, 그리고 규칙 대비 차이(95% CI). `--out 파일.csv`로 판 단위 결과를 저장한다.
판마다 PyBullet 세계를 새로 만들어서 **같은 시드면 결과가 항상 같고**, 위 표의 숫자가 그대로 나온다.

### ③ 학습: 직접 학습하기

학습이 제대로 도는지만 먼저 보려면 스텝 수를 줄인다 (RTX 3080 기준 약 1분, 성능은 낮음):

```bash
python train_sac.py --steps 20000 --out runs/test_sac.zip
```

보고서와 같은 설정으로 학습:

```bash
python train_sac.py                              # SAC, 보상 R3, 시드 0, 50만 스텝 -> runs/sac_R3_s0.zip   (RTX 3080, 약 40~50분)
python train_sac.py --reward R1 --seed 1         # Reward Ablation
python train_ppo.py                              # PPO                                -> runs/ppo_R3_s0.zip   (약 25분)
python train_ppo.py --recurrent                  # Recurrent PPO (LSTM)               -> runs/rppo_R3_s0.zip  (약 65분)
python train_ppo.py --steps 2000000 --checkpoints 500000,1000000,1500000 --out runs/ppo2M_R3_s0.zip   # PPO 200만 스텝

# 학습한 모델 확인
python visualize.py --algo sac --model runs/sac_R3_s0.zip
python evaluate.py --algo sac --model runs/sac_R3_s0.zip --episodes 50
```

공통 옵션: `--reward R1|R2|R3|R4`, `--seed`, `--steps`, `--n-envs`(기본 4), `--out`, `--checkpoints`, `--device`.
보고서 모델은 시드 0, 1, 2로 학습했다. 병렬 환경의 실행 순서 때문에 같은 시드로 다시 학습해도 모델이 완전히 같지는 않다 (판당 성공 개수 기준 시드 사이 편차 0.1~0.2개 이내).

## 학습된 모델 다운로드

보고서의 모든 결과는 아래 모델로 나왔다. 모두 [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) 형식의 `.zip`이며, **압축을 풀지 않고** 그대로 `models/`에 두면 `visualize.py`, `evaluate.py`가 읽는다.
파일 이름은 `{알고리즘}_{보상}_s{학습 시드}.zip` 이다. 각 모델 약 2~5MB.

| 모델 | 용도 | 다운로드 (학습 시드 0 / 1 / 2) |
|---|---|---|
| **SAC, 보상 R3 (최종 모델)** | 실험 2·3·4 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R3_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R3_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R3_s2.zip) |
| PPO, R3 | 실험 2 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo_R3_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo_R3_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo_R3_s2.zip) |
| Recurrent PPO (LSTM), R3 | 실험 2 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/rppo_R3_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/rppo_R3_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/rppo_R3_s2.zip) |
| SAC, R1 (+20만) | 실험 3·4 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R1_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R1_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R1_s2.zip) |
| SAC, R2 | 실험 3 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R2_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R2_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R2_s2.zip) |
| SAC, R4 | 실험 3 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R4_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R4_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/sac_R4_s2.zip) |
| PPO 200만 스텝, R3 | 추가 실험 | [s0](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo2M_R3_s0.zip) / [s1](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo2M_R3_s1.zip) / [s2](https://github.com/seyeon22/RL-Claw-Machine-Project/raw/main/models/ppo2M_R3_s2.zip) |
| 상위 PPO (집기 위치 학습) | 실험 1 | [experiments/1207_cuboid/models/](experiments/1207_cuboid/models/) 의 `hl_{C,D}_s{0,1,2}.pt` (PyTorch) |

폴더 전체: [models/](models/). 직접 불러오려면:

```python
from stable_baselines3 import SAC
model = SAC.load("models/sac_R3_s0.zip")
```

## 문제 설정

### 환경

| 항목 | 설정 |
|---|---|
| 물체 | 직육면체 6~10개. 길이 5~9cm, 너비 3~5cm, 높이 2~4cm (물체마다 무작위) |
| 배치 | 16x16cm 통 위에서 **무작위 3차원 방향**으로 떨어뜨려 실제 물리로 쌓는다. 서로 기대고, 세워지고, 겹친다 |
| 질량 · 마찰 | 0.05~0.6kg, 0.25~1.0 (물체마다 무작위, **정책에는 주지 않음**) |
| 집게 | 천장 갠트리 + 4발 집게. **회전 없이 수직 하강**. 힘 1~10N, 속도 0.05~1.0m/s, 최대 가속도 12m/s², 조준 오차 0~1cm. 물체는 마찰로만 잡힌다 |
| 관측 잡음 | 위치 잡음 5mm, 지연 50ms. 다른 물체에 가려지거나 15% 확률로 측정이 빠지면 마지막으로 본 위치 |
| 시간 | **한 판 30초**, 제어 주기 0.1초. 30초가 지나거나 뽑을 물체가 없으면 끝 |

### 행동 (계층 구조)

- **상위** a^H = (물체 i, 3x3 집기 후보 j): 어느 물체의 어디를 집을지. 집게는 이 점을 조준한 뒤 수직으로 내려간다.
  최종 비교에서는 모든 알고리즘이 같은 **튜닝한 규칙**(덮이지 않고 발이 덜 막히는 높은 물체의 가운데)을 쓴다.
  Action Masking으로 이미 뽑은 물체, 덮여서 안 보이는 물체, 윗면 밖 후보는 고를 수 없다.
- **하위** a^L = (F, v) ∈ [−1, 1]²: 0.1초마다 집게 힘과 이동 속도. **RL이 학습하는 부분**이다.
  경로(APPROACH → DESCEND → CLOSE → LIFT → TRANSPORT → LOWER → RELEASE)는 상태기계가 정한다.

### 관측 (하위 정책, 41차원)

카메라·엔코더로 얻을 수 있는 값만 쓴다. 집게 위치·속도, 측정한 물체 위치(잡음·지연·가림 포함), 물체-집게 상대 위치, 명령 힘, 접촉 여부, 배출구 방향, 현재 단계, 집게 벌림, 미끄러짐, 실제 명령 속도, **목표 물체의 크기·방향**, 고른 집기 위치, 남은 시간. **질량과 마찰계수는 넣지 않는다.**
상위 관측(규칙과 상위 PPO가 사용)은 물체마다 측정 위치·크기·방향·놓인 자세·덮인 정도, 후보마다 집게 발이 이웃에 걸리는 깊이를 담는다.

### 보상

| 결과 | R3 (기본) | Ablation |
|---|---:|---|
| 배출구에 전달 성공 | **+20** | R1: 성공만 (+20) |
| 집기 실패 (들어 올리기 전에 놓침, 내려가다 막힘) | **−10** | R2: +20, −10 |
| 운반 중 낙하 (들어 올린 뒤 떨어뜨림, 배출구에서 튕겨 나감) | **−5** | R4: +20, −5, −5 |

이동·힘·시간 벌점은 없다. γ = 0.997 (0.1초 스텝, 유효 지평 ≈ 33초 ≈ 한 판). **핵심 지표는 판당 성공 개수**다.

## 알고리즘

| 정책 | 설정 |
|---|---|
| 튜닝한 규칙 | 힘 10N 고정 + 단계별 속도(빠른 운반). 튜닝 시드 400판에서 18개 조합 중 판당 성공 개수 1위 |
| PPO | SB3. n_steps 512 x 병렬 4, batch 256, epoch 10, lr 3e-4, log_std −1, 네트워크 [256, 256], 보상만 VecNormalize |
| SAC | SB3. lr 3e-4, batch 256, buffer 50만, 학습 시작 1만, 엔트로피 자동, 네트워크 [256, 256] |
| Recurrent PPO | sb3-contrib. PPO와 같은 설정 + LSTM 128 |

세 RL 알고리즘은 같은 관측, 같은 행동 범위, 같은 보상, 같은 학습 분포, **같은 상호작용량(50만 제어 스텝)**을 쓰고, 모두 처음부터 학습했다. 학습 시드는 3개(0, 1, 2)다.

## 주요 결과

평가: 학습·튜닝에 쓰지 않은 시드 10000~10299 (**300판**, 모든 정책 공통), RL은 학습 시드 3개 x 300판. 95% CI는 학습 시드와 평가 판을 함께 다시 뽑은 bootstrap이다.

### 실험 2. 운반 제어 알고리즘 비교 (보상 R3)

| 하위 정책 | 판당 성공 (95% CI) | 시도당 집기 실패 | 시도당 낙하 | 판당 시도 | 평균 힘 |
|---|---|---|---|---|---|
| 튜닝한 규칙 | 6.36 (6.22 ~ 6.49) | 20.3% | 3.6% | 8.7 | 10.0N |
| PPO | 6.11 (5.91 ~ 6.32) | 12.8% | 4.4% | 7.8 | 8.8N |
| **SAC** | **6.59** (6.43 ~ 6.75) | 13.0% | 6.4% | 8.5 | 8.6N |
| Recurrent PPO | 5.95 (5.78 ~ 6.12) | 16.3% | 4.5% | 8.0 | 8.0N |

- **SAC가 규칙보다 판당 +0.23개 (95% CI +0.09 ~ +0.38) 더 뽑는다.** 규칙보다 약하게 잡고(8.6N) 천천히 들어 올려서 집기 실패를 판당 0.65회 줄인다. 대신 운반 중 낙하는 0.24회 늘어난다.
- **PPO는 규칙보다 0.25개 적다.** 실패는 줄였지만 너무 느려서 시도 수가 적다. 200만 스텝(4배)까지 학습해도 6.07개로 나아지지 않았다.
- **Recurrent PPO(LSTM)는 PPO보다 낫지 않다** (−0.16, −0.39 ~ +0.08).

### 실험 3. Reward Ablation (SAC)

| 보상 | 판당 성공 (95% CI) | 판당 집기 실패 | 판당 낙하 | 판당 시도 |
|---|---|---|---|---|
| R1 (+20) | 6.67 (6.55 ~ 6.81) | 2.06 | 0.90 | 10.2 |
| R2 (+20, −10) | 6.59 (6.44 ~ 6.73) | 1.07 | 0.59 | 8.6 |
| R3 (+20, −10, −5) | 6.59 (6.43 ~ 6.75) | 1.11 | 0.55 | 8.5 |
| R4 (+20, −5, −5) | 6.64 (6.51 ~ 6.78) | 1.27 | 0.54 | 8.8 |

- **벌점은 실패를 절반으로 줄이지만 성공 개수는 늘리지 않는다.** 시도 자체도 줄어 상쇄된다 (모든 쌍의 성공 개수 차이가 유의하지 않음).
- 다만 처음 보는 조건(실험 4)에서는 벌점으로 학습한 SAC-R3가 SAC-R1보다 0.30~0.45개 더 뽑는다.

### 실험 4. 일반화 (추가 학습 없음, 판당 성공 개수)

| 정책 | Main | New layout | Unseen shapes | Cubes | High density | Heavy | Slippery | Noisy+occluded |
|---|---|---|---|---|---|---|---|---|
| 튜닝한 규칙 | 6.36 | 6.39 | 5.98 | 6.31 | **7.79** | 3.10 | 2.69 | 6.35 |
| PPO-R3 | 6.11 | 6.13 | 5.65 | 5.97 | 6.93 | 3.76 | 3.10 | 6.06 |
| SAC-R1 | **6.67** | **6.63** | **6.22** | 6.12 | 7.39 | 3.43 | 2.96 | **6.52** |
| SAC-R3 | 6.59 | 6.60 | 6.10 | **6.43** | 7.75 | **3.88** | **3.25** | 6.46 |

- SAC-R3는 **무겁거나(+0.78개) 미끄러운(+0.57개) 물체에서 규칙보다 크게 낫고**, 나머지 조건에서는 비슷하거나 조금 낫다.

더 자세한 분석(예비 실험, 상위 정책 학습, 학습 곡선)은 보고서([report/](report/))에 있다.

![exp2](experiments/1207_cuboid/figures/exp2.png)

## 파일 구조

| 파일 | 내용 |
|---|---|
| `claw_env.py` | 환경. `ClawEnv`(기본 물리·상태기계), **최종 환경** `CuboidClawEnv`(하위 제어: 직육면체 적재, 관측 41차원, 가림·잡음·지연, 보상), `ClawMachineEnv`(한 판 30초, 상위 관측·Action Mask), `ClawGymEnv`(학습용), `REWARDS`, `COND`, `make_env` |
| `claw_controller.py` | 천장 갠트리 + 4발 집게(`GantryClaw`), 가속도 제한(`AccelLimitedGantry`), 기계 외관(`CabinetVisual`, 표시 전용)·물리 경계(`CabinetConfig`)·배출구 생성, Panda 팔(초기 버전) |
| `baseline.py` | 규칙 기반 정책: 상위 `rule_hl`(물체·집기 위치), 하위 `low_rule_policy`(힘 10N + 단계별 속도) |
| `train_sac.py` | SAC 학습 + 학습 공통 코드 |
| `train_ppo.py` | PPO / Recurrent PPO 학습 |
| `evaluate.py` | 알고리즘 비교, 통계(평균, 95% CI, 짝지은 차이) |
| `visualize.py` | GUI 시각화 (실시간 정보 표시) |
| `models/` | 보고서에 쓴 학습된 모델: `{sac,ppo,rppo}_R3_s{0,1,2}`, `sac_{R1,R2,R4}_s*`, `ppo2M_R3_s*` (`experiments/1207_cuboid/models/low_*` 의 사본) |
| `requirements.txt` | 의존 패키지 (테스트한 버전 표기) |
| `report/` | 보고서 (PPT) |
| `assets/` | URDF (집게, 큐브, Panda 등. 일부는 수업 PyBullet 튜토리얼에서 가져옴) |
| `experiments/` | 실험 코드. **최종 실험 `experiments/1207_cuboid/`**와 이 폴더가 import 하는 `1206_adaptive`, `1206`, `1204`, `common` |

### 실험 기록 (`experiments/`)

과제를 단계적으로 바꿔 가며 실험했다. 흩어진 공, 운반 중 충격, 부분 관측, 관측 지연, 쌓인 물체, 물리 적응을 거쳐 최종 직육면체 적재 과제에 이르렀다.
GitHub에는 최종 실험 `experiments/1207_cuboid/`와, 이 폴더의 코드가 import 하는 이전 단계 폴더(`1206_adaptive` → `1206`, `1204`, `common`)의 **코드(`.py`, `.sh`)만** 올렸다.
코드가 실행할 때 읽는 설정 파일(튜닝한 규칙·고른 정책 `*.json`, `partial_obs_1126/`의 설정 두 개)과 상위 PPO 모델(`hl_*.pt`)은 함께 올렸다. 결과 CSV·로그·그림은 아래 스크립트로 다시 만든다.
`experiments/1207_cuboid/`에는 루트 코드에 없는 실험(예비 실험, 규칙 튜닝, 상위 PPO로 집기 위치 학습(실험 1), 그림 생성)의 코드도 있다.

이 폴더의 스크립트는 하위 정책 모델을 `experiments/1207_cuboid/models/low_*.zip`에서 읽는다. 루트 `models/`와 같은 파일이라 따로 올리지 않았으므로, 학습된 모델로 평가하려면 먼저 복사한다 (복사하면 `run_all.sh`가 학습 단계를 건너뛴다).

```bash
for f in models/*.zip; do cp "$f" "experiments/1207_cuboid/models/low_$(basename "$f")"; done

cd experiments/1207_cuboid
python pilot.py; python tune_rules.py      # 예비 실험, 규칙 튜닝
./run_all.sh                               # 실험 1~4 전체 (학습 + 평가). 끝난 단계는 건너뜀
python analysis.py && python make_figures.py
```

루트 코드의 최종 환경은 이 폴더의 환경(여러 실험 폴더에 걸친 7단 상속)을 한 파일로 정리한 것이다.
같은 시드에서 두 코드의 결과가 비트 단위로 같은 것을 확인했다 (8개 조건, 정책 8개, 870판 x 20개 지표).

> GitHub에는 최종 모델(`models/`)과 상위 PPO 모델(`experiments/1207_cuboid/models/hl_*.pt`)만 올렸다.
> 실험 폴더의 결과(CSV, 로그, 그림, 평가 캐시 `*.jsonl`)와 README, 초기 실험 결과(`results/`), 이전 실험의 학습 모델, 중간 체크포인트는 `.gitignore`로 제외했다. 최종 실험의 결과는 위 스크립트로 다시 만들 수 있다.
> 최종 실험과 무관한 이전 실험 폴더(`1203`, `1207`, `*_1126`, `latency_1127` 등)도 `.gitignore`로 제외했다.
