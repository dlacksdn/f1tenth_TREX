# 009 — trex_v2 재적합 작업지시서 (새 세션 인수인계)

> 2026-07-10 작성. 이 문서는 **아직 하지 않은 작업의 설계·사전등록**이다 — 새 세션이
> 이 문서(+ 인수인계 프롬프트)만 보고 바로 착수할 수 있게 쓴다. 결과는 010에 기록할 것.

---

## 0. 왜 하나 (배경 요약 — 상세는 003 §4·§6, 004 §4)

- v1 보상망은 "완주>충돌"은 배웠지만 **"빠른완주>느린완주"를 못 배웠다**
  (valid 완주쌍 정확도 8~32% = 체계적 역전. 원인: 랜덤 추첨에서 완주쌍이 draw의 ~0.2%).
- 그 결과 Oschersleben 정책이 54.74s에 머묾(손설계 대조군 34.32s). 단 일부 seed에서
  39.1s(540k)·44.0s(480k) 완주 존재 → **빠른 주행 능력은 있는데 보상이 견고하게 안 밀어줌**.
- 반대급부: 그 보수성이 SOCHI zero-shot 승리(120.9m vs 2.2m)의 비결이었다.
  → v2는 속도를 얻는 대신 전이 견고성을 잃을 수 있음. **둘 다 측정해서 비교**해야 한다.

## 1. 처방(구현 완료 — 이 커밋에 포함)

`irl/reward_trex.py --comp_pair_frac F`: 배치 64쌍 중 `round(64·F)`쌍을 **train 완주-완주
명확쌍 풀에서 강제 추첨**(나머지는 기존 rejection 그대로). F=0(기본)이면 v1과 100% 동일 경로.
시작 로그에 `[v2] 완주쌍 오버샘플링 ON: ...풀 N개`가 찍히는지 반드시 확인(no-op 방지).

## 2. 사전등록 (결과 보기 전 고정 — 이 문서가 커밋으로 박제됨)

- **comp_pair_frac = 0.2** (64쌍 중 ~13쌍). 근거: 0.2%→20%로 완주쌍 수업을 100배 증폭하되
  tier/dist 수업(나머지 80%)을 과반 이상 유지. 이 값에서 실패 시 1회 조정(0.1 또는 0.3) 허용, 기록.
- **v2 보상망 합격 기준**: ① G1 유지(valid 전체 명확쌍 acc ≥ 0.80) **AND**
  ② comp-comp acc > 0.5 (v1의 8~32% 역전을 정방향으로 — 최소한 동전보다 낫게).
  ①② 충족 시에만 relabel→IQL로 진행. G2(P1·P4 경성)도 v1과 동일 기준 재판정.
- **v1 대비 채택 판단 재료(둘 다 측정, 채택 자체는 사용자 보고 후 결정)**:
  (a) Oschersleben: 스윕 30-ckpt + 완주 ckpt seed 0~3 — 최견고 ckpt의 best2lap vs v1 54.74s
  (b) SOCHI zero-shot: 최견고 ckpt seed 0~3 dist 평균 vs v1 120.9m (트레이드오프 정량화)
- **불변 조건**: 랭킹 v1a·분할·seed·세그먼트 L=50·lr 1e-4·L2 0.01·라벨플립 0.1·IQL D4 하이퍼
  전부 v1과 동일 — **바뀌는 것은 comp_pair_frac 하나**(통제 실험).

## 3. 절차 (전부 새 태그 — v1 산출물 절대 덮어쓰기 금지)

```bash
cd /home/dlacksdn/f1tenth_TREX
# ① 보상망 v2 (~10분, GPU → run_in_background 필수)
/home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/reward_trex.py --device cuda \
  --comp_pair_frac 0.2 --out_dir runs/reward_net/trex_v2
#   → 로그에서 "[v2] 완주쌍 오버샘플링 ON" 확인 + result.json의 g1_pass·comp-comp acc 확인

# ② relabel v2 (D4 5폴더, ~1분, GPU bg)
/home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/relabel.py --device cuda \
  --reward_ckpt runs/reward_net/trex_v2/best.pt \
  --obs_norm runs/reward_net/trex_v2/obs_norm.npz \
  --out_dir runs/rewards/trex_v2

# ③ G2 재판정 (CPU foreground 가능)
/home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/sanity_g2.py \
  --rewards_dir runs/rewards/trex_v2 \
  --reward_ckpt runs/reward_net/trex_v2/best.pt \
  --obs_norm runs/reward_net/trex_v2/obs_norm.npz

# ④ IQL v2 (~83분, GPU bg) — D4 커맨드에서 reward_dir/out_dir만 v2로
/home/dlacksdn/f1tenth_IQL/.venv/bin/python vendor/from_iql/train_iql.py \
  --datasets cap10_full cap15 cap20 cap15_rc cap20_rc --collision_penalty -50 \
  --reward_dir /home/dlacksdn/f1tenth_TREX/runs/rewards/trex_v2 \
  --out_dir /home/dlacksdn/f1tenth_TREX/runs/iql_trex_v2 \
  --discount 0.999 --beta 3.0 --iql_tau 0.7 --common_v_max 20 --lidar_n 128 \
  --hidden_dim 256 --n_hidden 2 --normalize 1 \
  --max_timesteps 600000 --batch_size 256 --seed 0 --ckpt_freq 20000 --device cuda

# ⑤ Oschersleben 평가 (RL venv, CPU bg): 스윕 → 완주 ckpt에 seed 0~3
/home/dlacksdn/f1tenth_RL_project/.venv/bin/python vendor/from_iql/eval_sweep.py \
  --run_dir runs/iql_trex_v2 --task f1tenth_Oschersleben --episodes 1 --device cpu
#   seed: vendor/from_iql/eval_iql.py --ckpt ... --seed {0..3} --episodes 1 (v1 때와 동일 요령)

# ⑥ SOCHI zero-shot 트레이드오프 (최견고 v2 ckpt, seed 0~3)
#   eval_iql --task f1tenth_SOCHI --seed {0..3} --out runs/sochi_transfer/trexv2_seed{s}.json
```

## 4. 비교 기준표 (v1 실측 — 010에서 이 표를 채워라)

| 지표 | v1 | v2 (기입) |
|---|---|---|
| G1 valid acc | 0.8383 (best@5600) | |
| comp-comp acc | 0.08~0.32 (역전) | 목표 >0.5 |
| G2 P1 / P4 | 0.3465>0.3363 / 974.5>870.7 | |
| Oschersleben 스윕 완주 | 9/30, best 54.74s@360k | |
| 최견고 seed | 360k = 4/4 (54.7~55.7s) | |
| **SOCHI zero-shot dist 평균(seed0~3)** | **120.9m** (89~160) | ★트레이드오프 핵심 |

## 5. 함정 주의 (이 세션에서 실제로 겪은 것들)

- ★GPU 실행은 전부 run_in_background (foreground+CUDA=exit144).
- 로그 tee 경로의 폴더를 먼저 만들 것(1차 relabel 때 tee가 exit 1 만든 전례 — 작업은 성공했었음).
- 스윕 결과의 "[G3] vs cap10" 문구는 옛 IQL 게이트 하드코딩 — 우리 판정과 무관, result 숫자만 쓸 것.
- sanity_g2·relabel의 기본 인자들은 trex_v1 경로를 가리킴 — **v2 인자 명시 필수**(위 명령 그대로).
- SOCHI 평가는 eval_iql/eval_sweep에 이미 --task f1tenth_SOCHI 지원(sochi_patch 자동 주입).

## 6. 이 작업의 범위 밖 (건드리지 말 것)

- P3 산출물(runs/demos_sochi, runs/rewards/trex_v1_sochi*, runs/iql_trex_v1_sochi*) — 완결 상태.
- 부트스트랩 4회전(SOCHI 완주율 견고화) — 별도 카드, 사용자 지시 대기.
- 랭킹 재생성 금지(v1a 그대로 사용 — 통제 조건).
