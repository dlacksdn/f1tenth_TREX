# 001 — f1tenth_TREX 구현 계획 (T-REX 보상학습 → IQL, Topic-2 IRL)

> 2026-07-08. 이 repo의 첫 문서. **자기완결적으로 작성** — 새 세션은 이 문서만으로 시작할 수 있어야 한다.
> 선행 맥락(설계·검수 체인)은 `f1tenth_IQL/_thinking/new_plan/001~006`(001 조사 → 002·004 적대검수 → 005 최종계획 → 006 상세설계+부록A)에 있다. 본 문서는 그 확정안을 **이 repo 기준의 구현 계획**으로 재기술한 것.
> 원칙: 엄밀하되 작성자가 다시 읽어도 이해되게. `_thinking`은 append-only, 명시 지시 시에만 저장.

---

## 0. 이 repo가 하는 일 (한 줄)

**과제 Topic-2 (Inverse RL)**: 사람이 설계한 보상 없이 — 기존 주행 데이터의 **결과지표 랭킹**만으로 — **T-REX 방식의 보상함수를 학습**하고, 그 보상으로 데이터를 relabel해 **기존 IQL 레시피로 정책을 학습**한다. 최종 검증은 Oschersleben 2랩 완주 + **SOCHI 맵 zero-shot 전이**(손설계-보상 정책과 정면 비교).

```
crash_data(기존) → [1]결과지표 랭킹 → [2]T-REX 보상망 → [3]relabel(사이드카) → [4]IQL → [5]게이트 → [6]SOCHI 전이 vs 대조군
```

전부 **offline**(환경 상호작용 0). 실패 시에만 offline 레버(rc 데이터 추가 → 보상 재적합) → 그래도 안 되면 online을 *최후*로 검토(사실상 안 갈 확률 높음).

## 1. 왜 T-REX인가 (3문장 요약)

① 이 과제의 입증된 명제는 "느린 데모를 **모방하지 말고 초월**"인데(offline IQL로 2랩 34.32s 달성, expert 모방 아님), 랭크 기반 보상(T-REX)은 "더 나음"의 *방향*을 학습해 최고 데모 너머로 외삽하는 유일한 계열이다 — occupancy/거리 매칭류(GAIL식 판별자, OTR 등)는 expert 분포에서 보상이 최대라 초월할 gradient가 없다.
② D-REX(BC+노이즈 롤아웃으로 랭킹 자동 생성)의 앞단은 **불필요** — 우리 데이터엔 cap5/8/10/15/20 속도 계층·완주/충돌·주행거리라는 자연 랭킹이 이미 있고, 벽 있는 레이싱에선 노이즈→return 곡선이 절벽형이라 노이즈 랭킹의 품질도 의심스럽다.
③ 따라서 "기존 데이터 랭킹 + T-REX loss" = **TROFI 패턴**(rank→relabel→offline RL)이 실행안이고, OTR은 2번 카드, D-REX 롤아웃은 비상 보강, online(AIRL)은 최후 분기다.

## 2. 기술 계약 (전부 f1tenth_IQL에서 검증된 사실 — 위반 금지)

- **obs** = concat(min-pool lidar 128, state5) = **133D**. **action** = [steer, speed] 정규화 [−1,1] 2D. 평가 env V_MAX=20.
- **데이터 정렬(DreamerV3 규약)**: npz의 `action[t]`/`reward[t]`는 obs[t]를 *만든* 행동·obs[t] *도착* 보상. 표준 transition은 `obs[:-1], action[1:], reward[1:], obs[1:], is_terminal[1:]`.
- **action 조화**: `a1' = (a1+1)(v_collect+5)/(v_common+5) − 1`, v_common=20. cap 폴더명(`cap_?(\d+)`)에서 v_collect 파싱.
- **데이터 위치(읽기 전용)**: `/home/dlacksdn/f1tenth_RL_project/runs/crash_data/` — cap5_full(31)·cap10_full(40)·cap15(371)·cap20(291)·cap15_rc(517)·cap20_rc(468)·cap8_jitter(300)·*_sub1lap 등.
- **2-venv**: 학습(torch cu124 GPU) = `f1tenth_IQL/.venv`, 평가/수집(f110_gym) = `f1tenth_RL_project/.venv`. **빌린 venv에 pip install 금지** — 새 패키지가 필요해지면 그때 `f1tenth_TREX/.venv`를 만든다(현재 예상 의존성 = torch·numpy뿐이라 불필요 전망).
- **★GPU 학습은 반드시 run_in_background**(foreground+CUDA=exit144). 정지 전 디스크 ckpt(state_N>0) 확인. ckpt 촘촘히.
- **IQL 통제 하이퍼(D4)**: γ=0.999, β=3.0, iql_τ=0.7, common_v_max=20, lidar128, 256×2, lr 3e-4, batch 256, 600k step, ckpt_freq 20000, seed 0, state 정규화 on.
- **SOCHI 맵**: `f1tenth_RL_project/**/maps/SOCHI.{yaml,png}` 실재 확인됨(2026-07-03). 기본 = plain SOCHI(OBS 변형은 보너스).

## 3. repo 구조 계획 — 스냅샷 원칙 (006 대비 변경점)

006은 f1tenth_IQL의 로더를 직접 수정할 계획이었으나, **전용 repo가 생겼으므로 스냅샷 복사로 전환**한다. f1tenth_IQL은 완료된 보고서 프로젝트라 **한 줄도 건드리지 않는다**(독립성 규약 + 그쪽 D4 ckpt가 read-only 대조군).

```
f1tenth_TREX/
├── CLAUDE.md, _thinking/{plan,raws}/          # 있음
├── vendor/
│   ├── from_iql/            # f1tenth_IQL@d470eb9 스냅샷: f1tenth_data.py, train_iql.py,
│   │                        #   eval_iql.py, eval_sweep.py, vendor/CORL 필요분. 출처 커밋 명기.
│   └── trex_ref/            # (선택) ~/ICML2019-TREX 중 참조 파일 2개만 사본(라이선스 동봉)
├── irl/
│   ├── rank_episodes.py     # [1] 결과지표·전순서·페어 생성·80/20 분할·G1 리포트
│   ├── reward_trex.py       # [2] 보상망 학습(공식 스펙 포팅)
│   ├── relabel.py           # [3] 사이드카 .npy 생성
│   └── sanity_g2.py         # G2 프로브
└── runs/                    # 모든 산출물(보상망 ckpt·사이드카·IQL run·평가 JSON) — 이 repo 안에만
    └── rewards/<tag>/<dataset>/<episode>.npy
```

- 스냅샷 파일은 헤더에 `# snapshot of f1tenth_IQL@d470eb9 <원경로>` 주석. 이 repo 안에서는 자유 수정.
- 수정 1: `f1tenth_data.py`에 `reward_dir` 옵션(지정 시 `_episode_reward()` 대신 사이드카 로드; basename 매칭, 길이 불일치=즉시 에러; **기본 None이면 기존 동작과 완전 동일**). 수정 2: `train_iql.py`에 `--reward_dir` passthrough. 그 외 불변.
- **스모크(하위호환)**: 스냅샷 로더가 reward_dir=None으로 D2(cap10_full) 로드 시 f1tenth_IQL 원본과 transition 수·보상 통계가 일치하는지 확인 후 시작.

## 4. [1] 랭킹 — Topic-2 정합이 생명

**랭킹 기준에 손설계 dense 보상(progress+collision 합산 return)을 쓰지 않는다.** 쓰면 학습 보상이 손설계 보상의 증류가 되어 "사람 설계 reward 없이"가 무너진다. **관측 가능한 결과지표만** 사용(T-REX의 전제 = 궤적 수준 서수 감독만 허용):

- 에피소드 지표: `laps`(=`log_reward_lap>0` 이벤트 *횟수* — 보상값이 아니라 카운트), `crashed`(=`is_terminal.any()`), `dist`(=Σ|state[:,0]×20|×0.02s — 스폰 위치에 견고), `avg_v`(=dist/시간).
- **전순서(사전등록)**: ① laps 내림차순 → ② 비충돌 > 충돌 → ③ 완주군은 랩타임 오름차순 / 충돌군은 dist 내림차순. avg_v는 타이브레이크. → "충돌한 cap20이 완주한 cap10 위로 못 감"이 구조적으로 보장.
- **페어 샘플링**: 랭크 차이가 명확한 쌍만(계층이 다르거나 dist 차 ≥ 27.5m = 트랙 10%). 근소 쌍 제외(라벨 노이즈 방지).
- **G1 게이트**: 폴더별 층화 80/20 분할, 학습 후 보상망의 세그먼트-합이 held-out 쌍 순서를 **≥80%** 맞추면 통과. 1회 조정(세그먼트 길이/페어 기준) 후 재실패 시 → 비상 보강 = D-REX 노이즈 롤아웃(rc 스폰, `collect_crash_data.py --start-jitter` 재사용).
- 정직한 한계(보고서에도 기재): "멀리+무사고+빠름=좋음"이라는 서수 기준은 사람이 정한 약한 감독이다. 단 궤적당 ~1비트 수준이고 per-step dense 보상은 전부 학습된다 — T-REX 계열의 표준 정당화.

## 5. [2] T-REX 보상망 — 공식 스펙 포팅 (분석 완료, 재분석 불요)

공식 repo(`~/ICML2019-TREX`, clone됨)에서 추출 완료한 스펙. `mujoco/preference_learning.py`의 Model이 기준, loss 구현 참조는 PyTorch인 `atari/LearnAtariReward.py`:

| 항목 | 값 (공식 코드 확인) |
|---|---|
| 네트워크 | MLP 2×256 → scalar (`num_layers=2, embedding_dims=256`) — 프로젝트 관용과 동일 |
| 입력 | **obs 133D only** (state-only; `include_action=False` 관례 — 행동라벨 오염 회피) |
| 손실 | 세그먼트 보상합 v_A, v_B → logits [v_A,v_B] → softmax CE (= Bradley-Terry) |
| **라벨플립 노이즈** | **0.1** (학습 쌍 라벨을 확률 10%로 뒤집음 — 과신 방지; 검증 배치엔 미적용) |
| **weight L2** | **0.01** (명시적 제곱합 페널티) |
| **출력 억제** | Σ\|r̂\|에 **L1** 페널티 (Atari판 방식; 계수 기본값은 M2에서 코드 확인) |
| 학습 | Adam 3e-4(관용), batch 64쌍, ~10k iter, held-out 쌍 정확도로 early stop |

- 세그먼트 길이 L=50 스텝(1.0s) 기본, G1 부진 시 {25,100} ablation. 세그먼트는 에피소드 내 균일 샘플, 쌍 라벨은 에피소드 랭크 상속.
- M2 중 타깃 확인 2건(계획 변경 없음): 공식 세그먼트 샘플링의 세부(가변 길이 split 처리), L1 계수 기본값.
- **후처리**: 전체 데이터셋에서 r̂ z-score → 손설계 progress 보상의 per-step std에 맞춰 재스케일(γ=0.999·β=3.0 스케일 궁합). terminals(충돌=True 흡수) 불변 — 충돌 페널티를 손으로 더하지 않는다(전부 학습 보상 몫; 실패하면 G2가 잡음).

## 6. [3] relabel — 사이드카 (원본 npz 불변)

- `runs/rewards/<tag>/<dataset>/<episode>.npy` — 원본과 같은 길이 T, 규약 유지(`r̂[0]=0` 더미, `r̂[t]=r̂_net(obs[t])` = obs[t] 도착 보상 → 로더의 기존 `[1:]` 슬라이싱 그대로 적용). `<tag>` 예: `trex_v1`. + `meta.json`(보상망 ckpt 해시·스케일 통계·생성일).
- **G2 게이트(sanity)**: P1(경성) — 완주 에피소드 세그먼트 평균 r̂ **>** 충돌 직전 100스텝 윈도 평균 r̂ (전 폴더 성립). P2(기록) — 안전 구간에서 r̂↔전진속도 양의 상관. P3(spurious) — pose(x,y) 성분의 permutation importance가 지배적이지 않을 것.

## 7. [4]~[5] IQL 학습·평가 (통제 실험)

- **데이터 믹스 = D4 그대로**(cap10_full+cap15+cap20+cap15_rc+cap20_rc, ~1.02M transitions). **바뀌는 것은 보상뿐** → f1tenth_IQL의 기존 D4 결과(2랩 ~34.3s)가 그대로 손설계-보상 대조군(추가 계산 0).
- 실행: `train_iql.py --datasets ... --reward_dir runs/rewards/trex_v1 --out_dir runs/iql_trex_v1 ...`(D4 하이퍼). run_in_background 필수.
- **G3 게이트**: `eval_sweep.py` 30-ckpt 스윕(seed 0) → 완주 ckpt에 seed 0~3. 판정(사전등록): ① 2랩 완주 ckpt 존재 ② 최견고 seed ≥2/4 ③ (참고) 시간 vs 34.3s.
- **G3 실패 시(개입-소거, 순서 고정)**: ① rc 레버 먼저 — `*_rc_sub1lap`·`cap8_jitter` 추가(디스크에 있음, 수집 0) → 재relabel→재학습. 해소되면 coverage gap이었던 것. ② 잔존 시 보상 재적합(랭킹 기준·세그먼트·스케일 조정). ③ 둘 다 소진 시에만 online 검토.

## 8. [6] SOCHI 전이 — 대조군 정면 비교 (최종 산출)

- **실험군**: 본 repo의 학습보상 IQL 최견고 ckpt. **대조군**: f1tenth_IQL의 기존 D4 손설계 ckpt(read-only 참조, 재학습 0).
- 양쪽을 SOCHI에서 zero-shot 폐루프 평가(seed 0~3). `eval_iql.py`의 map 인자 지원 여부 확인, 없으면 스냅샷 사본에 소폭 추가.
- **판정지표(계층화, 사전등록)**: 1순위 = 2랩 완주율. 완주 0 동률 시 2순위 = 충돌 전 최장 주행거리(§4의 dist 계측과 동일식) 평균. 기록용 = 랩 이벤트 수·충돌까지 시간.
- **승리조건**: 학습보상 정책 ≥ 손설계 정책. **정당성 분리**: Topic-2 충족(행정)은 결과 무관 성립; "기술적 우위" 주장은 이 비교를 통과했을 때만.

## 9. 마일스톤·시간 (실측 기반: IQL 600k=83분, 평가 스윕 ~0.5–1h)

| 단계 | 작업 | 게이트 | 예상 |
|---|---|---|---|
| M0 | 스냅샷 복사(+출처 주석) + reward_dir 옵션 + 하위호환 스모크 | 스모크 | 구현 반나절 |
| M1 | rank_episodes: 지표·전순서·페어·분할 | (G1은 M2 후 판정) | 구현 2~3h, 실행 분 |
| M2 | reward_trex 학습 + relabel + sanity | **G1 ≥80% + G2-P1** | 구현 반나절, GPU ~0.5h |
| M3 | IQL 600k (trex_v1) | — | GPU ~1.4h |
| M4 | eval_sweep + seed 견고성 | **G3** | ~0.5–1h |
| M5 | SOCHI 전이 비교(대조군=기존 ckpt) | 승리조건 | ~0.5h + eval map 지원 확인 |

계산시간 합계 최선 ~4h(하룻밤 안), 지배 비용 = 구현(M0~M2 ≈ 1.5일). OTR(2번 카드)은 G3 실패/아슬 시에만 착수.

## 10. 사전등록(사후 변경 금지) 및 규약

- **사전등록**: G1 80% / G2-P1 경성 / G3 ①②③ / SOCHI 판정 계층·승리조건 / 랭킹 전순서(§4) / 세그먼트 L=50 / 공식 스펙 하이퍼(§5). 조정 시 "조정했음"을 결과와 함께 기록(체리피킹 방지).
- **규약**: `_thinking` append-only·명시 지시 시 저장. **push·pull은 사용자 지시 시만**(문서+commit은 분기마다 자율). 로그·모델·데이터 폐기 금지. 산출물 덮어쓰기 금지(tag 증분). f1tenth_IQL·f1tenth_RL_project·Dreamer는 **읽기 전용**(수정 금지). GPU 학습 run_in_background.
- repo: github.com/dlacksdn/f1tenth_TREX (main). 데이터·대조군 원천: f1tenth_RL_project(데이터·sim·맵), f1tenth_IQL@d470eb9(코드 스냅샷·D4 ckpt).

## 11. 착수 순서 (다음 지시 대기)

M0부터: ① 스냅샷 복사 ② reward_dir 구현 ③ 스모크 → 보고 후 M1.
