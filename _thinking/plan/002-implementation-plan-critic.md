# 002 — 001 구현계획 적대검수 (표적 검수: 전사 충실도 · 신규 결정 · 공식 스펙 재검증)

> 2026-07-08. 검수 대상 = [[001-implementation-plan]] (이 repo의 기준 문서, 미검수 상태).
> 모체(f1tenth_IQL/_thinking/new_plan/005·006+부록A)는 두 차례 적대검수를 통과했으므로 재검수 최소화.
> 화력 집중: (A) 전사 충실도 (B) 001 신규 결정 (C) 공식 T-REX 스펙 코드 대조 + 사후결정(P1·옵션A·P3) 반영안.
> 규약: 코드 실행·수정 없음(읽기 전용 대조만). append-only. 한글.

---

## 0. 한줄총평 + 판정

**한줄총평**: 001의 뼈대(모체 전사·게이트 수치·데이터 계약)는 대체로 정확하지만, **§5 "공식 스펙" 표에 코드와 어긋나는 오기 2건**(early stop은 공식 코드에서 주석 처리되어 비활성, L1 출력억제는 공식 기본 계수 0.0으로 비활성)이 있고, **M5 SOCHI 평가는 "소폭 추가"가 아니라 인프라 부재**(맵 등록 dict 하드코딩 + SOCHI centerline csv 미존재 + 시작 포즈 미실측)이며, **사후결정(P1 빠른 데모 수집)이 001 본문의 "전부 offline·상호작용 0" 선언과 정면 모순**인 채 미반영이다.

**판정: [수정후착수]** — 아래 §5의 P0 항목(스펙 표 정정, 사후결정 부록, 사이드카 누락파일 처리 명문화)을 반영한 뒤 M0 착수. M5(SOCHI)는 별도 선행 마일스톤(M5-pre) 신설 없이는 일정표가 성립하지 않는다.

---

## 1. 검증 방법

전부 읽기 전용 대조. 실행·학습·수집 없음.

| 검증 축 | 근거 소스 (직접 읽음) |
|---|---|
| (C) 공식 스펙 | `~/ICML2019-TREX/mujoco/preference_learning.py` (818줄 전체), `~/ICML2019-TREX/atari/LearnAtariReward.py` (384줄 전체) |
| (A) 모체 전사 | `f1tenth_IQL/_thinking/new_plan/005-irl-plan-final.md`, `006-irl-detailed-design.md`(부록 A 포함) |
| 데이터 계약 | `f1tenth_IQL/f1tenth_data.py`, `train_iql.py`, `eval_iql.py`(1~103행) |
| 실디스크 | `f1tenth_RL_project/runs/crash_data/` 폴더별 파일 수(`ls | wc -l`), `*_sub1lap` 심링크 여부(`ls -la`), `f1tenth_IQL/runs/*/config.json` 전수, `git log`/`git status`(f1tenth_IQL) |
| SOCHI 실행가능성 | `f1tenth_RL_project/vendor/dreamerv3-torch/dreamer.py`(make_env), `envs/f1tenth.py`, `dreamer_f1tenth/envs/f1tenth_env.py`(TRACK_CONFIGS), `f1tenth_RL_project/maps/` 목록 |

---

## 2. 결함 목록

각 항목: **[심각도 / 신뢰도]** → 인용 → 반박(근거) → 수정안.

### 치명

#### 결함 1. M5 SOCHI 평가 — "소폭 추가"가 아니라 인프라 부재 [치명 / 높음]

- **인용(001 §8)**: "`eval_iql.py`의 map 인자 지원 여부 확인, 없으면 스냅샷 사본에 소폭 추가" / (§9 M5) "~0.5h + eval map 지원 확인".
- **반박(코드 실측)**:
  1. `eval_iql.py:96-97` — task는 `choices=["f1tenth_map_easy3", "f1tenth_Oschersleben"]`로 **하드코딩**. SOCHI 없음.
  2. 더 깊은 문제: task→맵 해석은 eval_iql.py가 아니라 **읽기 전용인 RL_project** 쪽 `dreamer_f1tenth/envs/f1tenth_env.py:62-79`의 `TRACK_CONFIGS` dict에 있고, 항목당 `map_path`·`default_pose`(실측 on-track 포즈)·`L_track`(실측 트랙길이)·`R_lap`·**`centerline_csv`** 5개 필드가 필요하다. **SOCHI 항목이 없다.**
  3. `f1tenth_RL_project/maps/`에는 `Oschersleben_centerline.csv`·`map_easy3_centerline.csv` 둘뿐 — **SOCHI centerline csv가 존재하지 않는다.** 그런데 랩 판정 자체가 "centerline arclength wrap 기반(f110 lap_count 미사용)"(f1tenth_env.py:11)이므로, centerline 없이는 **001 §8의 1순위 판정지표(2랩 완주율)와 기록지표(랩 이벤트 수)를 계측할 수 없다.**
  4. `default_pose`는 map_easy3 사례처럼 "트랙 밖 포즈 → reset 실패"(f1tenth_env.py:65-67 주석) 문제가 있어 **실측이 필요한 값**이다. SOCHI는 미실측.
  5. 참고: 모체 부록 A4는 "SOCHI yaml의 스폰 포즈·센터라인 웨이포인트 유무도 함께 확인"이라 **경고했는데 001이 이 문장을 누락**했다(전사 누락이기도 함). 그리고 지금 확인 결과 실제로 없다.
- **수정안**:
  - **M5-pre 마일스톤 신설**(반나절~1일 추정): ① RL_project의 `scripts/extract_centerline.py`(존재 확인)로 SOCHI centerline 생성 — 산출물은 읽기 전용 규약상 RL_project/maps가 아니라 **f1tenth_TREX/runs/(또는 assets/) 에 저장**. ② SOCHI on-track 시작 포즈 실측(맵 png/yaml 기반 max-clearance 지점). ③ TREX repo의 eval 래퍼에서 `TRACK_CONFIGS["SOCHI"] = {...}`를 **런타임 주입**(import 후 dict 추가 — RL_project 파일 무수정으로 가능, monkey-patch임을 주석 명기) + 스냅샷 eval_iql.py의 choices에 task 추가. ④ 스모크: SOCHI에서 아무 정책이나 1 에피소드 reset·step·랩 계측 확인.
  - M5 예상시간을 "~0.5h"에서 "M5-pre 반나절~1일 + 평가 0.5h"로 정정. **P3(SOCHI 수집)도 이 인프라에 전적으로 의존**하므로 M5-pre가 선결.

### 중대

#### 결함 2. §5 표 — "공식 코드 확인" 라벨 아래 오기 2건 + lr 표기 혼동 [중대 / 높음]

- **인용(001 §5 표)**: "학습 | Adam 3e-4(관용), batch 64쌍, ~10k iter, **held-out 쌍 정확도로 early stop**" / "출력 억제 | **Σ|r̂|에 L1** 페널티 (Atari판 방식…)". 표 제목 열 = "값 (공식 코드 확인)".
- **반박(코드 실측, §3 표 참조)**:
  1. **early stop은 공식 코드에서 비활성이다.** `mujoco/preference_learning.py:210-213`의 early termination 블록은 **통째로 주석 처리**돼 있고, held-out 정확도는 debug 모드에서 100 iter마다 출력만 된다(:198-208). "공식 코드 확인" 열에 넣을 수 없는 값 — 우리가 *추가하는* 설계다(추가 자체는 타당).
  2. **L1 출력억제의 공식 기본 계수 = 0.0.** `atari/LearnAtariReward.py:331`에서 `l1_reg=0.0` — loss 식(:234)에 항은 있으나 **기본 비활성**. "출력 억제: Σ|r̂|에 L1 (Atari판 방식)"을 공식 스펙처럼 제시하면 안 된다. (001이 M2로 미룬 확인 사항인데, 확인 결과가 "그 항목은 사실상 없다"이므로 표 자체를 고쳐야 함.)
  3. lr: 공식 mujoco는 **Adam 1e-4 하드코딩**(:138), Atari는 5e-5(:328). 001의 "3e-4(관용)"은 프로젝트 관용임이 표기돼 있으나, 표 제목("공식 코드 확인") 아래 놓여 공식값처럼 읽힌다. 3e-4는 공식의 3배 — 보상망 학습 불안정 시 첫 용의자.
- **수정안**: §5 표를 **[공식 코드 값] / [우리 선택(이탈 사유)]** 두 열로 분리 재작성. early stop·3e-4는 "우리 선택" 열로, L1 항은 "공식 구조상 존재하나 기본 0.0 — 우리는 사용 여부·계수를 사전등록으로 결정(권장: 0으로 시작, 출력 폭주 시 1e-2~1e-3 시도)"으로. §10 사전등록의 "공식 스펙 하이퍼(§5)" 문구도 이 분리에 맞춰 갱신.

#### 결함 3. 006 §3의 "로더와 동일한 min-pool·정규화 경로 사용(train/reward 정합)" 누락 + 보상망 입력 정규화 미설계 [중대 / 높음]

- **인용(001 §5)**: "입력 | obs 133D only (state-only; include_action=False 관례…)" — 전처리 언급 없음.
- **반박**: 006 §3은 "로더와 **동일한** min-pool·정규화 경로 사용(train/reward 정합)"을 명시했는데 001이 이 문장을 떨어뜨렸다. 이건 장식이 아니라 load-bearing이다: raw 133D는 lidar(미터, 0~30 스케일)와 state5(정규화됨)가 섞인 혼합 스케일이라 MLP에 정규화 없이 넣으면 lidar가 지배하고, 무엇보다 **보상망 학습 시 전처리와 relabel 시 전처리가 다르면 r̂가 무의미**해진다. 참고로 IQL 쪽 z-score는 학습 시점에 D4 믹스로 계산되는 별도 통계(train_iql.py:137-151)이므로 그대로 재사용할 수도 없다(시점 순서상 relabel이 먼저).
- **수정안**: §5에 명문화 — "보상망 입력 = `build_obs()`(min-pool 128 + state5) 출력에 **보상망 전용 z-score**(랭킹 풀 전체로 1회 계산, 보상망 ckpt와 함께 `obs_norm.npz`로 저장) 적용. **relabel.py는 반드시 이 저장된 통계를 로드해 동일 적용**(재계산 금지)."

#### 결함 4. 보상 후처리 z-score의 mean-0 강제 — 조기충돌 인센티브 리스크 + 기준 std 정의 모호 [중대 / 중간]

- **인용(001 §5)**: "전체 데이터셋에서 r̂ z-score → 손설계 progress 보상의 per-step std에 맞춰 재스케일(γ=0.999·β=3.0 스케일 궁합). terminals 불변 — 충돌 페널티를 손으로 더하지 않는다."
- **반박**(006 §3의 전사는 정확 — 그러나 이 신규 결정 자체가 미검수였고 구멍이 있다):
  1. **부호 문제**: 손설계 progress 보상은 비음수(전진량 clip[0,0.5], f1tenth_env.py의 PROGRESS_CAP)라 "살아서 달리면 +"가 구조적으로 보장된다. 반면 z-score는 **mean=0을 강제** → 데이터의 절반 가까운 스텝이 r̂<0. 충돌 terminal은 흡수(이후 return 0)이므로, **평균 이하 구간을 길게 지나야 하는 경로에서는 '일찍 부딪혀 0으로 끝내기'가 '음수 보상 누적'보다 큰 value를 가질 수 있다.** γ=0.999(사실상 무할인)라 이 효과는 희석되지 않는다. std만 맞추고 mean을 버린 근거가 001·006 어디에도 없다.
  2. **기준 std의 정의 모호**: "손설계 progress 보상의 std"가 (i) `log_reward_progress` 성분만인지 (ii) D4 실제 학습 보상(= prog+coll+lap+rev+div, **collision_penalty=−50 적용** — d4_iql_stitch_rc/config.json 실측)인지 불명. (ii)면 −50/+100 스파이크가 std를 부풀려 r̂ 스케일이 계통적으로 커진다.
  3. z-score 모수를 어느 풀에서 재는지도 미지정(랭킹 풀엔 P1 빠른 데모가 들어오는데 relabel 대상은 D4).
- **수정안**: 사전등록에 다음을 명시 — "① z-score/재스케일 통계는 **D4 믹스(relabel 대상) 위의 r̂**로 계산. ② 기준은 `log_reward_progress` **성분만**의 per-step (mean, std)이며, r̂를 **mean·std 둘 다** 이 값에 affine 매칭(0-mean 금지). ③ G2에 P4 프로브 추가: 완주 에피소드의 후처리 r̂ 합이 같은 길이의 '즉시충돌' 대안(짧은 에피소드 합)보다 클 것(생존 가치 확인)." — mean까지 맞추면 progress 보상과 마찬가지로 "달리는 것 자체가 +"가 되어 조기충돌 인센티브가 구조적으로 사라진다.

#### 결함 5. D4 재현 스펙에서 collision_penalty=−50 누락 [중대 / 높음]

- **인용(001 §2)**: "IQL 통제 하이퍼(D4): γ=0.999, β=3.0, iql_τ=0.7, common_v_max=20, lidar128, 256×2, lr 3e-4, batch 256, 600k step, ckpt_freq 20000, seed 0, state 정규화 on."
- **반박**: D4 실제 run(`f1tenth_IQL/runs/d4_iql_stitch_rc/config.json`)은 **`collision_penalty: -50.0`** — 코드 기본값(−10, train_iql.py:83-84)과 다른 **비기본 인자**인데 001 목록에 없다. reward_dir 경로에서는 이 인자가 무시되므로 trex run 자체엔 영향 없지만, ① M0 스모크에서 "원본과 보상 통계 일치"를 보려면 원본 쪽 인자를 알아야 하고 ② 대조군(D4)이 무엇인지의 정의이며 ③ 결함 4의 "손설계 보상 std" 산정 시 혼동 원인이 된다. 나머지 항목은 전부 config.json과 일치(600k·ckpt_freq 20000·seed 0·normalize 1·n_transitions 1,023,760 ≈ "~1.02M" ✓).
- **수정안**: §2 D4 하이퍼 목록에 `collision_penalty=−50(lap_bonus=None, +100 원본)` 추가, "단 reward_dir 경로에서는 무시됨" 병기.

#### 결함 6. 랭킹 풀(어떤 폴더를 랭킹에 넣는가) 미정의 + 006 §12 열린항목(cap5_full) 누락 [중대 / 높음]

- **인용(001 §4)**: 지표·전순서·페어·게이트는 상세하나 **랭킹 대상 폴더 목록이 없다.**
- **반박**: 006 §12는 "cap5_full(31ep 완주)을 랭킹 하위 계층으로 포함할지 — 포함 기본, M1에서 확인"을 열린 항목으로 남겼는데 001이 통째로 누락. 랭킹 풀 정의는 G1 분할·페어 수·완주군 속도 스펙트럼을 전부 결정하는 입력이며, P1(빠른 데모) 반영 시 더욱 그렇다. 현재 001만 읽고 구현하면 구현자가 임의로 정하게 된다.
- **수정안**: §4에 명시 — "랭킹 풀 = D4 5개 폴더 + cap5_full(완주 하위층, 기본 포함) [+ P1 빠른 데모 폴더]. cap10, cap5, cap8_probe 등 보조 폴더는 제외(사유: 소수·중복 성격). 변경 시 기록."

#### 결함 7. 사후결정(P1·옵션A·P3) 미반영 — 본문과 정면 모순 [중대 / 높음(모순 자체는 확실)]

- **인용(001 §0)**: "전부 **offline**(환경 상호작용 0). 실패 시에만 offline 레버…" / (§1 ②) "D-REX의 앞단은 불필요 — 우리 데이터엔 자연 랭킹이 이미 있고…".
- **반박**: 사용자 승인으로 확정된 P1(빠른 Dreamer 16.6s 완주 30~50ep **선제 수집**)은 §0의 "상호작용 0" 선언 및 §1 ②의 논거("있는 랭킹으로 충분")와 모순된다. 실제로 현재 랭킹 최상층은 느린 cap10 완주뿐이라 "빠른 완주 ≻ 느린 완주" 쌍이 0개 — 보상망이 "빠름"의 방향을 완주군 안에서 학습할 근거가 없다는 P1의 동기는 타당하고, 그렇다면 §1 ②의 서술이 수정돼야 한다. 반영안은 §4에 상술.
- **수정안**: 본문 무수정(append-only) + **부록(001-A 또는 003 문서)으로 §4의 반영안을 명문화**하고, §0·§1·§9와의 모순을 부록이 명시적으로 오버라이드한다고 선언.

### 경미

#### 결함 8. 사이드카 누락 파일 처리 미정의 (조용한 fallback = 실험 오염) [경미(방치 시 치명) / 높음]

- **인용(001 §3 수정1)**: "basename 매칭, 길이 불일치=즉시 에러; 기본 None이면 기존 동작과 완전 동일."
- **반박**: **사이드카 파일이 없는 에피소드**의 처리가 미정의다. 조용히 `_episode_reward()`로 fallback하면 손설계 보상이 섞여 들어가 실험 전체가 오염되는데, 에러 없이 학습이 돌므로 발견도 안 된다. 또한 `*_sub1lap` 폴더는 실측 결과 **원본과 동일 basename의 심링크**(예: cap15_rc_sub1lap/x.npz → cap15_rc/x.npz)라, 사이드카를 `<dataset>` 하위폴더로 키면 레버 ① 발동 시 sub1lap 폴더들을 **별도로 재relabel**해야 매칭된다(001 §7에 "재relabel"은 있으나 이 이유가 명시 안 됨).
- **수정안**: "reward_dir 지정 시 사이드카 없는 npz = **즉시 에러**(fallback 금지)"를 §3 수정1에 추가. relabel.py 스펙에 "대상 = 명시된 데이터셋 폴더 목록 단위로 생성(심링크 폴더도 독립 폴더로 취급)" 명기.

#### 결함 9. M0 스모크 판정 약화: 006 "해시 비교" → 001 "transition 수·보상 통계" [경미 / 높음]

- **반박**: 통계(개수·평균)는 성분 누락·정렬 오프바이원을 놓칠 수 있다. 006이 명시한 해시 비교가 옳다.
- **수정안**: "동일 인자(collision_penalty=−50 포함)로 원본/스냅샷 로더를 각각 실행, 5개 배열 전부 `np.array_equal`(또는 sha256) 일치"로 복원.

#### 결함 10. G2-P3 절반 누락 [경미 / 높음]

- 006 §5 P3 = "EPIC-lite(r̂ vs progress-proxy 거리) **+** pose permutation importance"인데 001 §6 P3는 후자만. 전자 복원(둘 다 기록용이므로 부담 없음).

#### 결함 11. "collision_penalty/lap_bonus 무시 docstring·로그 명시" 누락 [경미 / 높음]

- 006 §5의 명시 요구가 001 §3에서 빠짐. reward_dir 지정 시 두 인자가 무시됨을 docstring+실행 로그로 알리도록 복원(결함 5·8과 같은 뿌리의 오용 방지).

#### 결함 12. 스냅샷 출처의 미묘한 구멍: 부록 A가 uncommitted [경미 / 높음]

- **실측**: f1tenth_IQL HEAD = d470eb9(001의 명기와 일치, 코드 파일 클린 ✓)이나, `git status`상 **006 문서가 modified** — 즉 001이 모체로 삼는 **부록 A(T-REX 확정·SOCHI 변경)는 어떤 커밋에도 없다.** 작업트리가 유실되면 001의 근거 체인이 끊긴다.
- **수정안**: M0에서 006(부록 A 포함 현재본)의 **사본을 `vendor/from_iql/docs/`에 동봉**(읽기는 허용 범위, TREX 쪽 저장이므로 읽기 전용 규약 무위반). 사용자에게 f1tenth_IQL 쪽 커밋을 별도 권고.

#### 결함 13. 세그먼트 L=50 미달/미만 에피소드 처리 미정의 [경미 / 중간]

- 공식 mujoco 코드는 `np.random.randint(len−steps)`(preference_learning.py:363-364)라 **T≤steps면 예외로 죽는다**. rc 스폰 충돌 에피소드는 T<50(1초 미만 생존)일 수 있다(실측은 안 함 — M1에서 길이 분포 확인 필요). G2-P1의 "충돌 직전 100스텝 윈도"도 T<100이면 미정의.
- **수정안**: "T≤L 에피소드는 전체를 한 세그먼트로 사용(공식 NoSteps 변형 :423-433과 동일 처리), G2-P1 윈도는 min(100, T)"를 사전등록에 추가.

#### 결함 14. 공식 프로토콜의 앙상블(num_models=3) 이탈 미표기 [경미 / 높음]

- 공식 mujoco는 보상망 **3개 앙상블이 기본**(preference_learning.py:715, train :618-640)이고 RL 시 앙상블 보상을 쓴다. 001은 단일망 계획이면서 이탈 표기가 없다. 단일망은 타당한 간소화지만(§5 표 분리 시) "공식=3 앙상블, 우리=단일(사유: 계산 절약, G1로 품질 게이트)"로 명기. G1 재실패 시 앙상블이 싼 보강 카드이기도 하다.

#### (참고) 문제없음이 확인된 것들

- action 조화 공식: 001 §2 = `(a1+1)(v_collect+5)/(v_common+5)−1` ✓ 코드( f1tenth_data.py:51-55, V_MIN=−5) 및 regex `cap_?(\d+)`(:45) 일치. sub1lap 폴더명도 이 regex에 매칭됨 ✓.
- 정렬 규약 `obs[:-1], action[1:], reward[1:], obs[1:], is_terminal[1:]` ✓ (:133-137).
- 사이드카 규약 r̂[0]=0 더미 + `[1:]` 슬라이싱 정합 ✓.
- 에피소드 수: cap5_full 31 / cap10_full 40 / cap15 371 / cap20 291 / cap15_rc 517 / cap20_rc 468 / cap8_jitter 300 — 전부 디스크 실측 일치 ✓. D4 transitions 1,023,760 ✓.
- 게이트 수치: G1 80% / G2-P1 경성 / G3 ①②③ / SOCHI 계층 판정(A3) 전부 모체와 일치, 내부 모순 없음 ✓. 대조군 기록 34.32s(~34.3s)도 체인 문서로 확증 ✓.
- G3 "30-ckpt 스윕" = 600k/20k ✓ (d4 run에 sweep JSON 실존).
- 평가 env V_MAX=20 ✓ (envs/f1tenth.py V_MAX). trex_ref 라이선스 동봉 가능(공식 repo에 LICENSE 실존) ✓.
- 페어 마진 필터(계층 상이 or dist≥27.5m)는 공식에 없는 우리 설계지만 라벨노이즈 감소 목적이 타당 — 단 §5 표 분리 시 "우리 설계" 쪽에 둘 것.

---

## 3. (C) 공식 스펙 재검증 표

M = `mujoco/preference_learning.py`, A = `atari/LearnAtariReward.py`. 판정: ✅확인 / ⚠️부분 / ❌반박.

| 001 §5 항목 | 판정 | 코드 근거(줄번호) |
|---|---|---|
| MLP 2×256 → scalar | ✅ | M:88 `num_layers=2, embedding_dims=256`, M:100-106(fc 구성), M:111-115(ReLU→scalar) |
| 입력 obs-only(include_action=False) | ✅ | M:88-90(in_dims 분기), M:723(`--include_action` store_true → 기본 False) |
| BT loss: 세그먼트 보상합 → logits → softmax CE | ✅ | M:117-127 (`v_x=Σr̂`, `logits=stack`, `sparse_softmax_cross_entropy`) |
| 라벨플립 노이즈 0.1 (검증 배치 미적용) | ✅ | M:149(`noise_level=0.1`), M:181-182(binomial flip), M:187(train `add_noise=True`), M:200(valid `add_noise=False`), M:717(기본 0.1) |
| weight L2 0.01 | ✅ (단 **w만**, bias 제외) | M:129-133(`Σ fc.w²`), M:149·716(`l2_reg=0.01`) |
| Σ\|r̂\|에 L1 (Atari판) | ⚠️ **구조는 존재, 공식 기본 계수 0.0=비활성** | A:180-193(`sum_abs_rewards`), A:234(`loss = CE + l1_reg*abs_rewards`), **A:331 `l1_reg=0.0`** |
| batch 64쌍 | ✅ (mujoco) | M:88·149. 참고: Atari는 쌍당 1 gradient step(A:219-236, 배치 없음) |
| ~10k iter | ✅ (mujoco) | M:149(`iter=10000`). Atari는 5 epoch(A:330) × 6000쌍 |
| held-out 쌍 정확도로 early stop | ❌ **공식 코드에서 주석 처리(비활성)** | M:210-213(early termination 블록 전체 주석), M:198-208(valid_acc는 debug 출력 전용) |
| Adam 3e-4 ("관용" 표기) | ⚠️ 관용 표기는 있으나 **공식은 1e-4 하드코딩** | M:138(`AdamOptimizer(1e-4)`), Atari는 5e-5(A:328) |
| (001 미언급) 앙상블 | — | M:715(`num_models=3` 기본), M:618-640(3개 학습·저장) — 001은 단일망, 이탈 미표기(결함 14) |

### "M2 중 확인" 미룬 2건 — 지금 확인한 결과

**① 세그먼트 샘플링 세부**:
- **mujoco 기본(GTTrajLevelDataset)**: 서로 다른 두 에피소드를 `np.random.choice(…, 2, replace=False)`로 뽑고(M:358), 각 에피소드 안에서 **시작점 균일 랜덤**·**고정 길이 steps** 슬라이스(M:363-364), 라벨은 **에피소드 랭크에서 상속**(M:369-374). **랭크 차 마진 필터 없음**(아무 쌍이나). → 001 §5의 "균일 샘플 + 에피소드 랭크 상속"은 이 변형과 일치 ✅.
- **가변 길이 처리**: `GTTrajLevelNoStepsDataset`가 담당 — 에피소드가 max_steps보다 짧으면 **에피소드 전체를 세그먼트로 사용**(M:423-433). → 결함 13의 fallback 처방 근거.
- **Atari 변형은 다름(참고)**: 길이 자체가 랜덤(rand_length ∈ [50, min(최단데모,100)), A:139) + **progress prior** — 더 나은 데모의 스니펫을 더 못한 데모의 스니펫보다 **뒤 시점에서** 뽑도록 강제(A:140-147) + `[::2]` 프레임 스킵(A:148-149). progress prior는 "한 에피소드 안에서 뒤로 갈수록 낫다"는 전진형 게임 가정 — **주회(loop) 레이싱에는 성립하지 않으므로 001이 이를 채택하지 않은 것(mujoco식 균일)은 옳다.** 다만 이 선택을 문서에 한 줄 명기 권장.

**② L1 계수 기본값**: **0.0** (A:331). 즉 "출력 억제"는 공식 릴리스 코드의 기본 동작이 아니다. mujoco판에는 L1 항 자체가 없다(전 파일 확인). → 결함 2의 수정안대로 표에서 재분류.

**보너스 확인**: 공식 mujoco의 train/valid 분할은 **페어 단위 80/20**(M:161-163)이라 같은 에피소드가 양쪽에 새는 구조. 001의 **에피소드 층화 분할이 더 엄격**하다(개선 방향의 이탈 — 문제 아님, 표 분리 시 명기).

---

## 4. 사후결정(P1 · 옵션A · P3) 반영안 — 부록에 넣을 내용

001 작성 후 대화에서 확정됐으나 001에 없다(결함 7). append-only 규약상 001 본문 수정 대신 **부록 문서(003 또는 001-A)** 로 다음을 명문화해야 한다:

1. **P1 — 빠른 완주 데모 수집(30~50ep, Dreamer 16.6s 정책)**:
   - **동기(001의 갭)**: 현 랭킹 완주층 = cap10 완주(2랩 ~56s)뿐 → "빠른 완주 ≻ 느린 완주" 학습쌍이 0개. 보상망은 "완주 ≻ 충돌"만 배우고 완주군 내부의 "빠름" 방향을 못 배운다.
   - **§0·§1 오버라이드 명시**: "전부 offline·상호작용 0"은 "**보상학습용 데모 1회 수집을 예외로 허용**(정책학습은 여전히 상호작용 0)"으로, §1 ②의 "자연 랭킹으로 충분"은 "완주층 상단 보강 필요가 확인됨"으로 정정.
   - **필수 구현 세부(현재 전부 미정 — 부록에서 확정할 것)**: ⓐ 수집 스크립트·정책 ckpt 경로(RL_project venv 사용). ⓑ **저장 위치 — RL_project/runs/crash_data는 읽기 전용이므로 f1tenth_TREX/runs/demos/ 등 TREX 쪽**(로더/랭킹 코드는 data_root 인자로 다중 루트 지원 필요 — 신규 코드라 부담 없음). ⓒ **폴더명은 `capN` 규약 필수** — `dataset_vmax()`(f1tenth_data.py:45-48)가 `cap_?(\d+)` 미매칭 시 ValueError. Dreamer는 v_max=20 frame이므로 예: `cap20_dreamer_fast`. ⓓ npz 키 스키마가 crash_data와 동일한지(특히 `log_reward_lap`·`is_first`·`state`) 수집 후 스모크.
   - **랭킹·게이트 반영**: 랭킹 풀에 추가(전순서 규칙은 무수정 — ①laps ③랩타임이 자동으로 최상층 배치), G1 층화 분할에 새 폴더 포함, G2-P1 "전 폴더 성립"에 포함.
   - **정직성 각주(보고서용)**: 빠른 데모의 생산자는 손설계 보상으로 학습된 Dreamer다. 랭킹 감독은 여전히 결과지표(랩·시간)뿐이므로 Topic-2 위반이 아니고, 공식 T-REX도 GT-보상 PPO 체크포인트를 데모 소스로 쓴다(preference_learning.py:595-598) — 같은 위상. 단 이 사실은 보고서에 명시.
2. **옵션A — 통제 유지**: 빠른 데모는 **랭킹·보상학습에만** 사용, IQL relabel 믹스는 **D4 그대로**. → 001 §7("바뀌는 것은 보상뿐")과 정합 ✓. 결함 4의 수정안과 결합해 "후처리 통계는 D4 위에서 계산"을 함께 명시(빠른 데모가 통계를 오염시키지 않도록).
3. **P3 — SOCHI 충돌 데이터 수집 → L2 보상 전이(선택 확장)**: 006 §8의 L2와 동일 위상. **M5-pre(결함 1) 인프라에 전적으로 의존**하므로 순서는 M5-pre → M5 → (선택) P3. 저장 위치는 P1과 동일하게 TREX 쪽. SOCHI에서의 수집 정책(rc 스폰? 어떤 정책?)은 미정 — 착수 시 별도 결정 기록.

---

## 5. 수정 목록 (우선순위)

**P0 — 착수 전 문서 반영 (M0 시작 조건)**
1. §5 스펙 표를 [공식 코드 값]/[우리 선택] 2열로 분리, early stop·L1·lr 재분류 (결함 2, §3 표 근거).
2. 사후결정 부록(§4의 내용) 작성 — P1 수집 세부(저장 위치·폴더명 capN·다중 data_root)·옵션A·P3 순서 (결함 7).
3. reward_dir 인터페이스에 "사이드카 없는 npz = 즉시 에러(fallback 금지)" + sub1lap 별도 relabel 사유 명기 (결함 8).
4. 보상 후처리를 "progress 성분의 mean·std 모두 affine 매칭(D4 위에서 계산)"으로 교체 + G2-P4 생존가치 프로브 추가 (결함 4).
5. 보상망 입력 전처리(전용 z-score, 저장·재사용) 명문화 (결함 3).

**P1 — M0~M2 중 반영**
6. §2에 collision_penalty=−50 추가 (결함 5).
7. 랭킹 풀 명시(D4 5폴더+cap5_full+P1 데모) (결함 6).
8. M0 스모크를 배열 완전일치(해시)로 복원 (결함 9).
9. T≤L 에피소드 fallback·G2-P1 윈도 min(100,T) 사전등록 (결함 13).
10. 006+부록A 사본을 vendor/from_iql/docs/에 동봉, IQL repo 커밋은 사용자에게 권고 (결함 12).
11. G2-P3 EPIC-lite 복원, collision_penalty 무시 로그 명시, 앙상블 이탈 명기 (결함 10·11·14).

**P2 — M5 이전까지**
12. **M5-pre 신설**: SOCHI centerline 생성(extract_centerline.py, TREX 쪽 저장) + 시작 포즈 실측 + TRACK_CONFIGS 런타임 주입 + 1-에피소드 스모크. M5 시간 추정 정정 (결함 1).

---

## 6. 검수 한계

1. **코드 실행 0** — 규약상 npz를 열어보지 않았다. 따라서 ⓐ rc 충돌 에피소드의 길이 분포(T<50 실재 여부, 결함 13) ⓑ `log_reward_progress`의 실제 per-step 통계 ⓒ P1 수집 시 npz 스키마 동일성은 **미검증 추정**이며 M1에서 실측해야 한다.
2. 공식 T-REX **논문**과 코드의 괴리는 확인하지 않았다(지시가 코드 대조였음). 논문 본문이 L1이나 early stop을 서술할 가능성은 남는다 — 다만 001이 "공식 코드 확인"을 주장했으므로 코드 기준 판정이 정당하다.
3. `eval_sweep.py`·`vendor/CORL/iql.py` 내부는 정독하지 않았다(존재·산출물 형식만 확인). 스냅샷 시 import 경로 문제가 추가로 나올 수 있으나 M0 스모크가 잡을 것이다.
4. 모체(005·006)가 이미 통과한 논증(T-REX 선택 논리, 개입-소거법, 게이트 설계 철학)은 지시대로 재검수하지 않았다 — 001 §1의 3문장 요약이 모체와 어긋나지 않는 것만 확인.
5. SOCHI default_pose 실측 난이도(반나절 추정)는 map_easy3 전례(f1tenth_env.py:65-67 주석) 기반 추정치로, 실제는 더 걸릴 수 있다.
