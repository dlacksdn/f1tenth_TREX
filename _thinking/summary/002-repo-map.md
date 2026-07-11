# summary/002 — 이 repo의 모든 폴더·파일은 왜 존재하는가

> 2026-07-11 작성. f1tenth_TREX의 폴더/파일 전수 지도. 처음 보는 사람이
> "이건 뭐지?"라는 질문 없이 repo를 돌아다닐 수 있게 하는 것이 목적이다.
> 용어가 낯설면 [[001-trex-journey]] §1(용어사전)을 먼저 보라.

---

## 0. 큰 그림 — 이 repo는 4단계 공장이다

이 프로젝트는 "사람이 보상 수식을 짜지 않고, 주행 기록의 **순위**만으로 보상을 학습해
자율주행 정책을 만든다"는 실험이다. 공장 라인은 4단계이고, 폴더가 라인 순서대로 대응된다:

```
[재료]   주행 기록 npz  (RL_project crash_data + runs/demos*)
   ↓  irl/rank_episodes.py   "누가 더 잘 달렸나 줄 세우기"
[1단계]  runs/ranking/        ← 에피소드 순위표
   ↓  irl/reward_trex.py     "순위를 맞추도록 채점기(보상망) 학습"  ...G1 게이트
[2단계]  runs/reward_net/     ← 학습된 채점기 (best.pt)
   ↓  irl/relabel.py         "채점기로 모든 주행 기록에 점수 다시 매기기"
[3단계]  runs/rewards/        ← 사이드카 점수 파일들 (.npy)        ...G2 게이트 (irl/sanity_g2.py)
   ↓  vendor/from_iql/train_iql.py  "그 점수로 offline RL(IQL) 학습"
[4단계]  runs/iql_trex_*/     ← 주행 정책 (checkpoint_*.pt)
   ↓  vendor/from_iql/eval_sweep.py·eval_iql.py  "실제로 달리게 해서 채점" ...G3 게이트
[결과]   runs/sochi_transfer/ ← 다른 트랙(SOCHI) 전이 성적표
```

즉: **irl/ = 공장 설비(1~3단계), vendor/ = 빌려온 설비(4단계), scripts/ = 보조 도구,
runs/ = 각 단계의 산출물 창고, assets/ = 트랙 지도 데이터, _thinking/ = 작업 일지.**

## 1. 최상위 항목 한눈에

| 항목 | 왜 존재하나 |
|---|---|
| `CLAUDE.md` | 협업 규칙: _thinking append-only, 로그·모델 폐기 금지, 타 프로젝트 독립성, 촘촘한 ckpt 저장 |
| `.gitignore` | `runs/`(대용량 산출물)·`*.pt`·`*.npz` 등을 git에서 제외 — **git에는 코드·문서만 올라간다** |
| `irl/` | T-REX 파이프라인 핵심 코드 (랭킹→보상망→relabel→G2) |
| `scripts/` | 데이터 수집·관전·분석 보조 도구 |
| `vendor/` | f1tenth_IQL repo의 스냅샷 사본 ("원본은 읽기 전용" 규약의 실현 수단) |
| `assets/` | SOCHI 트랙 센터라인 (다른 곳에 없어서 직접 추출한 지도 데이터) |
| `runs/` | 모든 학습·수집·평가 산출물 창고 (git 미추적, 태그 증분·덮어쓰기 금지) |
| `_thinking/` | 계획·구현·요약 문서 아카이브 (append-only) |

## 2. irl/ — 공장 설비 1~3단계 (이 프로젝트의 오리지널 코드)

| 파일 | 왜 존재하나 |
|---|---|
| `rank_episodes.py` | **[1단계] 줄 세우기.** 손설계 보상을 일절 안 쓰고 결과지표(완주 랩수·충돌 여부·거리·랩타임)만으로 에피소드 전순서 랭킹을 만든다. 손보상으로 줄 세우면 "보상 증류"가 돼 과제 의미가 없어지므로 이 파일이 Topic-2 정합성의 심장. 산출 = `runs/ranking/<tag>/episodes.jsonl` + `summary.json` |
| `reward_trex.py` | **[2단계] 채점기 학습.** 두 주행 조각(세그먼트 L=50스텝) 중 "누가 상위 랭크 출신인가"를 맞추는 Bradley-Terry 학습(T-REX 원논문 방식). `--comp_pair_frac`이 v2 실험의 유일한 스위치(완주쌍 오버샘플 비율). G1 게이트(순위 맞추기 정확도 ≥0.80) 자체 판정. 산출 = `runs/reward_net/<tag>/best.pt`, `obs_norm.npz`, `result.json` |
| `relabel.py` | **[3단계] 점수 다시 매기기.** 학습된 채점기로 모든 주행 기록의 매 스텝에 점수 r̂을 부여해 "사이드카" 파일로 저장(원본 npz는 불변). 점수 스케일을 손설계 progress 보상의 평균·표준편차에 맞추는 후처리 포함(스케일이 어긋나면 IQL 하이퍼가 안 맞음). 산출 = `runs/rewards/<tag>/<dataset>/*.npy` + `meta.json` |
| `sanity_g2.py` | **G2 게이트(상식 검사).** 채점기가 상식적인지 4개 항목 검사: P1(경성, 완주 순간점수 > 충돌직전 순간점수), P4(경성, 완주 총점 > 충돌 총점), P2·P3(기록용: 속도 상관, 특징 중요도). 산출 = `runs/rewards/<tag>/sanity_g2.json` |
| `common.py` | **명확쌍 규칙의 단일 진실(SSOT).** "이 두 에피소드는 우열이 명확하다"는 규칙(거리차 ≥27.5m 또는 완주끼리 랩타임차 ≥5s)을 한 곳에 두어 랭킹 통계와 보상 학습이 절대 어긋나지 않게 한다. obs 캐시 경로도 여기 |

## 3. scripts/ — 보조 도구 (수집·관전·분석)

| 파일 | 왜 존재하나 |
|---|---|
| `collect_sochi_rc.py` | P3(SOCHI 적응)용 데이터 수집기 1호. Dreamer 정책을 SOCHI 센터라인 위 랜덤 지점에 스폰시켜 주행 기록을 모은다 (rc = random-centerline) |
| `collect_sochi_rc_iql.py` | 수집기 2호. 1호(Dreamer)의 조각이 너무 짧아서(중앙값 5초) 대신 **더 오래 살아남는 IQL 정책**으로 수집하도록 만든 것. `--s_ranges`로 취약 코너 집중 수집 가능 — P3 부트스트랩 반복의 도구 |
| `eval_dreamer_sochi.py` | 3자 비교(M5)에서 Dreamer의 SOCHI zero-shot 성적을 재는 전용 평가기 (Dreamer는 인터페이스가 달라 eval_iql을 못 씀) |
| `extract_centerline.py` | 맵 이미지(PNG)에서 센터라인 CSV를 뽑는 도구. SOCHI는 centerline 파일이 어디에도 없어서 직접 만들어야 했다 → `assets/maps/` 산출 |
| `watch_iql.py` | IQL 정책의 주행을 **실시간 창으로 관전**하는 도구(평가와 100% 같은 조건으로 재현). "왜 여기서 박았지?"를 눈으로 확인할 때 사용 |
| `watch_dreamer.py` | Dreamer 관전용 얇은 래퍼(RL_project의 관전기를 무수정 재사용 + SOCHI 패치만 주입) |
| `reward_surrogate.py` | v1 vs v2b 채점기를 "근사 수식"으로 비교하는 분석 도구 (결과 해설 = [[003-reward-formula-comparison]]) |

## 4. vendor/from_iql/ — 빌려온 설비 (4단계, 스냅샷 사본)

**왜 사본인가**: 원본 repo들(f1tenth_IQL·f1tenth_RL_project)은 "한 줄도 수정 금지" 규약.
그래서 수정이 필요한 파일은 여기에 복사해두고 사본만 고친다(전 파일 헤더에 스냅샷 출처 명시).

| 파일 | 왜 존재하나 |
|---|---|
| `train_iql.py` | offline IQL 학습기. **`--reward_dir`가 이 프로젝트의 핵심 스위치** — 지정하면 손설계 보상 대신 우리 사이드카 점수로 학습한다 |
| `eval_iql.py` | 정책 1개를 시뮬레이터에서 실주행 평가 (완주 여부·2랩 타임·주행거리) |
| `eval_sweep.py` | 체크포인트 30개를 일괄 평가해 best를 찾는 도구 (G3 판정 재료) |
| `f1tenth_data.py` | 주행 npz → IQL 학습용 데이터 변환기 (lidar 1080→128 min-pool + 차량상태 5 = 133차원 관측 정의가 여기) |
| `sochi_patch.py` | **TREX 자체 작성** — 시뮬레이터에 SOCHI 트랙 설정을 메모리에서만 주입하는 monkey-patch (원본 무수정 규약을 지키면서 SOCHI를 달리게 하는 꼼수) |
| `vendor/CORL/iql.py` | IQL 알고리즘 구현체(CORL) 스냅샷 |
| `docs/006-irl-detailed-design.md` | f1tenth_IQL 쪽에 있던 IRL 상세설계 문서의 보존 사본 |

## 5. assets/maps/

| 파일 | 왜 존재하나 |
|---|---|
| `SOCHI_centerline.csv` | SOCHI 트랙 중심선 좌표 4,947점 (한 바퀴 = 492.19m). 랜덤 스폰 수집과 SOCHI 패치의 재료 — extract_centerline.py로 직접 추출 |
| `SOCHI_extract.log` | 그 추출 과정 기록 (어떻게 만들어졌는지의 증거) |

## 6. runs/ — 산출물 창고 (git 미추적)

**태그 규칙 먼저**: `trex_v1` = 1차 채점기(오버샘플 없음) / `trex_v2` = 완주쌍 20% 오버샘플 /
`trex_v2b` = 10% 오버샘플(사전등록 조정판) / `iql_trex_*` = 그 채점기 점수로 키운 정책 /
`*_sochi{,2,3}` = P3에서 SOCHI 데이터로 적응학습한 시리즈 / `_smoke_*` = 동작 확인용 스모크.
**규약: 폴더는 절대 덮어쓰지 않고 태그를 늘린다** (실험 이력이 전부 남는 이유).

### 6-1. runs/demos/ — 빠른 데모 (Oschersleben, M1)
| 항목 | 정체 |
|---|---|
| `cap20_dreamer_fast/` (100 npz) | Dreamer 정책으로 수집한 **빠른 완주 데모** 100개 — 랭킹 최상층(스펙트럼의 꼭대기) 재료 |
| `cap20_dreamer_fast_collect.log`, `_smoke_*` | 수집 로그·스모크 |

### 6-2. runs/demos_sochi/ — SOCHI 수집 데이터 (P3, 부트스트랩 반복)
| 폴더 (npz 수) | 수집 정책 | 회전 |
|---|---|---|
| `cap20_sochi_rc/` (600) | Dreamer | 1차 |
| `cap20_sochi_rc_trex/` (600) | iql_trex_v1@360k (zero-shot) | 1차 보강 |
| `cap20_sochi_rc_it1/` (600) | iql_trex_v1_sochi@80k | 2회전 |
| `cap20_sochi_rc_it2u/` (600) | iql_trex_v1_sochi2@100k, 균일 스폰 | 3회전 |
| `cap20_sochi_rc_it2t/` (900) | 같은 ckpt, **킬러코너 집중 스폰** | 3회전 |

("갈수록 좋아진 정책으로 다시 수집" = 부트스트랩. 각 폴더의 `*_collect.log`에 수집 정책이 기록돼 있다.)

### 6-3. runs/ranking/ — 1단계 산출 (순위표)
| 폴더 | 정체 |
|---|---|
| `trex_v1/` | 첫 랭킹(1,818 에피소드, 완주 89). 완주쌍 전멸 문제 발견 전 버전 |
| `trex_v1a/` | **랩타임 마진 5s 보정 후 재생성판 — 보상망 3종이 전부 이걸 사용** (덮어쓰기 금지 규약 때문에 새 태그) |
| `_smoke_no_p1/` | 데모 제외 스모크 |

### 6-4. runs/reward_net/ — 2단계 산출 (채점기)
`trex_v1/`, `trex_v2/`, `trex_v2b/` 공통 구성: `best.pt`(최종 채점기) + `ckpt_it*.pt`(중간 저장) +
`obs_norm.npz`(입력 정규화 통계 — relabel이 반드시 재사용) + `result.json`(G1 성적표) + `train_log.jsonl`.
옆의 `trex_*_train.log` = 학습 콘솔 로그.

| 태그 | G1 성적 | 차이점 |
|---|---|---|
| trex_v1 | 0.838 | 오버샘플 없음 |
| trex_v2 | 0.816 | comp_pair_frac=0.2 |
| trex_v2b | 0.826 | comp_pair_frac=0.1 |

### 6-5. runs/rewards/ — 3단계 산출 (사이드카 점수)
각 폴더 = `<데이터셋>/*.npy`(에피소드별 스텝 점수) + `meta.json`(어느 채점기로 매겼는지 해시 포함) + `sanity_g2.json`(G2 성적표).

| 폴더 | 채점기 | 점수 매긴 대상 | 소비자 |
|---|---|---|---|
| `trex_v1/` | v1 | D4 5폴더 (1,687ep) | iql_trex_v1 |
| `trex_v1_sochi/` `_sochi2/` `_sochi3/` | v1 (재학습 없음 — 전이 순수성) | SOCHI 수집분 600→1,800→3,300ep | iql_trex_v1_sochi{,2,3} |
| `trex_v2/` | v2 | D4 5폴더 | (없음 — IQL 미진행) |
| `trex_v2b/` | v2b | D4 5폴더 | iql_trex_v2b |

### 6-6. runs/iql_trex_* — 4단계 산출 (주행 정책, 5개 run)
공통 구성: `checkpoint_20000.pt ~ 600000.pt` 30개(20k 간격 — 촘촘 저장 규약) + `latest.pt` +
`config.json`(하이퍼·데이터 기록) + `train_log.jsonl` + `tb/` + `sweep_*.json`(30-ckpt 일괄 평가 성적표).
옆의 `iql_trex_*_train.log` 5개 = 학습 콘솔 로그.

| run | 학습 데이터 | 점수 출처 | 평가 트랙 | 특이사항 |
|---|---|---|---|---|
| `iql_trex_v1/` | D4 (102만 스텝) | rewards/trex_v1 | Oschersleben | `seed_evals/`(ckpt×seed 견고성), `smoke_sochi.json` |
| `iql_trex_v1_sochi/` | SOCHI 1차 수집 | trex_v1_sochi | SOCHI | P3 1회전 |
| `iql_trex_v1_sochi2/` | +2회전 수집 | trex_v1_sochi2 | SOCHI | P3 2회전 |
| `iql_trex_v1_sochi3/` | +3회전 수집 (107만) | trex_v1_sochi3 | SOCHI | P3 3회전 — **SOCHI 첫 완주(61.90s)** |
| `iql_trex_v2b/` | D4 (v1과 동일) | trex_v2b | Oschersleben | v2 실험 — **33.86s** , `seed_evals/` |

### 6-7. runs/sochi_transfer/ — SOCHI zero-shot 성적표 (M5 3자 비교 + v2b)
파일명 = `<정책>_seed{0..3}.json`:
`dreamer_*`(Dreamer, 참고군) / `hand300k_*`·`hand600k_*`(손설계 보상 IQL, 대조군) /
`trex360k_*`(v1 실험군) / `trexv2b_{20000,400000,500000}_*`(v2b 3개 ckpt). + 평가 콘솔 로그 2개.

### 6-8. runs/cache/, runs/analysis/
| 항목 | 정체 |
|---|---|
| `cache/obs133/` | 관측(133차원) 변환 결과 캐시 5,118파일 — 랭킹·보상학습·relabel이 npz를 반복 로드하는 것을 가속하는 성능 장치 (지워도 재생성됨, 그냥 느려질 뿐) |
| `analysis/reward_surrogate_v1_vs_v2b.log` | 채점기 근사 수식 비교 분석의 원본 출력 ([[003-reward-formula-comparison]]의 근거) |

## 7. _thinking/ — 작업 일지 (append-only)

| 폴더 | 내용 |
|---|---|
| `plan/` | 001 계획 → 002 적대검수 → 003 반영(충돌 시 001보다 우선) → 004 검증 — "계획도 검증 체인을 거친다" |
| `implementation/` | 001~010 구현 일지(사고흐름 스타일): M0 스냅샷 → M1 랭킹 → M2 보상망·게이트 → M3·M4 IQL·평가 → M5 SOCHI 전이 → 006~008 P3 적응 → 009 v2 지시서 → 010 v2 결과 |
| `summary/` | 이 문서 시리즈: 001 여정 / 002 폴더 지도(본 문서) / 003 보상 수식 비교 |
| `raws/` | T-REX 원논문 PDF |

## 8. 자주 하는 질문으로 보는 지도

- **"모델이 이렇게 많은데 뭐가 최종이야?"** → 정책 후보 3개: `iql_trex_v1/checkpoint_360000.pt`(균형),
  `iql_trex_v2b/checkpoint_400000.pt`(최속), `iql_trex_v2b/checkpoint_20000.pt`(전이 챔피언). 채택 미결([[001-trex-journey]] §6).
- **"어떤 폴더를 지우면 안 돼?"** → 전부. 특히 `runs/ranking/trex_v1a`(모든 보상망의 뿌리),
  `runs/reward_net/*/best.pt`+`obs_norm.npz`(짝을 잃으면 복원 불가), `*_train.log`(보고서 그래프 재료).
  `runs/cache/`만 예외적으로 재생성 가능.
- **"v2 실험을 재현하려면?"** → implementation/009의 커맨드 전문 그대로 (모든 스크립트에 `--out_dir` 새 태그 필수).
