#!/usr/bin/env python3
"""irl/rank_episodes.py — [1] 결과지표 랭킹 (Topic-2 사전등록 전순서).

이 프로젝트(f1tenth_TREX)의 T-REX 파이프라인 첫 단계. 사람이 설계한 dense 보상을 쓰지 않고,
**관측 가능한 결과지표만**으로 에피소드에 전순서(total order)를 매긴다. 그 순서가 M2 보상망
(Bradley-Terry)의 유일한 감독 신호가 된다.

★ 왜 결과지표만 쓰나 (Topic-2 정합의 핵심):
  랭킹에 손설계 dense 보상(progress+collision 합)을 쓰면 보상망이 손설계 보상의 증류가 되어
  "사람 설계 reward 없이"가 무너진다. 그래서 궤적당 ~1비트 수준의 서수 신호(laps/충돌여부/거리/속도)만.

────────────────────────────────────────────────────────────────────────────
사전등록 전순서 (003 §4 / 001 §4 — 사후 변경 금지):
  ① laps(완주 랩 수) 내림차순         — 많이 돈 게 위
  ② 같은 laps 내: 비충돌 > 충돌        — "충돌한 cap20이 완주한 cap10 위로 못 감" 구조적 보장
  ③ 완주군: 랩타임(2랩 합) 오름차순    — 빠른 완주가 위 (P1 빠른 데모가 최상층)
     충돌군: dist(주행거리) 내림차순    — 멀리 간 게 위
  ④ avg_v(평균속도) 내림차순           — 타이브레이크

지표 정의 (전부 결과지표 — 손설계 보상 성분 미사용):
  laps           = (log_reward_lap > 0) 이벤트 **횟수** (보상값 아님)
  crashed        = is_terminal.any()  (충돌=흡수 종료)
  dist           = Σ|state[:,0]·20|·0.02  [m]  — 실측: state[:,0]=실제속도/20 이라 실제 물리거리.
                   tier(cap10/20) 무관하게 공정 비교 가능(20-frame 정규화라 ×20=물리 m/s).
                   스폰 위치에 견고(속도적분이라 시작점 무관).
  lap_time_total = Σ(log_lap_time_s>0)  [s]  — 완주 2랩 합시간(완주군 정렬키)
  avg_v          = dist / (T·0.02)  [m/s]

페어 마진 (003 §2/§4 — 근소쌍 배제로 라벨 노이즈↓):
  두 에피소드가 '명확한 쌍'일 조건 = (계층 상이) OR (dist 차 ≥ 27.5m = 트랙 10%).
  계층 상이 = laps 다름 또는 crashed 다름. 같은 계층이면 dist가 충분히 벌어져야 페어로 인정.

분할 (003 §2 — 에피소드 층화 80/20):
  폴더(데이터셋)별로 80/20 분할 → 각 폴더가 train·valid 양쪽에 대표됨. seed 고정.
  G1 게이트(M2)는 valid 쪽 '명확한 쌍'의 순서를 보상망이 ≥80% 맞추는지로 판정.

랭킹 풀 (003 §5 확정):
  D4 5폴더(cap10_full·cap15·cap20·cap15_rc·cap20_rc) + cap5_full(느린 완주 하위층) +
  P1 빠른 데모(cap20_dreamer_fast). ★다중 data_root: crash_data는 RL_project, P1은 TREX/demos.

출력(runs/ranking/<tag>/):
  episodes.jsonl  — 에피소드별 {dataset, file, rank, split, 지표...}
  summary.json    — 풀·전순서 규칙·분할/계층 분포·명확쌍 통계(G1 준비)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clear_pair, DIST_MARGIN, LAPTIME_MARGIN  # noqa: E402  (명확쌍 SSOT)

# ── 랭킹 풀 기본값 (003 §5) — (data_root, folder) 다중 루트 ──
CRASH_ROOT = "/home/dlacksdn/f1tenth_RL_project/runs/crash_data"
DEMO_ROOT = "/home/dlacksdn/f1tenth_TREX/runs/demos"
DEFAULT_POOL = [
    (CRASH_ROOT, "cap10_full"),
    (CRASH_ROOT, "cap15"),
    (CRASH_ROOT, "cap20"),
    (CRASH_ROOT, "cap15_rc"),
    (CRASH_ROOT, "cap20_rc"),
    (CRASH_ROOT, "cap5_full"),
    (DEMO_ROOT, "cap20_dreamer_fast"),   # P1 빠른 완주 데모
]

DT = 0.02          # SIM_TIMESTEP(0.01) × action_repeat(2)
V_FRAME = 20.0     # state[:,0] = 실제속도 / 20 (실측 검증). dist 물리복원 상수.
# 명확쌍 규칙(clear_pair)·마진 상수는 common.py(SSOT)에서 import — 학습과 갈리면 안 됨.


def episode_metrics(path):
    """npz 한 개 → 결과지표 dict. 손설계 보상 성분은 읽지 않는다."""
    z = np.load(path)
    T = int(z["action"].shape[0])
    s0 = np.asarray(z["state"], dtype=np.float32)[:, 0]       # 20-frame 정규화 전진속도
    dist = float(np.sum(np.abs(s0 * V_FRAME)) * DT)          # 실제 물리거리 [m]
    laps = int((np.asarray(z["log_reward_lap"]) > 0).sum())  # 랩 이벤트 횟수
    crashed = bool(np.asarray(z["is_terminal"]).any())
    llt = np.asarray(z["log_lap_time_s"], dtype=np.float32)
    lap_time_total = float(llt[llt > 0].sum())               # 완주 2랩 합시간 [s]
    time_s = T * DT
    avg_v = dist / time_s if time_s > 0 else 0.0
    return {
        "T": T,
        "dist": round(dist, 3),
        "laps": laps,
        "crashed": crashed,
        "lap_time_total": round(lap_time_total, 3),
        "avg_v": round(avg_v, 4),
    }


def sort_key(ep):
    """사전등록 전순서 → sorted() 오름차순이 곧 '좋은 것부터'(rank 0 = 최고)."""
    crashed = ep["crashed"]
    # ③ 완주군은 랩타임↑(작을수록 위), 충돌군은 dist↓(클수록 위) — 그룹은 앞 키로 이미 분리됨
    third = ep["lap_time_total"] if not crashed else -ep["dist"]
    return (-ep["laps"], int(crashed), third, -ep["avg_v"])


def stratified_split(episodes, valid_frac=0.2, seed=0):
    """폴더(dataset)별 층화 80/20 → 각 ep에 split='train'|'valid' 부여(제자리 수정)."""
    rng = np.random.default_rng(seed)
    by_ds = {}
    for ep in episodes:
        by_ds.setdefault(ep["dataset"], []).append(ep)
    for ds, eps in by_ds.items():
        idx = np.arange(len(eps))
        rng.shuffle(idx)
        n_valid = int(round(len(eps) * valid_frac))
        valid_ids = set(idx[:n_valid].tolist())
        for i, ep in enumerate(eps):
            ep["split"] = "valid" if i in valid_ids else "train"


def count_clear_pairs(episodes):
    """split 별 명확쌍 수(정확 개수, O(N²)) — G1 규모 리포트용. 큰 풀에서도 순수 파이썬 카운트만."""
    out = {}
    for split in ("train", "valid"):
        eps = [e for e in episodes if e["split"] == split]
        n = len(eps)
        clear = 0
        for i in range(n):
            for j in range(i + 1, n):
                if clear_pair(eps[i], eps[j]):
                    clear += 1
        total = n * (n - 1) // 2
        out[split] = {"n_episodes": n, "total_pairs": total, "clear_pairs": clear,
                      "clear_frac": round(clear / total, 4) if total else 0.0}
    return out


def main():
    ap = argparse.ArgumentParser(description="[1] 결과지표 랭킹 (사전등록 전순서)")
    ap.add_argument("--out_dir", default="/home/dlacksdn/f1tenth_TREX/runs/ranking/trex_v1",
                    help="episodes.jsonl + summary.json 저장 폴더")
    ap.add_argument("--valid_frac", type=float, default=0.2, help="폴더별 valid 비율(층화)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", nargs="*", default=None,
                    help="풀 오버라이드: 'root:folder' 형식 여러 개. 미지정=DEFAULT_POOL(003 §5).")
    args = ap.parse_args()

    if args.pool:
        pool = []
        for item in args.pool:
            root, name = item.rsplit(":", 1)
            pool.append((root, name))
    else:
        pool = DEFAULT_POOL

    os.makedirs(args.out_dir, exist_ok=True)

    episodes = []
    missing = []
    for root, name in pool:
        files = sorted(glob.glob(os.path.join(root, name, "*.npz")))
        if not files:
            missing.append(f"{root}/{name}")
            print(f"[warn] npz 없음: {root}/{name}", flush=True)
            continue
        n_ds = 0
        for f in files:
            m = episode_metrics(f)
            m["dataset"] = name
            m["root"] = root
            m["file"] = os.path.basename(f)
            episodes.append(m)
            n_ds += 1
        comp = sum(1 for e in episodes if e["dataset"] == name and not e["crashed"])
        print(f"[rank] {name:20s} {n_ds:4d}개 (완주 {comp}/충돌 {n_ds - comp})", flush=True)

    if not episodes:
        raise SystemExit("랭킹 풀에서 에피소드를 하나도 못 읽음.")

    # 전순서 rank 부여
    episodes.sort(key=sort_key)
    for r, ep in enumerate(episodes):
        ep["rank"] = r

    # 층화 80/20 분할
    stratified_split(episodes, args.valid_frac, args.seed)

    # 저장: episodes.jsonl
    ep_path = os.path.join(args.out_dir, "episodes.jsonl")
    with open(ep_path, "w") as fp:
        for ep in episodes:
            fp.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 계층·분할 분포 + 명확쌍 통계
    n_total = len(episodes)
    n_comp = sum(1 for e in episodes if not e["crashed"])
    n_crash = n_total - n_comp
    laps_dist = {}
    for e in episodes:
        laps_dist[e["laps"]] = laps_dist.get(e["laps"], 0) + 1
    split_cnt = {"train": sum(1 for e in episodes if e["split"] == "train"),
                 "valid": sum(1 for e in episodes if e["split"] == "valid")}
    pair_stats = count_clear_pairs(episodes)

    # 최상층/최하층 미리보기(전순서 눈검증용)
    def brief(e):
        return {"rank": e["rank"], "dataset": e["dataset"], "laps": e["laps"],
                "crashed": e["crashed"], "dist": e["dist"],
                "lap_time_total": e["lap_time_total"], "avg_v": e["avg_v"]}

    summary = {
        "pool": [f"{r}/{n}" for r, n in pool],
        "missing": missing,
        "n_episodes": n_total,
        "n_completed": n_comp,
        "n_crashed": n_crash,
        "laps_distribution": {str(k): v for k, v in sorted(laps_dist.items())},
        "split": split_cnt,
        "valid_frac": args.valid_frac,
        "seed": args.seed,
        "clear_pairs": pair_stats,
        "preorder_rule": "①laps↓ ②비충돌>충돌 ③완주=랩타임↑/충돌=dist↓ ④avg_v↓",
        "dist_margin_m": DIST_MARGIN,
        "laptime_margin_s": LAPTIME_MARGIN,
        "margin_amendment": "완주-완주(같은 laps) 쌍은 |랩타임차|≥5s 도 명확쌍 (2026-07-09 조정, common.py 참조)",
        "top10": [brief(e) for e in episodes[:10]],
        "bottom10": [brief(e) for e in episodes[-10:]],
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # 콘솔 리포트
    print("\n========== rank_episodes 결과 ==========", flush=True)
    print(f"에피소드 총 {n_total}개  (완주 {n_comp}/충돌 {n_crash})", flush=True)
    print(f"laps 분포: {summary['laps_distribution']}", flush=True)
    print(f"분할(층화): train {split_cnt['train']} / valid {split_cnt['valid']}", flush=True)
    print(f"명확쌍: train {pair_stats['train']['clear_pairs']}/{pair_stats['train']['total_pairs']}"
          f" ({pair_stats['train']['clear_frac']:.2%})  "
          f"valid {pair_stats['valid']['clear_pairs']}/{pair_stats['valid']['total_pairs']}"
          f" ({pair_stats['valid']['clear_frac']:.2%})", flush=True)
    print("\n최상위 5(빠른 완주가 위여야 정상):", flush=True)
    for e in episodes[:5]:
        print(f"  rank{e['rank']:>4} {e['dataset']:20s} laps={e['laps']} crash={e['crashed']} "
              f"2lap={e['lap_time_total']}s dist={e['dist']}m v={e['avg_v']}", flush=True)
    print("최하위 3(짧은 충돌이 아래여야 정상):", flush=True)
    for e in episodes[-3:]:
        print(f"  rank{e['rank']:>4} {e['dataset']:20s} laps={e['laps']} crash={e['crashed']} "
              f"2lap={e['lap_time_total']}s dist={e['dist']}m v={e['avg_v']}", flush=True)
    print(f"\n저장: {ep_path}", flush=True)
    print("========================================\n", flush=True)


if __name__ == "__main__":
    main()
