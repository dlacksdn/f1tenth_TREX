#!/usr/bin/env python3
"""irl/sanity_g2.py — G2 sanity 게이트 (P1·P4 경성 / P2·P3 기록).

CPU numpy 위주(P3 permutation만 소형 forward — CPU로 충분). foreground 실행 가능.
   /home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/sanity_g2.py

================================ 사전등록 (PREREG) ================================
판정은 전부 **후처리된 사이드카 r̂**(IQL이 실제로 보는 값, D4) 위에서.
에피소드별 "사용스텝" = 인덱스 [1:] (로더 슬라이싱과 동일).

[P1 — 경성] "완주가 충돌 직전보다 낫다"
  m_c = mean(r̂_c[1:])                       (완주 에피소드 c의 사용스텝 평균)
  w_k = mean(r̂_k의 마지막 min(100, T-1) 사용스텝)   (충돌 에피소드 k의 충돌 직전 윈도)
  W_f = mean_{k∈폴더 f} w_k                  (폴더별 충돌 윈도 평균)
  PASS ⟺ min_c m_c > max_f W_f              ("전 폴더 성립"의 구현)

[P4 — 경성, 004 §3-2 문구 확정] "일찍 박는 것보다 살아서 달리는 게 이득"
  S_c = sum(r̂_c[1:]),  X = max_{충돌 k} sum(r̂_k[1:])
  PRIMARY PASS ⟺ min_c S_c > X
  예외(사전정의): X의 주인이 '근소-미완주 장거리'(laps≥1 AND dist≥440m)면,
  그 군을 제외한 max(X')와의 비교(SECONDARY)를 병기하고, SECONDARY 통과 시
  P4 = 조건부 통과(보고서에 예외 명기). 둘 다 실패 시 FAIL.

[P2 — 기록] 안전 구간(완주 전 스텝 + 충돌 ep의 마지막 100스텝 제외)에서
  Pearson corr(r̂, 전진속도 |state[:,0]|·20) > 0 기대.

[P3 — 기록] ① EPIC-lite: corr(r̂, log_reward_progress) (사용스텝 전체).
  ② permutation importance: obs 133D를 state5 각 차원 + lidar 8섹터(16채널씩)로 묶어
  각 그룹 셔플 시 mean|Δr̂| 기록. ※원계획의 pose(x,y)는 obs에 없음(133D=lidar+state)
  — 위치 spurious 의심은 lidar 섹터 지배도로 근사(기록용).
====================================================================================
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREX = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TREX, "vendor", "from_iql"))

from common import load_episode_obs  # noqa: E402
from f1tenth_data import build_obs  # noqa: E402

D4 = ["cap10_full", "cap15", "cap20", "cap15_rc", "cap20_rc"]
CRASH_ROOT = "/home/dlacksdn/f1tenth_RL_project/runs/crash_data"
V_FRAME, DT = 20.0, 0.02
P4_EXC_LAPS, P4_EXC_DIST = 1, 440.0   # 근소-미완주 장거리 정의(사전등록)


def main():
    ap = argparse.ArgumentParser(description="G2 sanity 게이트(P1·P4 경성, P2·P3 기록)")
    ap.add_argument("--rewards_dir", default=os.path.join(TREX, "runs/rewards/trex_v1"))
    ap.add_argument("--datasets", nargs="+", default=D4)
    ap.add_argument("--data_root", default=CRASH_ROOT)
    ap.add_argument("--reward_ckpt", default=os.path.join(TREX, "runs/reward_net/trex_v1/best.pt"))
    ap.add_argument("--obs_norm", default=os.path.join(TREX, "runs/reward_net/trex_v1/obs_norm.npz"))
    ap.add_argument("--perm_sample", type=int, default=50000)
    ap.add_argument("--out", default=None, help="결과 JSON(기본 rewards_dir/sanity_g2.json)")
    args = ap.parse_args()

    # ── 에피소드별 r̂(사이드카)·지표 적재 ──
    eps = []          # {ds,file,crashed,laps,dist,m(평균),w(충돌윈도),S(합),T}
    safe_r, safe_v = [], []        # P2 재료
    all_r, all_prog = [], []       # P3-① 재료
    for ds in args.datasets:
        for f in sorted(glob.glob(os.path.join(args.data_root, ds, "*.npz"))):
            fname = os.path.basename(f)
            sc = os.path.join(args.rewards_dir, ds, fname.replace(".npz", ".npy"))
            if not os.path.exists(sc):
                raise FileNotFoundError(f"사이드카 없음: {sc}")
            r = np.load(sc).astype(np.float64)
            z = np.load(f)
            T = int(z["action"].shape[0])
            assert r.shape == (T,), (sc, r.shape, T)
            used = r[1:]
            crashed = bool(np.asarray(z["is_terminal"]).any())
            laps = int((np.asarray(z["log_reward_lap"]) > 0).sum())
            s0 = np.asarray(z["state"], dtype=np.float64)[:, 0]
            dist = float(np.sum(np.abs(s0 * V_FRAME)) * DT)
            prog = np.asarray(z["log_reward_progress"], dtype=np.float64)[1:]
            speed = np.abs(s0[1:] * V_FRAME)
            rec = {"ds": ds, "file": fname, "crashed": crashed, "laps": laps,
                   "dist": round(dist, 1), "T": T,
                   "m": float(used.mean()), "S": float(used.sum())}
            if crashed:
                w = min(100, used.shape[0])
                rec["w"] = float(used[-w:].mean())
                if used.shape[0] > 100:            # P2 안전 구간(충돌 직전 100 제외)
                    safe_r.append(used[:-100]); safe_v.append(speed[:-100])
            else:
                safe_r.append(used); safe_v.append(speed)
            all_r.append(used); all_prog.append(prog)
            eps.append(rec)

    comp = [e for e in eps if not e["crashed"]]
    crash = [e for e in eps if e["crashed"]]
    print(f"[g2] D4 {len(eps)} ep (완주 {len(comp)}/충돌 {len(crash)}) 적재 완료", flush=True)

    # ── P1 (경성) ──
    min_m = min(e["m"] for e in comp)
    min_m_ep = min(comp, key=lambda e: e["m"])
    W_f = {}
    for ds in args.datasets:
        ws = [e["w"] for e in crash if e["ds"] == ds]
        if ws:
            W_f[ds] = float(np.mean(ws))
    max_Wf = max(W_f.values())
    max_Wf_ds = max(W_f, key=W_f.get)
    p1_pass = min_m > max_Wf

    # ── P4 (경성) ──
    min_S = min(e["S"] for e in comp)
    min_S_ep = min(comp, key=lambda e: e["S"])
    max_X_ep = max(crash, key=lambda e: e["S"])
    X = max_X_ep["S"]
    p4_primary = min_S > X
    exc = [e for e in crash if e["laps"] >= P4_EXC_LAPS and e["dist"] >= P4_EXC_DIST]
    crash_nonexc = [e for e in crash if e not in exc]
    X2_ep = max(crash_nonexc, key=lambda e: e["S"]) if crash_nonexc else None
    X2 = X2_ep["S"] if X2_ep else float("-inf")
    p4_secondary = min_S > X2
    if p4_primary:
        p4_verdict = "PASS"
    elif (max_X_ep in exc) and p4_secondary:
        p4_verdict = "COND_PASS(예외: 근소-미완주 장거리)"
    else:
        p4_verdict = "FAIL"
    # 상위 충돌 합 5개(예외 검토 자료)
    top_crash = sorted(crash, key=lambda e: -e["S"])[:5]

    # ── P2 (기록) ──
    sr, sv = np.concatenate(safe_r), np.concatenate(safe_v)
    p2_corr = float(np.corrcoef(sr, sv)[0, 1])

    # ── P3 (기록) ──
    ar, ap_ = np.concatenate(all_r), np.concatenate(all_prog)
    epic_corr = float(np.corrcoef(ar, ap_)[0, 1])
    # permutation importance (CPU, 소표본)
    import torch
    from reward_trex import RewardNet
    nz = np.load(args.obs_norm)
    mean, std = nz["mean"].astype(np.float32), nz["std"].astype(np.float32)
    net = RewardNet()
    net.load_state_dict(torch.load(args.reward_ckpt, map_location="cpu")["model"])
    net.eval()
    rng = np.random.default_rng(0)
    # 표본: D4 에피소드에서 균일 추출
    sample_rows = []
    per_ep = max(1, args.perm_sample // len(eps))
    for e in eps:
        obs = load_episode_obs(args.data_root, e["ds"], e["file"], build_obs)
        idx = rng.choice(obs.shape[0], min(per_ep, obs.shape[0]), replace=False)
        sample_rows.append(obs[idx])
    Xs = ((np.concatenate(sample_rows) - mean) / std).astype(np.float32)
    with torch.no_grad():
        base = net(torch.from_numpy(Xs)).numpy()
    groups = {f"lidar_sec{k}": list(range(k * 16, (k + 1) * 16)) for k in range(8)}
    groups.update({f"state{d}": [128 + d] for d in range(5)})
    perm_imp = {}
    with torch.no_grad():
        for gname, cols in groups.items():
            Xp = Xs.copy()
            pidx = rng.permutation(Xp.shape[0])
            Xp[:, cols] = Xp[pidx][:, cols]
            rp = net(torch.from_numpy(Xp)).numpy()
            perm_imp[gname] = float(np.abs(rp - base).mean())
    imp_sorted = sorted(perm_imp.items(), key=lambda kv: -kv[1])

    # ── 리포트 ──
    result = {
        "P1": {"pass": bool(p1_pass), "min_comp_mean": min_m,
               "min_comp_ep": f"{min_m_ep['ds']}/{min_m_ep['file']}",
               "crash_window_mean_by_folder": W_f,
               "max_folder": max_Wf_ds, "max_folder_value": max_Wf},
        "P4": {"verdict": p4_verdict, "primary_pass": bool(p4_primary),
               "secondary_pass": bool(p4_secondary),
               "min_comp_sum": min_S, "min_comp_ep": f"{min_S_ep['ds']}/{min_S_ep['file']}",
               "max_crash_sum": X, "max_crash_ep":
                   f"{max_X_ep['ds']}/{max_X_ep['file']} (laps={max_X_ep['laps']} dist={max_X_ep['dist']}m)",
               "exception_rule": f"laps≥{P4_EXC_LAPS} & dist≥{P4_EXC_DIST}m",
               "n_exception_eps": len(exc),
               "max_crash_sum_nonexc": X2 if X2_ep else None,
               "top5_crash_sums": [
                   {"ep": f"{e['ds']}/{e['file']}", "S": round(e["S"], 2),
                    "laps": e["laps"], "dist": e["dist"]} for e in top_crash]},
        "P2_record": {"corr_reward_speed_safe": p2_corr, "n_steps": int(sr.shape[0])},
        "P3_record": {"epic_lite_corr_progress": epic_corr,
                      "perm_importance_sorted": imp_sorted},
        "gates_pass": bool(p1_pass and p4_verdict != "FAIL"),
    }
    out = args.out or os.path.join(args.rewards_dir, "sanity_g2.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n========== G2 sanity ==========", flush=True)
    print(f"P1(경성): min 완주평균 {min_m:.4f} vs max 폴더충돌윈도 {max_Wf:.4f}({max_Wf_ds}) "
          f"→ {'✅ PASS' if p1_pass else '❌ FAIL'}", flush=True)
    for ds, v in W_f.items():
        print(f"    {ds:12s} 충돌윈도 평균 r̂ = {v:.4f}", flush=True)
    print(f"P4(경성): min 완주합 {min_S:.1f} vs max 충돌합 {X:.1f} "
          f"({max_X_ep['ds']} laps={max_X_ep['laps']} dist={max_X_ep['dist']}m) → {p4_verdict}", flush=True)
    print(f"P2(기록): 안전구간 corr(r̂, 속도) = {p2_corr:.4f} (양수 기대)", flush=True)
    print(f"P3(기록): EPIC-lite corr(r̂, progress) = {epic_corr:.4f}", flush=True)
    print(f"          perm importance top3: {imp_sorted[:3]}", flush=True)
    print(f"=== G2 종합: {'✅ 통과' if result['gates_pass'] else '❌ 실패'} → {out}", flush=True)
    sys.exit(0 if result["gates_pass"] else 1)


if __name__ == "__main__":
    main()
