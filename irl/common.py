"""irl/common.py — irl 스크립트 공용 유틸 (명확쌍 규칙 SSOT + obs 캐시).

★명확쌍(clear pair) 규칙이 rank_episodes(통계)·reward_trex(학습/G1)에서 갈리면 게이트가
무의미해지므로 여기 한 곳에만 둔다(single source of truth).

[사전등록 조정 2026-07-09 — "조정했음" 기록]
  원계획(001 §4/003 §2)의 명확쌍 = "계층 상이 OR dist 차 ≥ 27.5m".
  구현 중 실측: 완주 에피소드는 전부 2랩 ≈ 505~522m라 dist 차 < 27.5m →
  P1(35s)↔cap10(56s) 완주 쌍 1110개가 **전부 배제**됨을 확인(빠른완주>느린완주 쌍 전멸
  = P1 수집 목적 무효화 — 계획 자체 모순). 완주군의 랭크 기준이 랩타임(전순서 ③)이므로
  마진도 랩타임이 정합: **둘 다 완주·같은 laps면 |2랩 합시간 차| ≥ 5.0s 도 명확쌍으로 인정**.
  (실측 분리: 그룹내 ≤0.6s ≪ 5s ≪ 그룹간 21s/58s — 근소쌍 배제 의도 그대로 유지.)
"""
import os

import numpy as np

DIST_MARGIN = 27.5        # m (트랙 10%) — 충돌군/혼합 쌍 dist 마진 (001 §4 원안)
LAPTIME_MARGIN = 5.0      # s — 완주-완주 쌍 랩타임 마진 (2026-07-09 사전등록 조정)

TREX_ROOT = "/home/dlacksdn/f1tenth_TREX"
OBS_CACHE = os.path.join(TREX_ROOT, "runs", "cache", "obs133")


def clear_pair(a, b):
    """a·b(지표 dict)가 '명확한 쌍'인가 — 라벨 노이즈를 만들 근소쌍을 배제.
    ① 계층 상이(laps 다름 or 충돌여부 다름) → 명확
    ② dist 차 ≥ 27.5m → 명확
    ③ [조정] 둘 다 완주 & 같은 laps & |랩타임 차| ≥ 5.0s → 명확 (빠른완주 vs 느린완주)
    """
    tier_diff = (a["laps"] != b["laps"]) or (a["crashed"] != b["crashed"])
    if tier_diff:
        return True
    if abs(a["dist"] - b["dist"]) >= DIST_MARGIN:
        return True
    if (not a["crashed"]) and (not b["crashed"]):
        if abs(a["lap_time_total"] - b["lap_time_total"]) >= LAPTIME_MARGIN:
            return True
    return False


def load_episode_obs(root, dataset, fname, build_obs_fn, lidar_n=128, cache=True):
    """npz 하나 → obs (T,133) float32. runs/cache/obs133/<ds>/<file>.npy 캐시.
    (min-pool 1080→128이 비싸서 보상학습·relabel이 같은 obs를 반복 계산하지 않게.)"""
    cpath = os.path.join(OBS_CACHE, dataset, fname.replace(".npz", ".npy"))
    if cache and os.path.exists(cpath):
        return np.load(cpath)
    z = np.load(os.path.join(root, dataset, fname))
    obs = build_obs_fn(z, lidar_n).astype(np.float32)
    if cache:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        np.save(cpath, obs)
    return obs
