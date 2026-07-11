#!/usr/bin/env python3
"""v1 vs v2b 보상망 근사 수식(선형 대리모형) 비교.

같은 D4 표본(에피소드당 균일 추출)에 두 보상망을 forward하고,
13특징(state5 + lidar 8섹터 평균)의 표준화 회귀계수(beta)와 R²를 비교한다.
+ 속도/전방거리 구간별 평균 점수 곡선(부분 의존 근사).
"""
import glob
import os
import sys

import numpy as np

TREX = "/home/dlacksdn/f1tenth_TREX"
sys.path.insert(0, os.path.join(TREX, "irl"))
sys.path.insert(0, os.path.join(TREX, "vendor", "from_iql"))

from common import load_episode_obs  # noqa: E402
from f1tenth_data import build_obs  # noqa: E402
import torch  # noqa: E402
from reward_trex import RewardNet  # noqa: E402

D4 = ["cap10_full", "cap15", "cap20", "cap15_rc", "cap20_rc"]
ROOT = "/home/dlacksdn/f1tenth_RL_project/runs/crash_data"
NETS = {
    "v1": os.path.join(TREX, "runs/reward_net/trex_v1"),
    "v2b": os.path.join(TREX, "runs/reward_net/trex_v2b"),
}
N_TARGET = 120_000
rng = np.random.default_rng(0)

# ── 표본 수집 (두 망에 동일 표본) ──
files = []
for ds in D4:
    files += [(ds, os.path.basename(f)) for f in sorted(glob.glob(os.path.join(ROOT, ds, "*.npz")))]
per_ep = max(1, N_TARGET // len(files))
rows = []
for ds, fn in files:
    obs = load_episode_obs(ROOT, ds, fn, build_obs)
    idx = rng.choice(obs.shape[0], min(per_ep, obs.shape[0]), replace=False)
    rows.append(obs[idx])
X_raw = np.concatenate(rows).astype(np.float32)
print(f"[표본] {X_raw.shape[0]:,} 스텝 (에피소드 {len(files)}개 × ~{per_ep})")

# ── 13특징: lidar 8섹터 평균 + state5 ──
feat_names = [f"lidar_sec{k}" for k in range(8)] + [f"state{d}" for d in range(5)]
F = np.empty((X_raw.shape[0], 13), dtype=np.float64)
for k in range(8):
    F[:, k] = X_raw[:, k * 16:(k + 1) * 16].mean(axis=1)
for d in range(5):
    F[:, 8 + d] = X_raw[:, 128 + d]
Fz = (F - F.mean(0)) / F.std(0)

# ── 두 망 forward → 표준화 점수 ──
scores = {}
for tag, ndir in NETS.items():
    nz = np.load(os.path.join(ndir, "obs_norm.npz"))
    mean, std = nz["mean"].astype(np.float32), nz["std"].astype(np.float32)
    net = RewardNet()
    net.load_state_dict(torch.load(os.path.join(ndir, "best.pt"), map_location="cpu")["model"])
    net.eval()
    Xn = (X_raw - mean) / std
    out = []
    with torch.no_grad():
        for i in range(0, Xn.shape[0], 8192):
            out.append(net(torch.from_numpy(Xn[i:i + 8192])).numpy())
    r = np.concatenate(out).astype(np.float64).ravel()
    scores[tag] = (r - r.mean()) / r.std()

print(f"[상관] v1 점수 ↔ v2b 점수 corr = {np.corrcoef(scores['v1'], scores['v2b'])[0,1]:.4f}\n")

# ── 선형 대리모형 (표준화 beta) ──
A = np.column_stack([Fz, np.ones(len(Fz))])
betas, r2 = {}, {}
for tag, rz in scores.items():
    coef, *_ = np.linalg.lstsq(A, rz, rcond=None)
    pred = A @ coef
    r2[tag] = 1 - ((rz - pred) ** 2).sum() / ((rz - rz.mean()) ** 2).sum()
    betas[tag] = coef[:13]

print(f"{'특징':<12}{'v1 beta':>9}{'v2b beta':>10}{'Δ(v2b−v1)':>11}")
order = np.argsort(-np.abs(betas["v2b"]))
for i in order:
    print(f"{feat_names[i]:<12}{betas['v1'][i]:>+9.3f}{betas['v2b'][i]:>+10.3f}{betas['v2b'][i]-betas['v1'][i]:>+11.3f}")
print(f"\n선형 근사 설명력 R²: v1 = {r2['v1']:.3f} / v2b = {r2['v2b']:.3f}")

# ── 구간별 평균 점수: 속도(state0), 전방거리(sec3·sec4 평균) ──
def binned(feature, label, unit=""):
    qs = np.quantile(feature, np.linspace(0, 1, 6))
    print(f"\n[{label}] 5분위 구간별 평균 표준화 점수")
    print(f"{'구간':<22}{'v1':>8}{'v2b':>8}")
    for j in range(5):
        m = (feature >= qs[j]) & (feature <= qs[j + 1])
        rng_s = f"{qs[j]:.2f}~{qs[j+1]:.2f}{unit}"
        print(f"{rng_s:<22}{scores['v1'][m].mean():>+8.3f}{scores['v2b'][m].mean():>+8.3f}")

binned(np.abs(F[:, 8]) * 20, "전진속도", "m/s")
front = (F[:, 3] + F[:, 4]) / 2
binned(front, "전방 벽거리(sec3·4)", "m")

# 위험구간 채점: 고속(상위20%) & 전방근접(하위20%)
hs = np.abs(F[:, 8]) * 20 >= np.quantile(np.abs(F[:, 8]) * 20, 0.8)
nf = front <= np.quantile(front, 0.2)
m = hs & nf
print(f"\n[위험 조합] 고속 상위20% AND 전방거리 하위20% ({m.sum():,} 스텝)")
print(f"  v1 = {scores['v1'][m].mean():+.3f} / v2b = {scores['v2b'][m].mean():+.3f}  (0=전체 평균)")
