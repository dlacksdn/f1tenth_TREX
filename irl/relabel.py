#!/usr/bin/env python3
"""irl/relabel.py — [3] 사이드카 보상 생성 (r̂ + 후처리 affine 매칭).

★ GPU forward 사용 → run_in_background 로 실행.
   /home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/relabel.py --device cuda

동작(003 §3·§4 확정):
  1) 보상망 best.pt + obs_norm.npz(학습 때 저장된 것 — ★재계산 금지)를 로드.
  2) D4 각 npz의 obs(133D)를 동일 정규화 후 forward → raw r̂[t] (t=0..T-1).
  3) 후처리(003 §4 — mean·std 둘 다 매칭, 0-mean 금지):
       통계는 D4 사용스텝([1:])의 raw r̂ 로 계산(μ_r, σ_r).
       기준은 D4 사용스텝의 log_reward_progress **성분만**의 (μ_p, σ_p)
       — D4 학습보상(−50/+100 스파이크 포함)이 아님.
       scaled[t] = (raw[t] − μ_r)/σ_r · σ_p + μ_p.
     왜: 평균을 0으로 만들면 스텝 절반이 음수 보상 → γ=0.999에서 "일찍 박아 0으로 끝내는 게
     이득"이 될 수 있다. progress 보상이 항상 ≥0인 건 "살아서 달리면 무조건 +"라는 안전장치
     — 평균까지 맞춰 이를 복원한다.
  4) 사이드카 규약(M0 로더와 정합): 길이 T, r̂[0]=0 더미 → 로더가 [1:] 슬라이싱.
     저장: <out>/<dataset>/<npz basename>.npy + meta.json(ckpt 해시·통계·생성일).

relabel 대상 = D4 5폴더만(옵션 A: IQL 믹스는 D4 그대로, P1 데모는 랭킹·보상학습 전용).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREX = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TREX, "vendor", "from_iql"))

from common import load_episode_obs  # noqa: E402
from f1tenth_data import build_obs  # noqa: E402
from reward_trex import RewardNet  # noqa: E402

import torch  # noqa: E402

D4 = ["cap10_full", "cap15", "cap20", "cap15_rc", "cap20_rc"]
CRASH_ROOT = "/home/dlacksdn/f1tenth_RL_project/runs/crash_data"


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description="사이드카 보상 생성(relabel + affine 후처리)")
    ap.add_argument("--reward_ckpt", default=os.path.join(TREX, "runs/reward_net/trex_v1/best.pt"))
    ap.add_argument("--obs_norm", default=os.path.join(TREX, "runs/reward_net/trex_v1/obs_norm.npz"))
    ap.add_argument("--out_dir", default=os.path.join(TREX, "runs/rewards/trex_v1"))
    ap.add_argument("--datasets", nargs="+", default=D4)
    ap.add_argument("--data_root", default=CRASH_ROOT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device
    nz = np.load(args.obs_norm)
    mean, std = nz["mean"].astype(np.float32), nz["std"].astype(np.float32)
    net = RewardNet().to(dev)
    ck = torch.load(args.reward_ckpt, map_location=dev)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[relabel] ckpt={args.reward_ckpt} (iter={ck.get('iter')}) obs_norm={args.obs_norm}",
          flush=True)

    # ── pass 1: raw r̂ 계산(+ progress 성분 수집) ──
    t0 = time.time()
    raw = {}          # (ds, fname) -> (T,) raw r̂
    used_raw = []     # 사용스텝([1:]) raw 값들 — μ_r, σ_r 용
    used_prog = []    # 사용스텝([1:]) progress 성분 — μ_p, σ_p 용
    n_ep = 0
    with torch.no_grad():
        for ds in args.datasets:
            files = sorted(glob.glob(os.path.join(args.data_root, ds, "*.npz")))
            if not files:
                raise FileNotFoundError(f"npz 없음: {args.data_root}/{ds}")
            for f in files:
                fname = os.path.basename(f)
                obs = load_episode_obs(args.data_root, ds, fname, build_obs)
                x = torch.from_numpy((obs - mean) / std).to(dev)
                r = net(x).float().cpu().numpy().astype(np.float32)   # (T,)
                raw[(ds, fname)] = r
                used_raw.append(r[1:])
                z = np.load(f)
                used_prog.append(np.asarray(z["log_reward_progress"], dtype=np.float32)[1:])
                n_ep += 1
            print(f"[relabel] {ds}: {len(files)} ep forward 완료 ({time.time()-t0:.0f}s)", flush=True)

    used_raw = np.concatenate(used_raw)
    used_prog = np.concatenate(used_prog)
    mu_r, sd_r = float(used_raw.mean()), float(used_raw.std())
    mu_p, sd_p = float(used_prog.mean()), float(used_prog.std())
    print(f"[stats] raw r̂: mean={mu_r:.4f} std={sd_r:.4f}   "
          f"progress: mean={mu_p:.4f} std={sd_p:.4f}  (D4 사용스텝 {used_raw.shape[0]}개)", flush=True)
    if sd_r < 1e-8:
        raise ValueError("raw r̂ std ≈ 0 — 보상망이 상수 출력(붕괴). relabel 중단.")

    # ── pass 2: affine 매칭 + 사이드카 저장 ──
    n_files = 0
    scaled_used = []
    for (ds, fname), r in raw.items():
        scaled = ((r - mu_r) / sd_r * sd_p + mu_p).astype(np.float32)
        scaled[0] = 0.0                      # 규약: r̂[0]=0 더미(로더 [1:] 슬라이싱)
        out = os.path.join(args.out_dir, ds, fname.replace(".npz", ".npy"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.save(out, scaled)
        scaled_used.append(scaled[1:])
        n_files += 1
    scaled_used = np.concatenate(scaled_used)
    print(f"[relabel] 사이드카 {n_files}개 저장 → {args.out_dir}", flush=True)
    print(f"[check] scaled r̂: mean={scaled_used.mean():.4f}(≈{mu_p:.4f}) "
          f"std={scaled_used.std():.4f}(≈{sd_p:.4f}) min={scaled_used.min():.4f} "
          f"max={scaled_used.max():.4f}  음수비율={float((scaled_used<0).mean()):.3f}", flush=True)

    meta = {
        "reward_ckpt": args.reward_ckpt, "reward_ckpt_sha256_16": sha16(args.reward_ckpt),
        "reward_ckpt_iter": int(ck.get("iter", -1)),
        "obs_norm": args.obs_norm, "obs_norm_sha256_16": sha16(args.obs_norm),
        "datasets": args.datasets, "data_root": args.data_root,
        "n_episodes": n_ep, "n_used_steps": int(used_raw.shape[0]),
        "postprocess": "affine: (raw-mu_r)/sd_r*sd_p+mu_p (003 §4 mean·std 매칭, 0-mean 금지)",
        "mu_raw": mu_r, "sd_raw": sd_r, "mu_prog": mu_p, "sd_prog": sd_p,
        "sidecar_convention": "길이 T, r̂[0]=0 더미, r̂[t]=r̂_net(obs[t]) → 로더 [1:] 슬라이싱",
        "created": "2026-07-09",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[relabel] meta.json 저장. 총 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
