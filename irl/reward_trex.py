#!/usr/bin/env python3
"""irl/reward_trex.py — [2] T-REX 보상망 학습 (Bradley-Terry, 공식 스펙 포팅).

★ GPU 사용 → 반드시 run_in_background 로 실행(프로젝트 규약).
   /home/dlacksdn/f1tenth_IQL/.venv/bin/python irl/reward_trex.py --device cuda

공식 코드(~/ICML2019-TREX mujoco/preference_learning.py) 대조 완료(줄번호):
  MLP 2×256→1 + ReLU(L113) / L2 = Σw²(가중치만, L129-133)×0.01 / Adam 1e-4(L138)
  batch 64쌍·10k iter·라벨플립 0.1(train만, L182; valid 미적용 L200) / 가변길이 세그먼트(x_split).

================================ 사전등록 (PREREG) ================================
학습 실행 **전에** git 커밋으로 고정(체리피킹 방지). 조정 시 "조정했음"을 결과와 함께 기록.

[스펙 — 003 §2 확정]
  네트워크 MLP 133→256→256→1(ReLU) / 입력 obs-only 133D / 손실 세그먼트합→softmax CE
  라벨플립 0.1(train만) / weight L2 0.01(w만, bias 제외) / 출력 L1 억제 = 0(비활성 시작)
  lr 1e-4 / batch 64쌍 / 최대 10k iter / 단일망(G1 재실패 시 앙상블 3 카드)
  세그먼트 L=50, 에피소드 내 시작점 균일 랜덤. 세그먼트는 도착상태 인덱스 [1, T-1]에서
  샘플(r̂[0]=사이드카 더미와 정합). 사용길이 T-1 ≤ L 이면 에피소드 전체 = 한 세그먼트(NoSteps).

[입력 전처리 — 003 §3]
  보상망 전용 z-score. 통계는 랭킹 풀 전체(train+valid, 전 스텝)에서 1회 계산,
  std에 +1e-3(프로젝트 관용, CORL compute_mean_std와 동일 형식) 후 obs_norm.npz 저장.
  relabel은 이 파일을 로드해 동일 적용(재계산 금지).

[early stop — 우리 추가(공식엔 없음), 세부 확정]
  200 iter마다 valid 명확쌍 전체(세그먼트 고정, seed) 정확도 평가.
  10회 연속(=2000 iter) 무개선 시 중지, best ckpt 채택.

[G1 게이트]
  best ckpt의 valid 명확쌍 정확도 ≥ 0.80 → 통과.
  실패 시 1회 조정 허용(세그먼트 길이 {25,100} / 페어 기준) → 재실패 시 앙상블 3.

[명확쌍 마진 — 조정했음 2026-07-09, common.py]
  원안 "계층상이 OR dist≥27.5m"는 완주-완주 쌍을 전멸시킴(전부 2랩≈515m — P1↔cap10
  1110쌍 실측 0통과 = P1 목적 무효화). 완주군 랭크 기준이 랩타임이므로
  "둘 다 완주·같은 laps·|랩타임차|≥5s"를 명확쌍에 추가(그룹내 ≤0.6s ≪ 5s ≪ 그룹간 21s/58s).

[기록용 보조지표(게이트 아님)]
  valid 정확도를 쌍 유형별 분해: 완주-완주 / 계층상이 / dist마진 쌍.
====================================================================================
"""
import argparse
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

from common import clear_pair, load_episode_obs  # noqa: E402
from f1tenth_data import build_obs  # noqa: E402  (스냅샷 사본 — 원본 IQL 아님)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


class RewardNet(nn.Module):
    """공식 스펙: MLP 2×256(ReLU) → scalar. relabel/sanity_g2 도 이 클래스를 import."""

    def __init__(self, in_dim=133, hid=256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.fc3 = nn.Linear(hid, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

    def weight_l2(self):
        # 공식과 동일: Σw² — 가중치 행렬만(bias 제외)
        return (self.fc1.weight.pow(2).sum() + self.fc2.weight.pow(2).sum()
                + self.fc3.weight.pow(2).sum())


# ──────────────────────────────────────────────────────────────────────────────
def load_pool(ranking_dir, verbose=True):
    """episodes.jsonl → (episodes 메타 list, obs list[(T,133) np.float32])."""
    eps = [json.loads(l) for l in open(os.path.join(ranking_dir, "episodes.jsonl"))]
    obs_list = []
    t0 = time.time()
    for k, e in enumerate(eps):
        obs_list.append(load_episode_obs(e["root"], e["dataset"], e["file"], build_obs))
        if verbose and (k + 1) % 400 == 0:
            print(f"[load] {k+1}/{len(eps)} obs 로드 ({time.time()-t0:.0f}s)", flush=True)
    if verbose:
        n_steps = sum(o.shape[0] for o in obs_list)
        print(f"[load] 완료: {len(eps)} ep, {n_steps} steps, {time.time()-t0:.0f}s", flush=True)
    return eps, obs_list


def pair_type(a, b):
    """기록용 쌍 유형: 'comp-comp'(완주-완주) / 'tier'(계층상이) / 'dist'(dist 마진)."""
    if (a["laps"] != b["laps"]) or (a["crashed"] != b["crashed"]):
        return "tier"
    if (not a["crashed"]) and (not b["crashed"]):
        return "comp-comp"
    return "dist"


def sample_segment(rng, T, L):
    """도착상태 [1, T-1]에서 세그먼트 (start, length). 사용길이 T-1≤L → 전체(NoSteps)."""
    usable = T - 1
    if usable <= L:
        return 1, usable
    s = int(rng.integers(1, T - L + 1))   # s+L ≤ T
    return s, L


def main():
    ap = argparse.ArgumentParser(description="T-REX 보상망 학습(Bradley-Terry)")
    ap.add_argument("--ranking_dir", default=os.path.join(TREX, "runs/ranking/trex_v1a"))
    ap.add_argument("--out_dir", default=os.path.join(TREX, "runs/reward_net/trex_v1"))
    ap.add_argument("--seg_len", type=int, default=50)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--batch_pairs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--l2_reg", type=float, default=0.01, help="Σw²(가중치만) 계수")
    ap.add_argument("--l1_coef", type=float, default=0.0, help="출력 |r̂| 억제(기본 비활성)")
    ap.add_argument("--noise", type=float, default=0.1, help="train 라벨플립 확률")
    ap.add_argument("--comp_pair_frac", type=float, default=0.0,
                    help="[조정옵션] 배치 쌍 중 완주-완주 명확쌍 강제 비율(0=v1 원안 그대로). "
                         "v1 진단: comp-comp 쌍이 학습 draw의 0.2%뿐이라 속도선호를 못 배움"
                         "(valid comp-comp acc 8~32% 체계적 역전) → 오버샘플링 조정 카드.")
    ap.add_argument("--eval_freq", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10, help="무개선 eval 횟수(=2000 iter)")
    ap.add_argument("--g1_threshold", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    eps, obs_list = load_pool(args.ranking_dir)

    # ── 입력 전처리: 풀 전체 z-score 1회 계산 → obs_norm.npz (relabel이 재사용) ──
    print("[norm] 풀 전체 z-score 계산...", flush=True)
    allobs = np.concatenate(obs_list)                      # (~1.36M, 133)
    mean = allobs.mean(0).astype(np.float32)
    std = (allobs.std(0) + 1e-3).astype(np.float32)        # CORL 관용(+eps)
    del allobs
    norm_path = os.path.join(args.out_dir, "obs_norm.npz")
    np.savez(norm_path, mean=mean, std=std)
    print(f"[norm] 저장: {norm_path}", flush=True)
    obs_list = [((o - mean) / std).astype(np.float32) for o in obs_list]

    train_idx = [k for k, e in enumerate(eps) if e["split"] == "train"]
    valid_idx = [k for k, e in enumerate(eps) if e["split"] == "valid"]
    print(f"[data] train {len(train_idx)} ep / valid {len(valid_idx)} ep", flush=True)

    # ── [v2 조정] 완주-완주 명확쌍 오버샘플링 준비 (--comp_pair_frac > 0 일 때만) ──
    #   v1 진단: 랜덤 추첨에서 완주쌍은 draw의 ~0.2% → "빠른완주>느린완주" 미학습(acc 8~32%).
    #   처방: 배치의 comp_pair_frac 비율을 train 완주-완주 명확쌍에서 강제로 뽑는다.
    comp_train = [k for k in train_idx if not eps[k]["crashed"]]
    comp_pairs = [(i, j) for a, i in enumerate(comp_train) for j in comp_train[a + 1:]
                  if clear_pair(eps[i], eps[j])]
    if args.comp_pair_frac > 0:
        if not comp_pairs:
            raise ValueError("comp_pair_frac>0 인데 train 완주-완주 명확쌍이 0개 — 랭킹 풀 확인.")
        print(f"[v2] 완주쌍 오버샘플링 ON: frac={args.comp_pair_frac} "
              f"(train 완주 {len(comp_train)}ep → 명확 완주쌍 {len(comp_pairs)}개 풀)", flush=True)

    # ── valid 명확쌍 전체 + 세그먼트 고정(seed) — early stop·G1 판정용 ──
    vrng = np.random.default_rng(args.seed + 1)
    vpairs = []   # (better_k, worse_k, sb, lb, sw, lw, type)
    for ii in range(len(valid_idx)):
        for jj in range(ii + 1, len(valid_idx)):
            i, j = valid_idx[ii], valid_idx[jj]
            a, b = eps[i], eps[j]
            if not clear_pair(a, b):
                continue
            bet, wor = (i, j) if a["rank"] < b["rank"] else (j, i)
            sb, lb = sample_segment(vrng, obs_list[bet].shape[0], args.seg_len)
            sw, lw = sample_segment(vrng, obs_list[wor].shape[0], args.seg_len)
            vpairs.append((bet, wor, sb, lb, sw, lw, pair_type(a, b)))
    n_by_type = {}
    for p in vpairs:
        n_by_type[p[6]] = n_by_type.get(p[6], 0) + 1
    print(f"[valid] 명확쌍 {len(vpairs)}개 (유형별 {n_by_type})", flush=True)

    # ── 모델(모듈 레벨 RewardNet — 공식 스펙: 2×256 ReLU → 1) ──
    dev = args.device
    net = RewardNet().to(dev)
    optim = torch.optim.Adam(net.parameters(), lr=args.lr)

    obs_t = [torch.from_numpy(o) for o in obs_list]   # CPU 텐서(에피소드별)

    @torch.no_grad()
    def eval_valid():
        """valid 에피소드 전체 forward→cumsum→고정 세그먼트 합 비교. (전체acc, 유형별acc)"""
        net.eval()
        cs = {}
        for k in valid_idx:
            r = net(obs_t[k].to(dev)).float()
            cs[k] = torch.cat([torch.zeros(1, device=dev), r.cumsum(0)])
        correct = {"all": 0, "tier": 0, "comp-comp": 0, "dist": 0}
        total = {"all": 0, "tier": 0, "comp-comp": 0, "dist": 0}
        for bet, wor, sb, lb, sw, lw, tp in vpairs:
            vb = (cs[bet][sb + lb] - cs[bet][sb]).item()
            vw = (cs[wor][sw + lw] - cs[wor][sw]).item()
            ok = vb > vw
            for key in ("all", tp):
                total[key] += 1
                correct[key] += int(ok)
        net.train()
        acc = {k: (correct[k] / total[k] if total[k] else None) for k in total}
        return acc

    n_comp_target = int(round(args.batch_pairs * args.comp_pair_frac))

    def sample_train_batch():
        """명확쌍 64개 + 세그먼트 → concat 배열과 분할길이·라벨.
        앞 n_comp_target 쌍은 완주-완주 풀에서(오버샘플링), 나머지는 기존 rejection."""
        segs, lens, labels = [], [], []
        n = 0
        while n < args.batch_pairs:
            if n < n_comp_target:
                i, j = comp_pairs[int(rng.integers(len(comp_pairs)))]
            else:
                i, j = rng.choice(len(train_idx), 2, replace=False)
                i, j = train_idx[i], train_idx[j]
                if not clear_pair(eps[i], eps[j]):
                    continue
            bet, wor = (i, j) if eps[i]["rank"] < eps[j]["rank"] else (j, i)
            # x/y 위치 랜덤 배치(라벨 0=x better, 1=y better)
            if rng.random() < 0.5:
                x, y, lab = bet, wor, 0
            else:
                x, y, lab = wor, bet, 1
            for k in (x, y):
                s, l = sample_segment(rng, obs_list[k].shape[0], args.seg_len)
                segs.append(obs_list[k][s:s + l])
                lens.append(l)
            labels.append(lab)
            n += 1
        flat = torch.from_numpy(np.concatenate(segs)).to(dev)
        labels = np.array(labels)
        # 라벨플립(train만, 공식 L182)
        flip = rng.binomial(1, args.noise, len(labels))
        labels_noisy = (labels + flip) % 2
        return flat, lens, torch.from_numpy(labels_noisy).long().to(dev), labels

    # ── 학습 루프(early stop) ──
    log_f = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")
    best_acc, best_iter, bad_evals = -1.0, -1, 0
    ce_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    print(f"--- 보상망 학습 시작: iters≤{args.iters} lr={args.lr} L2={args.l2_reg} "
          f"L1={args.l1_coef} noise={args.noise} L={args.seg_len} dev={dev} ---", flush=True)

    for it in range(1, args.iters + 1):
        flat, lens, labels_noisy, _ = sample_train_batch()
        r = net(flat)
        sums = torch.stack([s.sum() for s in torch.split(r, lens)])   # (2B,)
        logits = sums.view(-1, 2)                                      # (B,2) = [vx, vy]
        ce = ce_fn(logits, labels_noisy)
        loss = ce + args.l2_reg * net.weight_l2()
        if args.l1_coef > 0:
            loss = loss + args.l1_coef * r.abs().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()

        if it % args.eval_freq == 0 or it == args.iters:
            acc = eval_valid()
            improved = acc["all"] > best_acc
            if improved:
                best_acc, best_iter, bad_evals = acc["all"], it, 0
                torch.save({"model": net.state_dict(), "iter": it, "valid_acc": acc},
                           os.path.join(args.out_dir, "best.pt"))
            else:
                bad_evals += 1
            rec = {"iter": it, "ce": round(float(ce), 5),
                   "l2": round(float(net.weight_l2()), 4),
                   "valid_acc": {k: (round(v, 5) if v is not None else None) for k, v in acc.items()},
                   "best": round(best_acc, 5), "elapsed_s": round(time.time() - t0, 1)}
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            print(f"[it {it:>6}] ce={ce:.4f} valid_acc={acc['all']:.4f} "
                  f"(comp-comp={acc['comp-comp']}, tier={acc['tier']}, dist={acc['dist']}) "
                  f"best={best_acc:.4f}@{best_iter} bad={bad_evals}/{args.patience}", flush=True)
            if bad_evals >= args.patience:
                print(f"[early-stop] {args.patience}회 무개선 → 중지 (best={best_acc:.4f}@{best_iter})",
                      flush=True)
                break
        if it % 1000 == 0:   # 촘촘 ckpt(규약)
            torch.save({"model": net.state_dict(), "iter": it},
                       os.path.join(args.out_dir, f"ckpt_it{it}.pt"))

    torch.save({"model": net.state_dict(), "iter": it}, os.path.join(args.out_dir, "last.pt"))
    log_f.close()

    # ── G1 판정 + 결과 기록 ──
    g1_pass = best_acc >= args.g1_threshold
    result = {
        "best_valid_acc": round(best_acc, 5), "best_iter": best_iter,
        "stopped_iter": it, "g1_threshold": args.g1_threshold, "g1_pass": bool(g1_pass),
        "n_train_eps": len(train_idx), "n_valid_eps": len(valid_idx),
        "n_valid_pairs": len(vpairs), "valid_pairs_by_type": n_by_type,
        "config": vars(args), "elapsed_s": round(time.time() - t0, 1),
        "obs_norm_sha256": hashlib.sha256(open(norm_path, "rb").read()).hexdigest()[:16],
    }
    with open(os.path.join(args.out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n=== G1: best valid acc {best_acc:.4f} {'≥' if g1_pass else '<'} "
          f"{args.g1_threshold} → {'✅ PASS' if g1_pass else '❌ FAIL'} ===", flush=True)
    print(f"결과 저장: {args.out_dir}/result.json", flush=True)


if __name__ == "__main__":
    main()
