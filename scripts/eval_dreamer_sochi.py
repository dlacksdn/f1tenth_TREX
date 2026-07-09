#!/usr/bin/env python3
"""scripts/eval_dreamer_sochi.py — Dreamer 정책의 SOCHI zero-shot 평가 (M5 프로토콜 동일).

RL_project의 eval_gate(build_config/load_agent)를 무수정 재사용 + sochi_patch 주입.
M5(IQL 비교)와 같은 조건: 결정론 eval(eval_state_mean=True), seed 0~3, v_max 20,
같은 시작 포즈. dist(Σ|state[0]·20|·0.02)도 동일식으로 계측 → 3자 비교 가능.

※ 해석 주의: Dreamer는 '손설계 보상으로 online 학습'된 정책이라, 이 비교는
  IRL 통제비교(보상만 교체한 IQL vs IQL)와 축이 다르다 — 알고리즘(online world-model
  vs offline IQL) 축이 섞인 참고 지표. 보고서에는 이 구분을 명시할 것.

사용 (RL_project venv):
  /home/dlacksdn/f1tenth_RL_project/.venv/bin/python scripts/eval_dreamer_sochi.py \
      --ckpt <KEEP...FULL.pt> --seeds 0 1 2 3
"""
import argparse
import json
import os
import sys

TREX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_ROOT = "/home/dlacksdn/f1tenth_RL_project"
for p in (os.path.join(TREX, "vendor", "from_iql"),
          os.path.join(RL_ROOT, "scripts"),
          os.path.join(RL_ROOT, "vendor", "dreamerv3-torch")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from sochi_patch import ensure_sochi  # noqa: E402

DT_WRAP = 0.02
KEEP = os.path.join(RL_ROOT, "runs/stage2_oschersleben/KEEP/KEEP_oscher_lapbest16.6s_step85k_FULL.pt")


def run_episode_with_dist(agent, env, max_steps=100000):
    """eval_gate.run_episode 미러 + dist 계측(M5 IQL 평가와 동일식)."""
    import torch
    obs = env.reset()
    agent_state, is_first = None, True
    lap_times, ep_return, length, cause, dist_m = [], 0.0, 0, None, 0.0
    while length < max_steps:
        obs_batch = {k: np.stack([obs[k]]) for k in obs if "log_" not in k}
        done_arr = np.array([is_first])
        with torch.no_grad():
            # ★training=False 필수: __call__ 기본 training=True는 self._train(dataset=None) 크래시
            action, agent_state = agent(obs_batch, done_arr, agent_state, training=False)
        is_first = False
        a = ({k: np.array(action[k][0].detach().cpu()) for k in action}
             if isinstance(action, dict) else np.array(action[0].detach().cpu()))
        obs, reward, done, info = env.step(a)
        ep_return += float(reward)
        length += 1
        dist_m += abs(float(obs["state"][0])) * 20.0 * DT_WRAP
        lt = float(obs.get("log_lap_time_s", 0.0))
        if lt > 0.0:
            lap_times.append(lt)
        if done:
            cause = info.get("cause")
            break
    return {"cause": cause, "lap_times": lap_times, "length": length,
            "return": ep_return, "dist_m": round(dist_m, 2),
            "total_time_s": round(length * DT_WRAP, 2)}


def main():
    ap = argparse.ArgumentParser(description="Dreamer SOCHI zero-shot 평가")
    ap.add_argument("--ckpt", default=KEEP)
    ap.add_argument("--task", default="f1tenth_SOCHI")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--out_dir", default=os.path.join(TREX, "runs/sochi_transfer"))
    args = ap.parse_args()

    ensure_sochi()
    from eval_gate import build_config, load_agent

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for seed in args.seeds:
        config = build_config(args.task)     # eval_state_mean=True(결정론), device=cpu
        config.seed = seed                   # make_env 전 확정
        agent, env = load_agent(config, args.ckpt)
        try:
            res = run_episode_with_dist(agent, env)
        finally:
            try:
                env.close()
            except Exception:
                pass
        res["seed"] = seed
        results.append(res)
        out = os.path.join(args.out_dir, f"dreamer_seed{seed}.json")
        with open(out, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[dreamer s{seed}] cause={res['cause']} laps={len(res['lap_times'])} "
              f"dist={res['dist_m']}m time={res['total_time_s']}s len={res['length']}", flush=True)

    n_comp = sum(1 for r in results if r["cause"] == "lap_complete")
    md = float(np.mean([r["dist_m"] for r in results]))
    print(f"\n=== Dreamer SOCHI 요약: 완주 {n_comp}/{len(results)}  dist평균 {md:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
