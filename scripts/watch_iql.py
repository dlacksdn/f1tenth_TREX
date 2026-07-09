#!/usr/bin/env python3
"""scripts/watch_iql.py — IQL 정책 주행을 실시간 창으로 관전 (SOCHI/Oschersleben).

RL_project scripts/watch_drive.py(Dreamer 전용)의 렌더 훅 방식을 IQL 정책용으로 재구성:
env 체인을 내려가 내부 F110Env를 찾아 step마다 render() 호출만 한다(물리 무개입).
정책 로드·obs 처리·env 구성은 eval_iql(스냅샷)과 100% 동일 → M5 분석과 같은 주행 재현.

★ RL_project venv + WSLg 디스플레이 필요:
  cd /home/dlacksdn/f1tenth_TREX
  # 학습보상 정책(M5 실험군, trex 360k):
  /home/dlacksdn/f1tenth_RL_project/.venv/bin/python scripts/watch_iql.py \
      --ckpt runs/iql_trex_v1/checkpoint_360000.pt --task f1tenth_SOCHI --seed 0
  # 손설계 보상 정책(M5 대조군, d4 600k):
  /home/dlacksdn/f1tenth_RL_project/.venv/bin/python scripts/watch_iql.py \
      --ckpt /home/dlacksdn/f1tenth_IQL/runs/d4_iql_stitch_rc/checkpoint_600000.pt \
      --task f1tenth_SOCHI --seed 0
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TREX, "vendor", "from_iql"))

import numpy as np  # noqa: E402
from eval_iql import load_policy, build_config, DT_WRAP  # noqa: E402  (스냅샷 재사용)
from f1tenth_data import build_obs  # noqa: E402


def find_f110(env):
    """make_env 체인을 .env/._env 로 내려가 내부 F110Env를 찾는다(watch_drive.py 방식)."""
    from f110_gym.envs.f110_env import F110Env
    e, seen = env, set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, F110Env):
            return e
        e = getattr(e, "env", None) or getattr(e, "_env", None)
    raise RuntimeError("체인에서 F110Env 를 못 찾음 (render 대상 없음)")


def main():
    ap = argparse.ArgumentParser(description="IQL 정책 주행 실시간 관전")
    ap.add_argument("--ckpt", required=True, help=".pt 경로(run 폴더에 config.json 필요)")
    ap.add_argument("--task", default="f1tenth_SOCHI",
                    choices=["f1tenth_map_easy3", "f1tenth_Oschersleben", "f1tenth_SOCHI"])
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="M5 재현: 0~3")
    ap.add_argument("--mode", default="human", choices=["human", "human_fast"],
                    help="human=실시간 속도, human_fast=최대 속도 재생")
    ap.add_argument("--slow", type=float, default=0.0,
                    help="스텝당 추가 지연(초). 너무 빠르면 0.01~0.02")
    args = ap.parse_args()

    run_dir = os.path.dirname(os.path.abspath(args.ckpt))
    actor, mean, std, common_v_max, lidar_n, det = load_policy(run_dir, args.ckpt, "cpu")

    config = build_config(args.task)
    config.v_max = common_v_max
    config.seed = args.seed
    if args.task == "f1tenth_SOCHI":
        from sochi_patch import ensure_sochi
        ensure_sochi()
    from dreamer import make_env
    env = make_env(config, "eval", 0)
    f110 = find_f110(env)
    print(f"[watch] ckpt={args.ckpt}\n[watch] task={args.task} seed={args.seed} "
          f"v_max={common_v_max} actor={'det' if det else 'gauss'}", flush=True)

    try:
        for ep in range(args.episodes):
            obs = env.reset()
            f110.render(mode=args.mode)
            done, length, dist_m, laps = False, 0, 0.0, []
            while not done:
                o = build_obs({"lidar": obs["lidar"][None], "state": obs["state"][None]},
                              lidar_n)[0]
                o = ((o - mean) / std).astype(np.float32)
                a = actor.act(o, device="cpu")
                obs, reward, done, info = env.step({"action": np.asarray(a, np.float32)})
                length += 1
                dist_m += abs(float(obs["state"][0])) * 20.0 * DT_WRAP
                lt = float(obs.get("log_lap_time_s", 0.0))
                if lt > 0.0:
                    laps.append(lt)
                    print(f"[watch] ★랩 완료! lap_time={lt:.2f}s", flush=True)
                f110.render(mode=args.mode)
                if args.slow > 0:
                    time.sleep(args.slow)
            print(f"[watch] 에피소드 {ep+1}/{args.episodes}: cause={info.get('cause')} "
                  f"len={length} ({length*DT_WRAP:.1f}s) dist={dist_m:.1f}m laps={len(laps)}",
                  flush=True)
    except Exception as e:
        if "closed" in str(e).lower():
            print("[watch] 창 닫힘 — 종료", flush=True)
        else:
            raise
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
