#!/usr/bin/env python3
"""scripts/collect_sochi_rc_iql.py — IQL 정책으로 SOCHI rc 수집 (P3 iteration-2).

왜 필요한가 (007 참조): 1차 수집(Dreamer)은 조각이 짧아(median 5초) 스티칭이 안 이어졌다.
SOCHI에서 더 오래 살아남는 IQL 정책들(zero-shot trex 360k = 121m, v1_sochi 80k = 894step)로
**더 긴 조각**을 공급한다 — 부트스트랩 반복(정책→수집→재학습)의 수집 단계.

구현: collect_crash_data.collect_episode(검증된 정렬·npz 규약)를 그대로 재사용하되,
agent 자리에 IQL actor 래퍼를 꽂는다. 래퍼는 Dreamer 인터페이스(obs_batch, done, state) →
(dict of torch tensors, state)를 흉내낸다. **stochastic 수집** = GaussianPolicy 분포에서
sample (Dreamer 수집의 training=True sample과 같은 취지). logprob=0 더미(스키마 일치용 —
어떤 하류 소비자도 logprob을 읽지 않음, 실측: 랭킹·보상학습·IQL 전부 미사용).

사용 (RL_project venv):
  python scripts/collect_sochi_rc_iql.py --ckpt <IQL ckpt.pt> --episodes 600 --seed 202 --out <dir>
"""
import argparse
import os
import pathlib
import sys

import numpy as np

TREX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_ROOT = "/home/dlacksdn/f1tenth_RL_project"
for p in (os.path.join(TREX, "vendor", "from_iql"),
          os.path.join(RL_ROOT, "scripts"),
          os.path.join(RL_ROOT, "vendor", "dreamerv3-torch")):
    if p not in sys.path:
        sys.path.insert(0, p)

SOCHI_CL = os.path.join(TREX, "assets", "maps", "SOCHI_centerline.csv")


def main():
    ap = argparse.ArgumentParser(description="IQL 정책 SOCHI rc 수집")
    ap.add_argument("--ckpt", required=True, help="IQL 체크포인트(.pt, run 폴더에 config/obs_norm)")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--out", required=True, help="cap20_* 규약 폴더명")
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--no-save-complete", action="store_true")
    ap.add_argument("--s_ranges", default=None,
                    help="집중 스폰 s 구간들 'lo:hi,lo:hi,...' (m). 미지정=트랙 전역 균일. "
                         "(P3-3차: 킬러 코너 상류 집중 수집용 — 007/008 참조)")
    args = ap.parse_args()

    from sochi_patch import ensure_sochi
    ensure_sochi()
    import torch
    import tools
    from eval_gate import build_config
    from collect_crash_data import collect_episode
    from eval_iql import load_policy
    from f1tenth_data import build_obs
    from dreamer import make_env

    run_dir = os.path.dirname(os.path.abspath(args.ckpt))
    actor, mean, std, common_v_max, lidar_n, det = load_policy(run_dir, args.ckpt, "cpu")
    actor.train(False)
    torch.manual_seed(args.seed)
    save_complete = not args.no_save_complete

    cl = np.loadtxt(SOCHI_CL, delimiter=",", skiprows=1)
    s_arr, xy, tang, L = cl[:, 0], cl[:, 1:3], cl[:, 3:5], float(cl[-1, 0])
    rng = np.random.default_rng(args.seed)

    config = build_config("f1tenth_SOCHI")
    config.eval_state_mean = False       # (Dreamer 경로 상수 — IQL엔 무관, 관행 유지)
    config.v_max = common_v_max          # 학습 조화 frame(20)과 일치
    config.seed = args.seed
    env = make_env(config, "eval", 0)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[iql-rc] ckpt={args.ckpt} v_max={common_v_max} episodes={args.episodes} "
          f"seed={args.seed} stochastic-sample out={out_dir}", flush=True)

    def iql_agent(obs_batch, done, state=None):
        """Dreamer 인터페이스 흉내: IQL actor 분포 sample → dict(torch tensor)."""
        o = build_obs({"lidar": obs_batch["lidar"], "state": obs_batch["state"]}, lidar_n)[0]
        o = ((o - mean) / std).astype(np.float32)
        with torch.no_grad():
            dist = actor(torch.from_numpy(o[None]))
            a = dist.sample().clamp(-1.0, 1.0)       # ★stochastic (수집 다양성)
        return {"action": a, "logprob": torch.zeros(1)}, None

    # 스폰 s 분포: 균일(기본) 또는 지정 구간 합집합(길이 가중 샘플)
    if args.s_ranges:
        ranges = [tuple(map(float, r.split(":"))) for r in args.s_ranges.split(",")]
        widths = np.array([hi - lo for lo, hi in ranges])
        probs = widths / widths.sum()
        print(f"[iql-rc] 집중 스폰 구간: {ranges} (길이 가중)", flush=True)

        def sample_s():
            k = int(rng.choice(len(ranges), p=probs))
            return float(rng.uniform(*ranges[k]))
    else:
        def sample_s():
            return float(rng.uniform(0.0, L))

    def spawn_pose():
        s = sample_s()
        i = int(np.argmin(np.abs(s_arr - s)))
        head = float(np.arctan2(tang[i, 1], tang[i, 0]))
        return np.array([xy[i, 0], xy[i, 1], head], dtype=np.float32)

    n_collision = n_complete = 0
    n_other = {}
    try:
        for ep in range(args.episodes):
            cache, ep_id, cause, length = collect_episode(
                iql_agent, env, common_v_max, reset_options={"pose": spawn_pose()})
            saved = False
            if cause == "collision":
                tools.save_episodes(out_dir, {ep_id: cache[ep_id]})
                n_collision += 1
                saved = True
            elif cause == "lap_complete":
                n_complete += 1
                if save_complete:
                    tools.save_episodes(out_dir, {ep_id: cache[ep_id]})
                    saved = True
                    print(f"[iql-rc] ★SOCHI 완주 저장! len={length}", flush=True)
            else:
                n_other[str(cause)] = n_other.get(str(cause), 0) + 1
            del cache
            if (ep + 1) % 20 == 0:
                print(f"[iql-rc] ep {ep+1}/{args.episodes}: cause={cause} len={length} "
                      f"(collision={n_collision} complete={n_complete} 기타={n_other})", flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass

    print(f"\n========== iql-rc 결과: 시도={args.episodes} 충돌저장={n_collision} "
          f"완주={n_complete} 기타={n_other} → {out_dir} ==========", flush=True)


if __name__ == "__main__":
    main()
