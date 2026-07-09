#!/usr/bin/env python3
"""scripts/collect_sochi_rc.py — SOCHI 센터라인 랜덤 스폰 데이터 수집 (P3 확장).

# ─────────────────────────────────────────────────────────────────────
# snapshot of f1tenth_IQL@911a4e5  collect_random_centerline.py 기반
#   복사일 2026-07-10 (f1tenth_TREX P3). 수정점(원본 IQL·RL_project 무수정):
#   ① 트랙 = SOCHI: TREX assets/maps/SOCHI_centerline.csv 스폰 + ensure_sochi() 주입
#   ② Oschersleben 전용 하드코너 품질체크(HARD_CORNERS) 제거 — 대신 충돌 s-분포 로그
#   ③ lap_complete 도 저장(--save-complete 기본 True — SOCHI 완주는 귀중 데모)
#   ④ 저장 위치 = f1tenth_TREX/runs/demos_sochi/ (RL_project에 쓰지 않음)
# ─────────────────────────────────────────────────────────────────────

왜 rc(random-centerline) 스폰인가 (f1tenth_IQL cap15_rc/cap20_rc와 동일 논리):
  한 출발점 수집은 '깨끗한 라인 근방'만 덮는다. 정책이 실제로 죽는 곳은 트랙 전역의
  다양한 진입 상태 — 매 에피소드를 센터라인 위 랜덤 s 지점(v=0)에서 시작해 전역을 덮는다.
  offline IQL 스티칭의 재료는 이 커버리지다(IQL 성공 공식 = action 조화 + rc 수집).

사용 (RL_project venv, run_in_background 권장):
  /home/dlacksdn/f1tenth_RL_project/.venv/bin/python scripts/collect_sochi_rc.py \
      --episodes 600 --seed 101
"""
import argparse
import os
import pathlib
import sys

import numpy as np

TREX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_ROOT = "/home/dlacksdn/f1tenth_RL_project"
for p in (os.path.join(TREX, "vendor", "from_iql"),      # sochi_patch
          os.path.join(RL_ROOT, "scripts"),
          os.path.join(RL_ROOT, "vendor", "dreamerv3-torch")):
    if p not in sys.path:
        sys.path.insert(0, p)

KEEP = os.path.join(RL_ROOT, "runs/stage2_oschersleben/KEEP/KEEP_oscher_lapbest16.6s_step85k_FULL.pt")
SOCHI_CL = os.path.join(TREX, "assets", "maps", "SOCHI_centerline.csv")


def load_centerline():
    cl = np.loadtxt(SOCHI_CL, delimiter=",", skiprows=1)   # s,x,y,tx,ty
    return cl[:, 0], cl[:, 1:3], cl[:, 3:5], float(cl[-1, 0])


def main():
    ap = argparse.ArgumentParser(description="SOCHI 센터라인 랜덤 스폰 수집 (P3)")
    ap.add_argument("--ckpt", default=KEEP, help="수집 정책(기본: KEEP Dreamer FULL)")
    ap.add_argument("--v_max", type=float, default=20.0)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--out", default=os.path.join(TREX, "runs/demos_sochi/cap20_sochi_rc"),
                    help="폴더명은 cap20_* 규약 필수(조화 파싱이 cap 접두에서 v_max를 읽음)")
    ap.add_argument("--seed", type=int, default=101, help="스폰 RNG(cap20_rc와 동일 관행)")
    ap.add_argument("--lateral", type=float, default=0.0, help="스폰 좌우 offset(m). 0=센터라인 위")
    ap.add_argument("--no-save-complete", action="store_true",
                    help="지정 시 완주 폐기(기본: 완주도 저장 — SOCHI 완주는 귀중)")
    ap.add_argument("--max_env_steps", type=int, default=None)
    args = ap.parse_args()

    # ★SOCHI 주입은 env 생성 전에
    from sochi_patch import ensure_sochi
    ensure_sochi()
    import tools
    from eval_gate import build_config, load_agent
    from collect_crash_data import collect_episode

    ckpt = pathlib.Path(args.ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_complete = not args.no_save_complete

    s_arr, xy, tang, L = load_centerline()
    rng = np.random.default_rng(args.seed)

    # stochastic rollout 규약(collect_crash_data/rc 수집기와 동일)
    config = build_config("f1tenth_SOCHI")
    config.eval_state_mean = False
    config.v_max = args.v_max
    config.device = "cpu"
    config.envs = 1
    config.parallel = False
    if args.max_env_steps is not None:
        config.time_limit = args.max_env_steps

    print(f"[sochi-rc] ckpt={ckpt.name} v_max={args.v_max} episodes={args.episodes} "
          f"seed={args.seed} save_complete={save_complete} L={L:.1f}m out={out_dir}", flush=True)
    agent, env = load_agent(config, ckpt)

    def collect_policy(obs, reset, state=None):
        return agent._policy(obs, state, training=True)

    def spawn_pose():
        s = float(rng.uniform(0.0, L))
        i = int(np.argmin(np.abs(s_arr - s)))
        x, y = float(xy[i, 0]), float(xy[i, 1])
        head = float(np.arctan2(tang[i, 1], tang[i, 0]))
        if args.lateral > 0.0:
            off = float(rng.uniform(-args.lateral, args.lateral))
            x += off * -np.sin(head)
            y += off * np.cos(head)
        return np.array([x, y, head], dtype=np.float32), s

    n_collision = n_complete = 0
    n_other = {}
    crash_s = []   # 충돌 ep 스폰 s 분포(커버리지 로그)

    try:
        for ep in range(args.episodes):
            pose, s_spawn = spawn_pose()
            cache, ep_id, cause, length = collect_episode(
                collect_policy, env, args.v_max, reset_options={"pose": pose})
            saved = False
            if cause == "collision":
                tools.save_episodes(out_dir, {ep_id: cache[ep_id]})
                n_collision += 1
                crash_s.append(s_spawn)
                saved = True
            elif cause == "lap_complete":
                n_complete += 1
                if save_complete:
                    tools.save_episodes(out_dir, {ep_id: cache[ep_id]})
                    saved = True
                    print(f"[sochi-rc] ★SOCHI 완주 에피소드 저장! len={length}", flush=True)
            else:
                n_other[str(cause)] = n_other.get(str(cause), 0) + 1
            del cache
            if (ep + 1) % 10 == 0:
                print(f"[sochi-rc] ep {ep+1}/{args.episodes}: cause={cause} len={length} "
                      f"saved={saved} (collision={n_collision} complete={n_complete})", flush=True)
            if n_collision > 0 and n_collision % 100 == 0 and saved:
                a = np.array(crash_s)
                hist, _ = np.histogram(a, bins=10, range=(0, L))
                print(f"[sochi-rc 커버리지] 충돌 {n_collision}개 스폰 s 10분위 분포: {hist.tolist()}",
                      flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass

    n_saved = n_collision + (n_complete if save_complete else 0)
    print("\n========== sochi-rc 수집 결과 ==========", flush=True)
    print(f"시도={args.episodes} 충돌저장={n_collision} 완주={'저장' if save_complete else '폐기'}"
          f"={n_complete} 기타폐기={n_other} 총저장={n_saved}", flush=True)
    print(f"out={out_dir}", flush=True)
    print("========================================", flush=True)


if __name__ == "__main__":
    main()
