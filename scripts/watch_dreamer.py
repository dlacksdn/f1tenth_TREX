#!/usr/bin/env python3
"""scripts/watch_dreamer.py — Dreamer 정책 주행 관전 (SOCHI 지원 래퍼).

RL_project의 watch_drive.py(Dreamer 전용 관전기)를 **무수정으로 재사용**하되,
호출 전에 TRACK_CONFIGS["SOCHI"]를 메모리 주입(sochi_patch)해서 SOCHI도 돌 수 있게 한다.
인자는 watch_drive.py와 동일하게 그대로 전달된다(--ckpt/--task/--episodes/--mode/--v_max...).

사용 (RL_project venv):
  /home/dlacksdn/f1tenth_RL_project/.venv/bin/python /home/dlacksdn/f1tenth_TREX/scripts/watch_dreamer.py \
      --ckpt /home/dlacksdn/f1tenth_RL_project/runs/stage2_oschersleben/KEEP/KEEP_oscher_lapbest16.6s_step85k_FULL.pt \
      --task f1tenth_SOCHI --episodes 1
"""
import os
import sys

TREX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_ROOT = "/home/dlacksdn/f1tenth_RL_project"
for p in (os.path.join(TREX, "vendor", "from_iql"),      # sochi_patch
          os.path.join(RL_ROOT, "scripts"),               # watch_drive
          os.path.join(RL_ROOT, "vendor", "dreamerv3-torch")):
    if p not in sys.path:
        sys.path.insert(0, p)

# ① SOCHI 주입(메모리만) — watch_drive의 make_env가 같은 모듈 dict를 읽는다
from sochi_patch import ensure_sochi  # noqa: E402
ensure_sochi()

# ② watch_drive.main() 그대로 실행(인자 전달)
import watch_drive  # noqa: E402

if __name__ == "__main__":
    watch_drive.main()
