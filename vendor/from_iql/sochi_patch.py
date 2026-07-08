"""sochi_patch.py — TRACK_CONFIGS["SOCHI"] 런타임 주입 (f1tenth_TREX M5-pre).

★ monkey-patch 선언: f1tenth_RL_project는 읽기 전용이므로 파일을 한 줄도 수정하지 않고,
  eval 프로세스 안에서 `dreamer_f1tenth.envs.f1tenth_env` 모듈을 import 한 뒤
  TRACK_CONFIGS dict에 "SOCHI" 항목을 **메모리에서만** 추가한다(plan/003 §7-3).
  make_env(config.task="f1tenth_SOCHI") → 어댑터 trackname="SOCHI" → 이 항목 조회.

값의 출처(전부 TREX 산출물·실측 — implementation/004 §5):
  default_pose  = (-36.5229, -23.1792, 2.6913)  ← 트랙 리본 CC(링형) max-clearance 1.42m 지점,
                  yaw = 스켈레톤 접선 PCA. scripts/extract_centerline.py START_POSES와 동일값.
  centerline    = f1tenth_TREX/assets/maps/SOCHI_centerline.csv (L_track=492.19m, 4947pts)
  R_lap         = 175.0  ← Oschersleben 규칙(≈ L_track의 36%: 492.19×0.36≈177) 준용.
                  ※평가 지표(lap_complete·랩타임)에는 영향 없음(보상 크기만) — 기록용 일관성.
"""
import os
import sys

RL_ROOT = "/home/dlacksdn/f1tenth_RL_project"
SOCHI_POSE = (-36.5229, -23.1792, 2.6913)
SOCHI_CENTERLINE = "/home/dlacksdn/f1tenth_TREX/assets/maps/SOCHI_centerline.csv"
SOCHI_L_TRACK = 492.19
SOCHI_R_LAP = 175.0


def ensure_sochi():
    """TRACK_CONFIGS에 SOCHI 주입(멱등). eval에서 make_env 호출 **전에** 부를 것."""
    if RL_ROOT not in sys.path:
        sys.path.insert(0, RL_ROOT)
    import numpy as np
    import dreamer_f1tenth.envs.f1tenth_env as fenv   # RL_project 모듈(무수정, 메모리 주입만)
    if "SOCHI" in fenv.TRACK_CONFIGS:
        return
    if not os.path.exists(SOCHI_CENTERLINE):
        raise FileNotFoundError(f"SOCHI centerline 없음: {SOCHI_CENTERLINE} "
                                "(scripts/extract_centerline.py --maps SOCHI 먼저 실행)")
    fenv.TRACK_CONFIGS["SOCHI"] = {
        "map_path": os.path.join(fenv._PKG_MAPS, "SOCHI"),   # SOCHI.yaml/png 실재(pkg maps)
        "map_ext": ".png",
        "default_pose": np.array(SOCHI_POSE, dtype=np.float32),
        "L_track": SOCHI_L_TRACK,
        "R_lap": SOCHI_R_LAP,
        "centerline_csv": SOCHI_CENTERLINE,
    }
    print(f"[sochi_patch] TRACK_CONFIGS['SOCHI'] 주입 완료 (L={SOCHI_L_TRACK}m, "
          f"pose={SOCHI_POSE}) — RL_project 파일 무수정(monkey-patch)", flush=True)
