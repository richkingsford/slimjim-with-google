#!/usr/bin/env python3
"""20-trial straight down/up proof over ChArUco board (ds/de=-0.910, r strictly locked, settled median pose)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))
from slimjim_3d import SlimJim3D
from victory_sound import play_victory


def observe_median(bot, samples=3):
    pts = []
    zs = []
    for _ in range(samples):
        o = bot.observe_cam_pose(retries=2)
        if o.get("ok"):
            pts.append(o["pos_m"] * 1000.0)
            zs.append(float(o["tip_z_mm"]))
    if not pts:
        return None, None
    return np.median(np.array(pts), axis=0), round(float(np.median(zs)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--r", type=float, default=177.0)
    args = ap.parse_args()

    r_lock = round(float(args.r), 2)
    # Proven straight-down/up endpoints from Trial 5 (0.96mm dxy) & visual HI/LO verification
    q_hi = {"r": r_lock, "s": 162.0, "e": 150.0}
    q_lo = {"r": r_lock, "s": 152.0, "e": 161.0}  # ds=-10.0, de=+11.0 => ds/de = -0.909

    results = []
    exit_code = 0
    try:
        with SlimJim3D() as bot:
            bot._send("g.l")
            bot._send("v.s")
            time.sleep(0.10)

            bot.move_joints_deg(q_hi, vel_deg_s=10.0, settle_s=1.0, enforce_bounds=False)
            play_victory()
            print(f"STRAIGHT VERTICAL PROOF ({args.cycles}x) | r_lock={r_lock} | HI=(162.0,150.0) <-> LO=(152.0,161.0) | ds/de=-0.909", flush=True)

            for c in range(1, args.cycles + 1):
                tc = time.time()
                p_hi, z_hi = observe_median(bot, samples=3)

                # Straight DOWN (simultaneous s & e, r strictly locked!)
                bot.move_joints_deg(q_lo, vel_deg_s=10.0, settle_s=0.95, enforce_bounds=False)
                p_lo, z_lo = observe_median(bot, samples=3)
                if c == args.cycles:
                    for _ in range(3): f_lo = bot.q_rgb.get().getCvFrame()
                    cv2.imwrite(str(ROOT / "logs" / "practice_lo.jpg"), f_lo)

                # Straight UP back to HI (simultaneous s & e, r strictly locked!)
                bot.move_joints_deg(q_hi, vel_deg_s=10.0, settle_s=0.95, enforce_bounds=False)
                if c == args.cycles:
                    for _ in range(3): f_hi = bot.q_rgb.get().getCvFrame()
                    cv2.imwrite(str(ROOT / "logs" / "practice_hi.jpg"), f_hi)

                dz = round(z_hi - z_lo, 1) if (z_hi is not None and z_lo is not None) else None
                dxy = round(float(np.linalg.norm(p_lo[:2] - p_hi[:2])), 2) if (p_hi is not None and p_lo is not None) else None

                if dxy is not None and dz is not None and dz >= 8.0:
                    grade = "A" if dxy <= 2.0 else ("B+" if dxy <= 3.5 else ("B" if dxy <= 5.0 else "C"))
                else:
                    grade = "C" if dxy is not None else "NO_BOARD"

                dt = round(time.time() - tc, 2)
                row = {"trial": c, "z_hi": z_hi, "z_lo": z_lo, "dz_mm": dz, "dxy_mm": dxy, "grade": grade, "dt": dt, "q_hi": q_hi, "q_lo": q_lo}
                results.append(row)
                print(f"  Trial {c:2d}/{args.cycles} | dt={dt:.1f}s | z={z_hi}->{z_lo} (dz={dz}mm) | dxy={dxy}mm | GRADE={grade}", flush=True)

            (ROOT / "vertical_practice_results.json").write_text(json.dumps(results, indent=2))
            play_victory()
            valid = [r["dxy_mm"] for r in results if r["dxy_mm"] is not None]
            n_a = sum(1 for r in results if r["grade"] == "A")
            n_bp = sum(1 for r in results if r["grade"] == "B+")
            n_b = sum(1 for r in results if r["grade"] == "B")
            print(f"\n=== 20-TRIAL PROOF: A={n_a}/20, B+={n_bp}/20, B={n_b}/20 | mean_dxy={np.mean(valid):.2f}mm, median_dxy={np.median(valid):.2f}mm, max={np.max(valid):.2f}mm ===", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        os._exit(exit_code)


if __name__ == "__main__":
    main()
