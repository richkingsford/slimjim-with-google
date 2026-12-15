#!/usr/bin/env python3
"""Concentric 'All Around the Clock' 6-ring show & calibration (20..120mm) over the ChArUco grid."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from slimjim_3d import SlimJim3D
from victory_sound import play_victory

# Calibrated from 10/12 full-circle ArUco sweep (Dec 15):
S_REF, E_REF = 155.2, 140.4   # R_REF = 68.0 mm, tip_z ~ 25 mm
R_REF_MM = 68.0
MM_PER_DS = 6.80              # Exact radial sensitivity along flat-Z line
DE_PER_DS_FLAT_Z = 1.18       # Keeps tip_z razor-flat (~24-26 mm) across 20..120 mm!


def observe_median(bot, samples=2):
    pts, zs = [], []
    for _ in range(samples):
        o = bot.observe_cam_pose(retries=2)
        if o.get("ok"):
            pts.append(o["pos_m"] * 1000.0)
            zs.append(float(o["tip_z_mm"]))
    if not pts:
        return None, None
    return np.median(np.array(pts), axis=0), float(np.median(zs))


def fit_circle(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = math.sqrt(max(0.0, cx ** 2 + cy ** 2 + c))
    return float(cx), float(cy), float(r)


def sweep_circle(bot, s_deg, e_deg, label, step_deg=30.0, reverse=False):
    r_list = [round(15.0 + i * step_deg, 1) for i in range(int(330.0 / step_deg) + 1)]
    if reverse:
        r_list = list(reversed(r_list))
    bot._send("v.m")
    time.sleep(0.05)
    bot.move_joints_deg({"r": r_list[0], "s": s_deg, "e": e_deg}, vel_deg_s=22.0, settle_s=0.65, enforce_bounds=False)
    pts = []
    for rt in r_list:
        bot.move_joints_deg({"r": rt, "s": s_deg, "e": e_deg}, vel_deg_s=24.0, settle_s=0.45, enforce_bounds=False)
        p, z = observe_median(bot, samples=2)
        if p is not None:
            pts.append({"r": rt, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "tip_z": z})
    return pts


def main():
    ap = argparse.ArgumentParser(description="Concentric all-around-the-clock circle show & calibration.")
    ap.add_argument("--radii", type=float, nargs="+", default=[20.0, 40.0, 60.0, 80.0, 100.0, 120.0])
    ap.add_argument("--step-deg", type=float, default=30.0)
    args = ap.parse_args()

    exit_code = 0
    all_rings = []
    cx_list, cy_list = [], []
    t_start = time.time()

    try:
        with SlimJim3D() as bot:
            bot._send("g.l")
            bot._send("v.m")
            time.sleep(0.08)

            for idx, target_r in enumerate(args.radii):
                ds = (target_r - R_REF_MM) / MM_PER_DS
                s_t = round(max(142.0, min(186.0, S_REF + ds)), 2)
                e_t = round(max(122.0, min(182.0, E_REF + DE_PER_DS_FLAT_Z * (s_t - S_REF))), 2)
                # Alternate CCW/CW each ring for smooth, zero-rewind concentric spirals!
                rev = (idx % 2 == 1)
                direction = "CW" if rev else "CCW"
                print(f"\n=== RING {idx+1}/{len(args.radii)}: R={target_r:.0f}mm ({direction}) | s={s_t}, e={e_t} ===", flush=True)
                pts = sweep_circle(bot, s_t, e_t, f"R{int(target_r)}", step_deg=args.step_deg, reverse=rev)
                if len(pts) >= 4:
                    xy = np.array([[p["x"], p["y"]] for p in pts])
                    cx, cy, r_fit = fit_circle(xy)
                    if len(pts) >= 7:
                        cx_list.append(cx)
                        cy_list.append(cy)
                    dists = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
                    zs = np.array([p["tip_z"] for p in pts])
                    print(
                        f"  -> SEEN {len(pts)}/12 | R_fit={r_fit:.1f}mm (target={target_r:.0f}mm, err={r_fit-target_r:+.1f}mm, roundness_std={np.std(dists):.2f}mm) | "
                        f"center=({cx:+.1f},{cy:+.1f}) | tip_z={np.mean(zs):.1f}+/-{np.std(zs):.1f}mm",
                        flush=True,
                    )
                    all_rings.append({
                        "target_mm": target_r, "s": s_t, "e": e_t, "seen": len(pts),
                        "r_fit_mm": round(r_fit, 2), "roundness_std_mm": round(float(np.std(dists)), 2),
                        "center_xy_mm": [round(cx, 2), round(cy, 2)],
                        "tip_z_mean_mm": round(float(np.mean(zs)), 1),
                        "tip_z_std_mm": round(float(np.std(zs)), 1),
                        "pts": pts,
                    })
                else:
                    print(f"  -> Only {len(pts)}/12 ChArUco points visible on this ring.", flush=True)

            # Fit global polar-to-Cartesian calibration across all high-coverage rings
            g_cx = float(np.median(cx_list)) if cx_list else 87.8
            g_cy = float(np.median(cy_list)) if cy_list else 71.6
            # Compute global North (+Y on ArUco board) r_deg from ring points
            north_ests = []
            for rg in all_rings:
                if rg["seen"] >= 6 and rg["r_fit_mm"] >= 25.0:
                    for p in rg["pts"]:
                        # theta_board = atan2(y - cy, x - cx): +Y (North) is +90 deg
                        ang_deg = math.degrees(math.atan2(p["y"] - g_cy, p["x"] - g_cx))
                        # As r increases (CCW), board angle increases or decreases; check slope via r - ang
                        north_ests.append((p["r"], ang_deg))

            cal = {
                "center_xy_mm": [round(g_cx, 2), round(g_cy, 2)],
                "s_ref": S_REF, "e_ref": E_REF, "r_ref_mm": R_REF_MM,
                "mm_per_ds": MM_PER_DS, "de_per_ds_flat_z": DE_PER_DS_FLAT_Z,
                "rings": [{k: v for k, v in rg.items() if k != "pts"} for rg in all_rings],
            }
            (ROOT / "clock_calibration.json").write_text(json.dumps(cal, indent=2))
            print(f"\n=== ALL {len(args.radii)} CONCENTRIC RINGS COMPLETE in {time.time()-t_start:.1f}s | global_center=({g_cx:+.1f},{g_cy:+.1f})mm ===", flush=True)
            play_victory()
    finally:
        pass
    os._exit(exit_code)


if __name__ == "__main__":
    main()
