#!/usr/bin/env python3
"""Gemini Robotics-ER 2 powered pick-and-place skill for SlimJim."""
import argparse
import math
import os
import pathlib
import sys
import time
import cv2
import numpy as np

ROOT = pathlib.Path("/home/rich/Slim Jim with Google")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from argon_brain import ArgonBrain
from dual_pick_place import BAR_Z_PLANE_M, CAM_TO_TIP_REAL_MM, annotate
from practice_purple_green import R_REF_DEG, R_C2B_REF
from straight_pick_skill import LOG_DIR, open_picker, save_state
from victory_sound import play_victory

CUP_TRUE = (480.0, 432.0)

TARGET_DESCS = {
    "white": "the white square block on the wooden table",
    "red": "the pink/red square foam block on the wooden table",
    "purple": "the purple block on the wooden table",
    "green": "the green block on the wooden table",
}


def move_ud(bot, z_target_mm, vel=10.0, settle=0.50, s_min=134.0, e_max=194.0, ds_per_de=-0.867):
    s_cur, e_cur = bot.q_cmd_deg["s"], bot.q_cmd_deg["e"]
    z_cur = 22.6 - 0.078 * (s_cur - 166.0) - 1.033 * (e_cur - 149.0)
    dz = z_cur - z_target_mm
    if abs(dz) <= 0.2:
        return
    de = dz / (1.033 + 0.078 * ds_per_de)
    ne = round(max(134.0, min(e_max, e_cur + de)), 2)
    de_act = ne - e_cur
    ns = round(max(s_min, min(176.0, s_cur + ds_per_de * de_act)), 2)
    bot.move_joints_deg({"r": bot.q_cmd_deg["r"], "s": ns, "e": ne}, vel_deg_s=vel, settle_s=settle, enforce_bounds=False)


def align_er2(bot, brain, color, z_mm=16.0, max_iters=6, tol_px=24.0):
    """Closed-loop alignment using Gemini Robotics-ER 2 2D pointing with true v.s settle."""
    desc = TARGET_DESCS[color]
    aligned = False
    last_res = None
    last_frame = None
    for it in range(max_iters):
        f = bot.grab_clean_frame()
        res = brain.locate_block(f, desc)
        last_res, last_frame = res, f
        if not res["visible"] or res["block_uv"] is None:
            print(f"  [ER2] it={it}: NOT VISIBLE ({res['note']}) @ {bot.q_cmd_deg}", flush=True)
            break
        u, v = res["block_uv"]
        du = abs(u - CUP_TRUE[0])
        dv = abs(v - CUP_TRUE[1])
        print(f"  [ER2] it={it}: q={bot.q_cmd_deg} block=({u:.1f},{v:.1f}) du={du:.1f} dv={dv:.1f} ({res['latency_s']}s) {res['note']}", flush=True)
        if (du <= tol_px and dv <= tol_px) or (res["aligned"] and du <= 36.0 and dv <= 36.0):
            aligned = True
            break
        pos_z = (z_mm + CAM_TO_TIP_REAL_MM) / 1000.0
        ray_obj = R_C2B_REF @ (np.linalg.inv(bot.K) @ np.array([u, v, 1.0]))
        ray_tgt = R_C2B_REF @ (np.linalg.inv(bot.K) @ np.array([CUP_TRUE[0], CUP_TRUE[1], 1.0]))
        cam_p = np.array([0.0, 0.0, pos_z])
        t_o = (BAR_Z_PLANE_M - pos_z) / ray_obj[2]
        t_t = (BAR_Z_PLANE_M - pos_z) / ray_tgt[2]
        dxy = 0.55 * ((cam_p + t_o * ray_obj) - (cam_p + t_t * ray_tgt))[:2]
        z_cur = 22.6 - 0.078 * (bot.q_cmd_deg["s"] - 166.0) - 1.033 * (bot.q_cmd_deg["e"] - 149.0)
        dz_m = (z_mm - z_cur) / 1000.0
        q_inv = bot._deg_to_rad_rel({"r": R_REF_DEG, "s": bot.q_cmd_deg["s"], "e": bot.q_cmd_deg["e"]})
        J = bot._fk_jacobian(q_inv)
        dq_deg = np.rad2deg(J.T @ np.linalg.solve(J @ J.T + (0.025 ** 2) * np.eye(3), np.array([dxy[0], dxy[1], 0.8 * dz_m])))
        dq_deg[0] = np.clip(dq_deg[0], -5.0, 5.0)
        dq_deg[1] = np.clip(dq_deg[1], -3.5, 3.5)
        dq_deg[2] = np.clip(dq_deg[2], -3.0, 3.0)
        nr = round(max(0.0, min(359.5, bot.q_cmd_deg["r"] + float(dq_deg[0]))), 2)
        ns = round(max(145.0, min(172.0, bot.q_cmd_deg["s"] + float(dq_deg[1]))), 2)
        ne = round(max(145.0, min(162.0, bot.q_cmd_deg["e"] + float(dq_deg[2]))), 2)
        bot.move_joints_deg({"r": nr, "s": ns, "e": ne}, vel_deg_s=10.0, settle_s=0.45, enforce_bounds=False)
    return aligned, last_res, last_frame


def main():
    ap = argparse.ArgumentParser(description="Gemini Robotics-ER 2 pick-and-place.")
    ap.add_argument("--color", default="white", choices=list(TARGET_DESCS.keys()))
    ap.add_argument("--r", type=float, default=None, help="Optional target r angle before aligning.")
    ap.add_argument("--stage-only", action="store_true", help="Align and chime for confirmation without sucking.")
    ap.add_argument("--press-z", type=float, default=-17.5, help="Straight-down press z_mm.")
    ap.add_argument("--hop", type=float, default=30.0, help="Verification rotation delta (deg).")
    args = ap.parse_args()

    brain = ArgonBrain()
    bot = open_picker()
    exit_code = 0
    try:
        bot._send("g.l")
        if args.r is not None:
            bot._send("v.m"); time.sleep(0.05)
            bot.move_joints_deg({"r": float(args.r), "s": 158.0, "e": 156.0}, vel_deg_s=70.0, settle_s=0.90, enforce_bounds=False)
        bot._send("v.s"); time.sleep(0.08)
        bot.move_joints_deg({"r": bot.q_cmd_deg["r"], "s": 158.0, "e": 156.0}, vel_deg_s=10.0, settle_s=0.50, enforce_bounds=False)

        aligned, res, frame = align_er2(bot, brain, args.color)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        vis = annotate(
            frame,
            f"ER2 STAGE ({args.color}) r={bot.q_cmd_deg['r']:.1f} aligned={aligned}",
            f"uv={res['block_uv']} {res['note']}" if res else "no res",
            cup_uv=CUP_TRUE,
            obj_uv=res["block_uv"] if res else None,
            color=(0, 255, 0) if aligned else (0, 0, 255),
        )
        stage_path = LOG_DIR / f"er2_stage_{args.color}.jpg"
        cv2.imwrite(str(stage_path), vis)
        print(f"STAGED {args.color}: aligned={aligned} q={bot.q_cmd_deg} img={stage_path}", flush=True)

        if not aligned:
            exit_code = 2
            return

        play_victory()
        if args.stage_only:
            return

        r_pick = bot.q_cmd_deg["r"]
        print(f"ALERT ({args.color}): Suction ON @0mm, straight down to {args.press_z}mm (below 5mm soft floor).", flush=True)
        move_ud(bot, 0.0, vel=10.0, settle=0.45)
        bot._send("g.s"); time.sleep(0.25)
        move_ud(bot, args.press_z, vel=10.0, settle=0.55)
        print("PRESSED AT:", bot.q_cmd_deg, flush=True)
        time.sleep(0.95)

        move_ud(bot, 24.0, vel=10.0, settle=0.65)
        r_chk = round((r_pick + args.hop) % 360.0, 1)
        if r_chk >= 358.0: r_chk = 358.0
        bot._send("v.m"); time.sleep(0.05)
        bot.move_joints_deg({"r": r_chk, "s": bot.q_cmd_deg["s"], "e": bot.q_cmd_deg["e"]}, vel_deg_s=70.0, settle_s=0.70, enforce_bounds=False)
        bot._send("v.s"); time.sleep(0.08)

        fc = bot.grab_clean_frame()
        hres = brain.check_held(fc, TARGET_DESCS[args.color])
        print(f"ER2 HELD CHECK @ r={r_chk}: {hres}", flush=True)
        vis_h = annotate(fc, f"ER2 HELD ({args.color}) r={r_chk} held={hres['held']}", hres["note"],
                         cup_uv=CUP_TRUE, color=(0, 255, 0) if hres["held"] else (0, 0, 255))
        cv2.imwrite(str(LOG_DIR / f"er2_held_{args.color}.jpg"), vis_h)
        if hres["held"]:
            play_victory()
            move_ud(bot, 7.0, vel=10.0, settle=0.50)
            bot._send("g.l"); time.sleep(0.30)
            move_ud(bot, 24.0, vel=10.0, settle=0.50)
        else:
            bot._send("g.l"); time.sleep(0.25)
            exit_code = 3
    except Exception:
        import traceback; traceback.print_exc(); exit_code = 1
    finally:
        save_state(bot)
        try: bot._send("g.l")
        except Exception: pass
        bot.link.close()
        os._exit(exit_code)


if __name__ == "__main__":
    main()
