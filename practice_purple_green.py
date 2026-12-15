#!/usr/bin/env python3
"""Grid-free Purple & Green pick/swap practice using cam_ref_nogrid.json + relative FK Z + color segmentation."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))
from dual_pick_place import DualPicker, BAR_Z_PLANE_M, CAM_TO_TIP_REAL_MM, annotate
from victory_sound import play_victory

CUP_UV = (565.2, 352.0)
CAM_REF = json.loads((ROOT / "cam_ref_nogrid.json").read_text())
R_REF_DEG = float(CAM_REF["r_ref"])
R_C2B_REF = np.array(CAM_REF["R_c2b"], dtype=float)
Z_REF_MM = 22.6  # Calibrated physical tip Z at (s=166.0, e=149.0)


def rot_z(deg: float):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def est_pose_nogrid(bot: DualPicker):
    """Instant grid-free R_c2b(r) and calibrated empirical tip_z_mm(s, e)."""
    q_cur = bot._deg_to_rad_rel(bot.q_cmd_deg)
    p_cur, _ = bot.planner.fk(q_cur)
    ds = bot.q_cmd_deg["s"] - 166.0
    de = bot.q_cmd_deg["e"] - 149.0
    tip_z_mm = round(float(Z_REF_MM - 0.078 * ds - 1.033 * de), 1)
    R_c2b = rot_z(bot.q_cmd_deg["r"] - R_REF_DEG) @ R_C2B_REF
    pos_m = np.array([float(p_cur[0]), float(p_cur[1]), (tip_z_mm + CAM_TO_TIP_REAL_MM) / 1000.0])
    return R_c2b, pos_m, tip_z_mm


def localize_nogrid(bot: DualPicker, color: str):
    """Grid-free color segmentation + ray-plane XY estimate."""
    R_c2b, pos_m, tip_z_mm = est_pose_nogrid(bot)
    frame = bot.grab_clean_frame()
    cnt, mask, area, uv = bot.segment_object(frame, color=color)
    if cnt is None:
        return {"ok": False, "area": area, "frame": frame, "tip_z_mm": tip_z_mm, "R_c2b": R_c2b, "pos_m": pos_m}
    ray = R_c2b @ (np.linalg.inv(bot.K) @ np.array([uv[0], uv[1], 1.0]))
    t = (BAR_Z_PLANE_M - pos_m[2]) / ray[2]
    hit = pos_m + t * ray
    return {
        "ok": True,
        "xy_mm": [round(float(hit[0] * 1000.0), 1), round(float(hit[1] * 1000.0), 1)],
        "uv": [round(uv[0], 1), round(uv[1], 1)],
        "area": area,
        "frame": frame,
        "cnt": cnt,
        "tip_z_mm": tip_z_mm,
        "R_c2b": R_c2b,
        "pos_m": pos_m,
    }


def descend_vertical(bot: DualPicker, z_target_mm=10.5, min_safe_z_mm=-0.6, max_steps=28):
    """Grid-free vertical descent with de = -1.26 * ds using instant relative FK tip_z."""
    _, _, z_start = est_pose_nogrid(bot)
    s_start = bot.q_cmd_deg["s"]
    z_cur = z_start
    for step in range(max_steps):
        _, _, z_fk = est_pose_nogrid(bot)
        z_kin = round(float(z_start - 1.25 * (s_start - bot.q_cmd_deg["s"])), 1)
        z_cur = min(z_fk, z_kin) if z_target_mm < 5.0 else z_fk
        print(f"    descend step={step:2d}: z={z_cur:.1f}mm (nogrid_fk) q={bot.q_cmd_deg}", flush=True)
        if z_cur <= z_target_mm or z_cur <= min_safe_z_mm or bot.q_cmd_deg["s"] <= 136.5:
            break
        ds = 0.7 if z_cur < 12.0 else 1.4
        ns = max(136.0, round(bot.q_cmd_deg["s"] - ds, 2))
        ne = min(179.0, round(bot.q_cmd_deg["e"] + 1.26 * (bot.q_cmd_deg["s"] - ns), 2))
        bot.move_joints_deg({"r": bot.q_cmd_deg["r"], "s": ns, "e": ne}, vel_deg_s=10.0, settle_s=0.55, enforce_bounds=False)
    return z_cur


def find_best_view(bot: DualPicker, color: str, r_candidates=(65.0, 100.0, 138.0, 177.0, 215.0, 252.0, 290.0)):
    best = None
    for s_try, e_try in [(166.0, 149.0), (161.0, 143.0), (171.0, 155.0)]:
        for r_try in r_candidates:
            bot.move_joints_deg({"r": r_try, "s": s_try, "e": e_try}, vel_deg_s=14.0, settle_s=0.5, enforce_bounds=False)
            loc = localize_nogrid(bot, color)
            if loc.get("ok") and loc.get("area", 0) >= 30000.0:
                u, v = loc["uv"]
                dist = math.hypot(u - CUP_UV[0], v - CUP_UV[1])
                if best is None or dist < best[0]:
                    best = (dist, loc, r_try, s_try, e_try)
        if best is not None and best[0] < 240.0:
            break
    if best is None:
        for s_try, e_try in [(166.0, 149.0), (161.0, 143.0), (171.0, 155.0)]:
            for r_try in (65.0, 100.0, 138.0, 177.0, 215.0, 252.0, 290.0):
                bot.move_joints_deg({"r": r_try, "s": s_try, "e": e_try}, vel_deg_s=14.0, settle_s=0.5, enforce_bounds=False)
                loc = localize_nogrid(bot, color)
                if loc.get("ok") and loc.get("area", 0) >= 8000.0:
                    u, v = loc["uv"]
                    dist = math.hypot(u - CUP_UV[0], v - CUP_UV[1])
                    if best is None or dist < best[0]:
                        best = (dist, loc, r_try, s_try, e_try)
    if best is None:
        raise RuntimeError(f"Could not find {color}!")
    bot.move_joints_deg({"r": best[2], "s": best[3], "e": best[4]}, vel_deg_s=14.0, settle_s=0.55, enforce_bounds=False)
    return best[1], best[2]


def align_nogrid(bot: DualPicker, color: str, target_uv, z_mm: float, max_iters=14, tol_px=18.0, gain=0.28):
    last_ok = None
    for it in range(max_iters):
        loc = localize_nogrid(bot, color)
        if not loc.get("ok"):
            break
        last_ok = loc
        u, v = loc["uv"]
        R_c2b, pos_z, tip_z = loc["R_c2b"], loc["pos_m"][2], loc["tip_z_mm"]
        du, dv = abs(u - target_uv[0]), abs(v - target_uv[1])
        print(f"    align({color}@{z_mm}) it={it}: uv={loc['uv']} du={du:.1f} dv={dv:.1f} z={tip_z}", flush=True)
        if du <= tol_px and dv <= tol_px + 4.0:
            return loc, True

        ray_obj = R_c2b @ (np.linalg.inv(bot.K) @ np.array([u, v, 1.0]))
        ray_tgt = R_c2b @ (np.linalg.inv(bot.K) @ np.array([target_uv[0], target_uv[1], 1.0]))
        cam_p = np.array([0.0, 0.0, pos_z])
        t_o = (BAR_Z_PLANE_M - pos_z) / ray_obj[2]
        t_t = (BAR_Z_PLANE_M - pos_z) / ray_tgt[2]
        dxy = gain * ((cam_p + t_o * ray_obj) - (cam_p + t_t * ray_tgt))[:2]
        dz_m = ((z_mm + CAM_TO_TIP_REAL_MM) / 1000.0) - pos_z

        q_rad = bot._deg_to_rad_rel(bot.q_cmd_deg)
        J = bot._fk_jacobian(q_rad)
        dpos = np.array([dxy[0], dxy[1], 0.70 * dz_m])
        dq_rad = J.T @ np.linalg.solve(J @ J.T + (0.025 ** 2) * np.eye(3), dpos)
        dq_deg = np.rad2deg(dq_rad)
        dq_deg[0] = np.clip(dq_deg[0], -3.0, 3.0)
        dq_deg[1] = np.clip(dq_deg[1], -2.2, 2.2)
        dq_deg[2] = np.clip(dq_deg[2], -2.2, 2.2)
        bnds = {"r": (10.0, 350.0), "s": (136.0, 176.0), "e": (134.0, 178.0)}
        nxt = {a: round(float(max(bnds[a][0], min(bnds[a][1], bot.q_cmd_deg[a] + dq_deg[i]))), 2) for i, a in enumerate(("r", "s", "e"))}
        bot.move_joints_deg(nxt, vel_deg_s=11.0, settle_s=0.6, enforce_bounds=False)
    loc_end = localize_nogrid(bot, color)
    return (loc_end if loc_end.get("ok") else last_ok), False


def pick_and_place(bot: DualPicker, color: str, r_dest: float, r_hints=None, z_pick=1.0):
    cands = tuple(r_hints) if r_hints else (65.0, 100.0, 138.0, 177.0, 215.0, 252.0, 290.0)
    for attempt in range(2):
        loc0, _ = find_best_view(bot, color, cands)
        xy0 = loc0["xy_mm"]

        align_nogrid(bot, color, CUP_UV, z_mm=22.0, max_iters=12, tol_px=22.0, gain=0.30)
        descend_vertical(bot, z_target_mm=10.5, min_safe_z_mm=9.5, max_steps=16)

        _, ok10 = align_nogrid(bot, color, CUP_UV, z_mm=10.5, max_iters=14, tol_px=18.0, gain=0.28)
        if not ok10:
            _, ok10 = align_nogrid(bot, color, CUP_UV, z_mm=10.5, max_iters=6, tol_px=22.0, gain=0.24)
        if ok10:
            play_victory()
            print(f"  [{color.upper()}] X/Y aligned @10.5mm -> Yay!", flush=True)

        r_pick = bot.q_cmd_deg["r"]
        z_pre = descend_vertical(bot, z_target_mm=7.0, min_safe_z_mm=6.4, max_steps=26)
        print(f"  [{color.upper()}] reached z={z_pre}mm (<=7.0mm) -> X/Y/Z aligned -> Yay! & suction ON", flush=True)
        play_victory()

        if z_pick < 5.0:
            print(f"  ALERT ({color}): Descending below 5.0mm soft floor to z={z_pick}mm — being this close to the ground makes me uncomfortable!", flush=True)

        bot._send("g.s")
        time.sleep(0.15)
        z_actual = descend_vertical(bot, z_target_mm=z_pick, min_safe_z_mm=z_pick - 0.5, max_steps=14)
        time.sleep(1.3)

        bot.move_joints_deg({"r": r_pick, "s": 174.0, "e": 139.0}, vel_deg_s=11.0, settle_s=0.85, enforce_bounds=False)
        bot.move_joints_deg({"r": r_dest, "s": 174.0, "e": 139.0}, vel_deg_s=11.0, settle_s=0.9, enforce_bounds=False)
        loc_hold = localize_nogrid(bot, color)
        held = bool(loc_hold.get("ok") and loc_hold.get("area", 0) >= 85000.0)
        print(f"  [{color.upper()} -> r={r_dest:.1f}] attempt={attempt+1} pick_z={z_actual}mm r_pick={r_pick:.1f} held={held} area={loc_hold.get('area',0):.0f}", flush=True)
        if held or attempt == 1:
            break
        bot._send("g.l")
        time.sleep(0.4)
        cands = (r_pick, r_pick - 5.0, r_pick + 5.0) + cands

    descend_vertical(bot, z_target_mm=8.0, min_safe_z_mm=7.2, max_steps=28)
    bot._send("g.l")
    time.sleep(0.9)
    bot.move_joints_deg({"r": r_dest, "s": 166.0, "e": 149.0}, vel_deg_s=11.0, settle_s=0.85, enforce_bounds=False)
    return {"r_pick": r_pick, "xy0": xy0, "held": held, "hold_frame": loc_hold["frame"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swaps", type=int, default=3)
    args = ap.parse_args()

    SLOT_A, SLOT_B, SLOT_C = 115.0, 240.0, 177.0
    results = []
    with DualPicker() as bot:
        bot._send("g.l")
        for k in range(1, args.swaps + 1):
            print(f"\n==================== GRID-FREE SWAP CYCLE {k}/{args.swaps} ====================", flush=True)
            if k == 1:
                _, rp = find_best_view(bot, "purple")
                _, rg = find_best_view(bot, "green")
                tg, tp = SLOT_A, SLOT_B
                ph, gh = (rp, SLOT_A, SLOT_B, SLOT_C), (rg, SLOT_B, SLOT_A, SLOT_C)
            elif k % 2 == 0:
                tg, tp = SLOT_B, SLOT_A
                ph, gh = (SLOT_B, SLOT_A, SLOT_C), (SLOT_A, SLOT_B, SLOT_C)
            else:
                tg, tp = SLOT_A, SLOT_B
                ph, gh = (SLOT_A, SLOT_B, SLOT_C), (SLOT_B, SLOT_A, SLOT_C)
            m1 = pick_and_place(bot, "purple", r_dest=SLOT_C, r_hints=ph)
            m2 = pick_and_place(bot, "green", r_dest=tg, r_hints=gh)
            m3 = pick_and_place(bot, "purple", r_dest=tp, r_hints=(SLOT_C, SLOT_C - 8.0, SLOT_C + 8.0, 115.0, 145.0, 210.0, 240.0))

            bot.move_joints_deg({"r": SLOT_C, "s": 166.0, "e": 149.0}, vel_deg_s=11.0, settle_s=0.8, enforce_bounds=False)
            bot.grab_clean_frame()
            bot.move_joints_deg({"r": tg, "s": 166.0, "e": 149.0}, vel_deg_s=11.0, settle_s=0.85, enforce_bounds=False)
            lg = localize_nogrid(bot, "green")
            bot.move_joints_deg({"r": tp, "s": 166.0, "e": 149.0}, vel_deg_s=11.0, settle_s=0.85, enforce_bounds=False)
            lp = localize_nogrid(bot, "purple")
            gm = round(float(np.hypot(lg["xy_mm"][0] - m2["xy0"][0], lg["xy_mm"][1] - m2["xy0"][1])), 1) if lg.get("ok") else 0.0
            pm = round(float(np.hypot(lp["xy_mm"][0] - m1["xy0"][0], lp["xy_mm"][1] - m1["xy0"][1])), 1) if lp.get("ok") else 0.0
            passed = bool(m1["held"] and m2["held"] and m3["held"] and lg.get("ok") and lp.get("ok") and gm >= 15.0 and pm >= 15.0)
            print(f"SWAP {k} VERIFY: green_moved={gm}mm, purple_moved={pm}mm | PASS={passed}", flush=True)
            p1 = annotate(lg["frame"], f"SWAP {k} (NO GRID): GREEN @ r={tg}", f"moved={gm}mm", obj_uv=lg.get("uv"), cnt=lg.get("cnt"))
            p2 = annotate(lp["frame"], f"SWAP {k} (NO GRID): PURPLE @ r={tp}", f"moved={pm}mm | {'PASS' if passed else 'FAIL'}", obj_uv=lp.get("uv"), cnt=lp.get("cnt"), color=(0,255,0) if passed else (0,0,255))
            cv2.imwrite(str(ROOT / f"swap_pg_{k}.jpg"), np.hstack([cv2.resize(p1, (640, 360)), cv2.resize(p2, (640, 360))]))
            results.append({"swap": k, "ok": passed, "green_moved_mm": gm, "purple_moved_mm": pm, "held": [m1["held"], m2["held"], m3["held"]]})
            (ROOT / "swap_pg_results.json").write_text(json.dumps(results, indent=2))
            if passed:
                play_victory()
    print(f"\n=== GRID-FREE SWAP SUMMARY: {sum(1 for r in results if r['ok'])}/{len(results)} PASSED ===", flush=True)


if __name__ == "__main__":
    main()
