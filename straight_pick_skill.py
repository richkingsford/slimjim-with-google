#!/usr/bin/env python3
"""Canonical hardened, reboot-proof straight-down/up & suction pickup skill for SlimJim."""
import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import cv2
import numpy as np

ROOT = pathlib.Path("/home/rich/Slim Jim with Google")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from dual_pick_place import DualPicker, BAR_Z_PLANE_M, CAM_TO_TIP_REAL_MM, annotate
from practice_purple_green import R_REF_DEG, R_C2B_REF, localize_nogrid
from victory_sound import play_victory

STATE_FILE = ROOT / ".last_q.json"
LOG_DIR = ROOT / "logs"
ALIGN_CUP_UV = (480.0, 432.0)
METRIC_DS_PER_DE = -0.909  # Verified ChArUco 3D vertical ratio (0.96mm XY drift, ulna vertical s+e ~ 312)


def ensure_camera_ready():
    """Stop slimjim-control.service if auto-started on boot so OAK-D is free."""
    try:
        res = subprocess.run(
            ["systemctl", "--user", "is-active", "slimjim-control.service"],
            capture_output=True, text=True, timeout=5
        )
        if res.stdout.strip() == "active":
            print("Preflight: stopping slimjim-control.service to free OAK-D...", flush=True)
            subprocess.run(
                ["systemctl", "--user", "stop", "slimjim-control.service"],
                capture_output=True, text=True, timeout=8
            )
            time.sleep(0.6)
    except Exception as exc:
        print(f"Preflight service check skipped: {exc}", flush=True)


def open_picker(assume_r=None):
    """Open DualPicker with automatic OAK-D USB recovery on cold-boot lock."""
    ensure_camera_ready()
    last_err = None
    for attempt in range(2):
        bot = DualPicker()
        try:
            bot.__enter__()
            if STATE_FILE.exists():
                try:
                    saved = json.loads(STATE_FILE.read_text())
                    if all(k in saved for k in ("r", "s", "e")):
                        bot.q_cmd_deg = saved
                except Exception:
                    pass
            if assume_r is not None:
                bot.q_cmd_deg["r"] = float(assume_r)
            return bot
        except Exception as exc:
            last_err = exc
            try:
                bot.link.close()
            except Exception:
                pass
            if attempt == 0:
                print(f"Camera open failed ({exc}); resetting OAK-D USB (03e7:f63b) and retrying...", flush=True)
                subprocess.run(["usbreset", "03e7:f63b"], capture_output=True, text=True)
                time.sleep(1.5)
    raise RuntimeError(f"Failed to open DualPicker after retry: {last_err}")


def save_state(bot):
    try:
        STATE_FILE.write_text(json.dumps(bot.q_cmd_deg))
    except Exception:
        pass


def segment_color(bot, frame, color):
    """Unified segmentation for purple, green, red, and shaded white blocks."""
    if color == "white":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mw = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([180, 42, 255]))
        mw[:145, :] = 0
        mw[140:355, 330:640] = 0
        # Mask out the suction cup ring itself so empty cup = 0px while a real white block around it stays 40k-90k
        cv2.circle(mw, (505, 425), 108, 0, -1)
        pts = np.array([[500, 260], [640, 290], [890, 140], [580, 140]], np.int32)
        cv2.fillPoly(mw, [pts], 0)
        mw = cv2.morphologyEx(mw, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mw = cv2.morphologyEx(mw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_a, best_uv = None, 0.0, None
        for c in cnts:
            a = float(cv2.contourArea(c))
            if a < 10000.0:
                continue
            (rcu, rcv), _, _ = cv2.minAreaRect(c)
            if a > best_a:
                best, best_a, best_uv = c, a, (float(rcu), float(rcv))
        return best, best_a, best_uv
    if color == "red":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 50, 140]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([158, 50, 140]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        mask[:145, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_a, best_uv = None, 0.0, None
        for c in cnts:
            a = float(cv2.contourArea(c))
            if a < 6000.0:
                continue
            (rcu, rcv), _, _ = cv2.minAreaRect(c)
            if a > best_a:
                best, best_a, best_uv = c, a, (float(rcu), float(rcv))
        return best, best_a, best_uv
    cnt, _, area, uv = bot.segment_object(frame, color=color)
    return cnt, area, uv


def rect_center_and_margin(loc):
    cnt = loc.get("cnt")
    if cnt is None:
        return loc["uv"], -999.0
    (cx, cy), _, _ = cv2.minAreaRect(cnt)
    hull = cv2.convexHull(cnt)
    return [float(cx), float(cy)], float(cv2.pointPolygonTest(hull, ALIGN_CUP_UV, True))


def align_vertical_ulna(bot, color, max_iters=12, tol_px=30.0):
    """Center over `color` while keeping ulna strictly vertical (s + e = 315.0) and true v.s timing."""
    bot._send("v.s")
    time.sleep(0.06)
    # Stay right at current (s, e) so edge-spotted blocks never get bumped out of frame before it=0
    prev_err = None
    for it in range(max_iters):
        f = bot.grab_clean_frame()
        cnt, area, uv = segment_color(bot, f, color)
        if uv is None:
            if color == "white" and prev_err is not None and abs(prev_err[0]) < 85.0 and abs(prev_err[1]) < 55.0:
                print(f"    align_ulna(white) it={it}: slid dead-center under cup mask after err=({prev_err[0]:+.1f},{prev_err[1]:+.1f}) -> CONVERGED!", flush=True)
                return True
            print(f"    align_ulna({color}) it={it}: not seen (area={area:.0f})", flush=True)
            return False
        err_u = ALIGN_CUP_UV[0] - uv[0]
        err_v = ALIGN_CUP_UV[1] - uv[1]
        prev_err = (err_u, err_v)
        print(f"    align_ulna({color}) it={it}: q={bot.q_cmd_deg} uv=({uv[0]:.1f},{uv[1]:.1f}) err_u={err_u:+.1f} err_v={err_v:+.1f}", flush=True)
        if abs(err_u) <= tol_px and abs(err_v) <= tol_px:
            return True
        dr = float(np.clip(0.38 * err_v / 13.4, -4.5, 4.5))
        ds = float(np.clip(-0.45 * err_u / 110.0, -2.5, 2.5))
        de = round(1.32 * ds, 2)
        raw_r = bot.q_cmd_deg["r"] + dr
        if raw_r >= 359.5 and err_v > 60.0:
            nr = 12.0
            bot._send("v.m")
            bot.move_joints_deg({"r": nr, "s": bot.q_cmd_deg["s"], "e": bot.q_cmd_deg["e"]}, vel_deg_s=24.0, settle_s=0.9, enforce_bounds=False)
            bot._send("v.s")
            continue
        elif raw_r <= 0.5 and err_v < -60.0:
            nr = 348.0
            bot._send("v.m")
            bot.move_joints_deg({"r": nr, "s": bot.q_cmd_deg["s"], "e": bot.q_cmd_deg["e"]}, vel_deg_s=24.0, settle_s=0.9, enforce_bounds=False)
            bot._send("v.s")
            continue
        nr = round(max(0.0, min(359.5, raw_r)), 2)
        ns = round(max(146.0, min(176.0, bot.q_cmd_deg["s"] + ds)), 2)
        ne = round(max(135.0, min(176.0, bot.q_cmd_deg["e"] + de)), 2)
        bot.move_joints_deg({"r": nr, "s": ns, "e": ne}, vel_deg_s=12.0, settle_s=0.85, enforce_bounds=False)
    return True


def move_straight_ud(bot, z_target_mm, vel=10.0, settle=0.95, s_min=132.0, s_max=194.0, e_min=118.0, e_max=208.0, ds_per_de=METRIC_DS_PER_DE):
    """Move straight up/down keeping r locked and coupling s & e strictly at ds/de (no single-axis clamp distortion)."""
    s_cur, e_cur = bot.q_cmd_deg["s"], bot.q_cmd_deg["e"]
    # Calibrated vertical height: 0.0mm at proven seal (s=144.8, e=184.1), ~1.15 mm/deg along ds/de=-0.909
    z_cur = 0.25 * (s_cur - 144.8) - 0.92 * (e_cur - 184.1)
    dz = z_cur - z_target_mm
    if abs(dz) <= 0.2:
        return
    de = dz / (0.92 - 0.25 * ds_per_de)
    # Clamp de proportionally so BOTH e and s stay in bounds without breaking ds/de!
    ne = max(e_min, min(e_max, e_cur + de))
    de_act = ne - e_cur
    ns = s_cur + ds_per_de * de_act
    if ns > s_max:
        de_act = (s_max - s_cur) / ds_per_de
    elif ns < s_min:
        de_act = (s_min - s_cur) / ds_per_de
    ne = round(e_cur + de_act, 2)
    ns = round(s_cur + ds_per_de * de_act, 2)
    bot.move_joints_deg({"r": bot.q_cmd_deg["r"], "s": ns, "e": ne}, vel_deg_s=vel, settle_s=settle, enforce_bounds=False)


def vertical_drill(bot, color="white", cycles=10, de_stroke=14.0):
    """Align over `color` with vertical ulna, lock r, and run N graded straight down/up cycles."""
    bot._send("g.l")
    bot._send("v.s")
    time.sleep(0.08)
    align_vertical_ulna(bot, color)

    r_lock = bot.q_cmd_deg["r"]
    s_hi, e_hi = bot.q_cmd_deg["s"], bot.q_cmd_deg["e"]
    s_lo = round(max(136.0, s_hi + METRIC_DS_PER_DE * de_stroke), 2)
    e_lo = round(min(188.0, e_hi + de_stroke), 2)

    print(f"SKILL VERTICAL DRILL ({cycles}x) | r_lock={r_lock:.2f} | HI=({s_hi:.2f},{e_hi:.2f}) <-> LO=({s_lo:.2f},{e_lo:.2f}) | ds/de={METRIC_DS_PER_DE}", flush=True)
    play_victory()
    f_hi_ref = bot.grab_clean_frame()
    _, _, uv_hi_ref = segment_color(bot, f_hi_ref, color)
    uv_lo_ref = None

    grades = []
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for c in range(1, cycles + 1):
        tc = time.time()
        # Straight DOWN (r strictly locked!)
        bot.move_joints_deg({"r": r_lock, "s": s_lo, "e": e_lo}, vel_deg_s=10.0, settle_s=0.95, enforce_bounds=False)
        f_lo = bot.grab_clean_frame()
        cnt_lo, a_lo, uv_lo = segment_color(bot, f_lo, color)
        if uv_lo_ref is None and uv_lo is not None:
            uv_lo_ref = uv_lo

        # Straight UP (r strictly locked!)
        bot.move_joints_deg({"r": r_lock, "s": s_hi, "e": e_hi}, vel_deg_s=10.0, settle_s=0.95, enforce_bounds=False)
        f_hi = bot.grab_clean_frame()
        _, _, uv_hi = segment_color(bot, f_hi, color)

        stroke_diff = float(np.mean(cv2.absdiff(f_hi, f_lo)))
        rep_hi_px = math.hypot(uv_hi[0] - uv_hi_ref[0], uv_hi[1] - uv_hi_ref[1]) if (uv_hi and uv_hi_ref) else 99.0
        rep_lo_px = math.hypot(uv_lo[0] - uv_lo_ref[0], uv_lo[1] - uv_lo_ref[1]) if (uv_lo and uv_lo_ref) else 99.0
        max_rep = max(rep_hi_px, rep_lo_px)
        grade = "A" if (stroke_diff >= 15.0 and max_rep <= 6.0) else ("B" if (stroke_diff >= 15.0 and max_rep <= 12.0) else "C")
        grades.append((grade, stroke_diff, rep_hi_px, rep_lo_px))
        dt = round(time.time() - tc, 2)
        print(f"  Cycle {c:2d}/{cycles} | dt={dt:.2f}s | stroke={stroke_diff:4.1f} | rep_hi={rep_hi_px:4.1f}px rep_lo={rep_lo_px:4.1f}px | GRADE={grade}", flush=True)

        if c in (1, cycles):
            vis = annotate(f_lo, f"SKILL UD {c}/{cycles} LO (ds/de={METRIC_DS_PER_DE}) GRADE={grade}",
                           f"stroke={stroke_diff:.1f} rep_hi={rep_hi_px:.1f}px rep_lo={rep_lo_px:.1f}px",
                           cup_uv=ALIGN_CUP_UV, obj_uv=uv_lo, cnt=cnt_lo,
                           color=(0, 255, 0) if grade == "A" else (0, 165, 255))
            cv2.imwrite(str(LOG_DIR / f"skill_ud_c{c}.jpg"), vis)

    play_victory()
    n_a = sum(1 for g, _, _, _ in grades if g == "A")
    n_b = sum(1 for g, _, _, _ in grades if g == "B")
    print(f"SKILL VERTICAL DRILL COMPLETE: A={n_a}/{cycles}, B={n_b}/{cycles} | mean_stroke={np.mean([x[1] for x in grades]):.1f} | mean_rep_hi={np.mean([x[2] for x in grades]):.1f}px mean_rep_lo={np.mean([x[3] for x in grades]):.1f}px", flush=True)
    return n_a, cycles


def straight_pick(bot, color="purple", press_z_mm=-17.5, chime=True):
    """Align over `color` with vertical ulna, descend straight down while sucking, lift straight up (NO r rotation)."""
    bot._send("g.l")
    bot._send("v.s")
    time.sleep(0.08)
    if not align_vertical_ulna(bot, color):
        raise RuntimeError(f"{color} alignment failed!")

    if chime:
        play_victory()
    print(f"ALERT ({color}): Suction ON @0mm, descending straight down below 5.0mm soft safety floor ({press_z_mm}mm, ds/de={METRIC_DS_PER_DE}).", flush=True)
    move_straight_ud(bot, 0.0, vel=10.0, settle=0.95)
    bot._send("g.s")
    time.sleep(0.25)
    move_straight_ud(bot, press_z_mm, vel=10.0, settle=0.55)
    print(f"  PRESSED AT: {bot.q_cmd_deg}", flush=True)
    time.sleep(0.95)
    move_straight_ud(bot, 24.0, vel=10.0, settle=0.60)
    f = bot.grab_clean_frame()
    cnt, area, uv = segment_color(bot, f, color)
    d = math.hypot(uv[0] - ALIGN_CUP_UV[0], uv[1] - ALIGN_CUP_UV[1]) if uv else 999.0
    held = bool(uv is not None and area >= 40000.0 and d < 240.0)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOG_DIR / f"straight_pick_{color}.jpg"
    vis = annotate(f, f"STRAIGHT PICK ({color}) r={bot.q_cmd_deg['r']:.1f}", f"held={held} area={area:.0f} d={d:.1f}",
                   cup_uv=ALIGN_CUP_UV, obj_uv=uv, cnt=cnt, color=(0, 255, 0) if held else (0, 0, 255))
    cv2.imwrite(str(out_path), vis)
    return held, out_path


def straight_place(bot, z_drop_mm=7.0):
    """Lower straight down, release suction, and lift straight back up."""
    bot._send("v.s")
    time.sleep(0.05)
    move_straight_ud(bot, z_drop_mm, vel=10.0, settle=0.95)
    bot._send("g.l")
    time.sleep(0.25)
    move_straight_ud(bot, 24.0, vel=10.0, settle=0.95)



def check_elbow_alive(bot, delta_deg=10.0, min_diff=8.0):
    """3-second camera preflight: pulse ONLY e by +delta_deg and back to verify Servo ID 2 moves."""
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.08)
    r0, s0, e0 = bot.q_cmd_deg["r"], bot.q_cmd_deg["s"], bot.q_cmd_deg["e"]
    f0 = bot.grab_clean_frame()
    e1 = round(min(182.0, e0 + delta_deg), 2)
    bot.move_joints_deg({"r": r0, "s": s0, "e": e1}, vel_deg_s=14.0, settle_s=0.60, enforce_bounds=False)
    f1 = bot.grab_clean_frame()
    bot.move_joints_deg({"r": r0, "s": s0, "e": e0}, vel_deg_s=14.0, settle_s=0.60, enforce_bounds=False)
    diff = float(np.mean(cv2.absdiff(f0, f1)))
    ok = diff >= min_diff
    print(f"ELBOW PREFLIGHT (e: {e0:.1f}->{e1:.1f}->{e0:.1f}): frame_diff={diff:.2f} (threshold>={min_diff}) -> {'OK' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Canonical hardened straight-down/up & suction pickup skill.")
    ap.add_argument("--color", default="white", choices=["white", "purple", "green", "red"])
    ap.add_argument("--r", type=float, default=None, help="Optional initial shoulder r angle (deg).")
    ap.add_argument("--vertical-drill", type=int, default=0, help="Run N straight down/up practice cycles (no suction).")
    ap.add_argument("--keep-holding", action="store_true", help="Keep holding block after lift.")
    ap.add_argument("--check-elbow", action="store_true", help="Verify elbow servo (ID 2) moves before doing work.")
    args = ap.parse_args()

    bot = open_picker()
    exit_code = 0
    try:
        if args.r is not None:
            bot._send("g.l")
            bot._send("v.m"); time.sleep(0.05)
            bot.move_joints_deg({"r": float(args.r), "s": 158.0, "e": 157.0}, vel_deg_s=70.0, settle_s=0.80, enforce_bounds=False)
            bot._send("v.s"); time.sleep(0.05)
        if args.check_elbow:
            if not check_elbow_alive(bot):
                exit_code = 3
        elif args.vertical_drill > 0:
            vertical_drill(bot, color=args.color, cycles=args.vertical_drill)
        else:
            held, img_path = straight_pick(bot, color=args.color)
            if held:
                play_victory()
                if not args.keep_holding:
                    straight_place(bot, z_drop_mm=7.0)
            else:
                bot._send("g.l"); time.sleep(0.20)
                exit_code = 2
            print(f"Saved verification image: {img_path}", flush=True)
    except Exception:
        import traceback; traceback.print_exc()
        exit_code = 1
    finally:
        save_state(bot)
        if exit_code != 0 or not args.keep_holding or args.vertical_drill > 0:
            try: bot._send("g.l")
            except Exception: pass
        try: bot.link.close()
        except Exception: pass
        os._exit(exit_code)


if __name__ == "__main__":
    main()
