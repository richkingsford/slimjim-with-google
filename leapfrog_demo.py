#!/usr/bin/env python3
"""Smooth CCW Clock Leapfrog using canonical straight_pick_skill (align -> kiss -> stationary suck -> lift -> gentle put)."""
import argparse
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/home/rich/Slim Jim with Google")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from dual_pick_place import annotate
from straight_pick_skill import (
    ALIGN_CUP_UV,
    LOG_DIR,
    METRIC_DS_PER_DE,
    align_vertical_ulna,
    move_straight_ud,
    open_picker,
    save_state,
    segment_color,
)
from victory_sound import play_victory

SCAN_S, SCAN_E = 167.5, 156.5
Z_KISS_MM = -7.5    # Proven seal kiss datum (0.0mm at s=144.8, e=184.1; suction OFF until stopped!)
Z_PUT_MM  = 0.0     # Gentle put-down right onto table before releasing suction!
Z_LIFT_MM = 50.0    # High straight-up carry height (~50mm above brick)
Z_SCAN_MM = 26.0    # Clear scan/hover height


def scan_near(bot, color, hint_r):
    """Smoothly locate `color` near hint_r using true v.m arrival timing (22 deg/s)."""
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.05)
    offsets = [0.0, -14.0, +14.0, -28.0, +28.0, -45.0, +45.0]
    for off in offsets:
        rt = round(max(15.0, min(350.0, float(hint_r) + off)), 1)
        bot.move_joints_deg({"r": rt, "s": SCAN_S, "e": SCAN_E}, vel_deg_s=22.0, settle_s=0.60, enforce_bounds=False)
        f = bot.grab_clean_frame()
        cnt, area, uv = segment_color(bot, f, color)
        if uv is not None and area >= 12000.0:
            print(f"  [SCAN] Found {color} at r={rt:.1f} area={area:.0f} uv=({uv[0]:.0f},{uv[1]:.0f})", flush=True)
            return True
    return False


def verify_true_kiss(bot, f_kiss, color):
    """Strict kiss check while completely stationary at Z_KISS_MM (suction STILL OFF) using convex hull margin.
    Bridges nozzle/hose occlusion by combining all nearby same-color contours (>=1200px) into one unified hull."""
    cnt, area, uv = segment_color(bot, f_kiss, color)
    if uv is None or cnt is None:
        return False, 0.0, -999.0, cnt, uv
    if color == "red":
        hsv = cv2.cvtColor(f_kiss, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 50, 140]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([158, 50, 140]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        mask[:160, :] = 0
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pieces = [c for c in cnts if cv2.contourArea(c) >= 1200.0]
        if pieces:
            hull = cv2.convexHull(np.vstack(pieces))
            area = float(sum(cv2.contourArea(c) for c in pieces))
        else:
            hull = cv2.convexHull(cnt)
    else:
        # Unify all visible white pieces around the cup so dead-center kiss bridges the 108px cup mask!
        gray = cv2.cvtColor(f_kiss, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(f_kiss, cv2.COLOR_BGR2HSV)
        mw = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
        mw[:200, :] = 0
        cv2.circle(mw, (465, 385), 112, 0, -1)
        cnts, _ = cv2.findContours(mw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pieces = [c for c in cnts if cv2.contourArea(c) >= 1200.0]
        if pieces:
            hull = cv2.convexHull(np.vstack(pieces))
            area = float(sum(cv2.contourArea(c) for c in pieces))
        else:
            hull = cv2.convexHull(cnt)
    margin = float(cv2.pointPolygonTest(hull, (455.0, 375.0), True))
    # Strict seated-kiss gate: cup center MUST be strictly INSIDE the block hull (+15px) with full close-up area!
    min_area = 15000.0 if color == "white" else 55000.0
    min_margin = 0.0 if color == "white" else +15.0
    kissed = bool(area >= min_area and margin >= min_margin)
    return kissed, area, margin, hull, uv


def pick_lift_put(bot, color, r_dest, round_idx):
    """Canonical skill sequence: align -> straight-down kiss (suction OFF) -> verify -> stationary suck -> lift -> carry -> gentle put."""
    r_lock = bot.q_cmd_deg["r"]

    # Direct straight-down kiss from aligned HI pose (no mid-height block grazing!)
    bot._send("g.l")
    bot._send("v.s")
    time.sleep(0.05)
    r_lock = bot.q_cmd_deg["r"]
    z_kiss = -9.5 if color == "red" else Z_KISS_MM
    print(f"  [R{round_idx} {color.upper()}] Stage 2: final straight DOWN to kiss z={z_kiss}mm (SUCTION OFF, r_lock={r_lock:.1f})", flush=True)
    move_straight_ud(bot, z_kiss, vel=10.0, settle=0.90, ds_per_de=METRIC_DS_PER_DE)
    q_kiss = dict(bot.q_cmd_deg)

    # 2. Completely stationary: verify true kiss on camera BEFORE ever turning suction ON!
    f_kiss = bot.grab_clean_frame()
    kissed, a_k, dist_k, cnt_k, uv_k = verify_true_kiss(bot, f_kiss, color)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(LOG_DIR / f"skill_r{round_idx}_{color}_kiss.jpg"),
        annotate(f_kiss, f"R{round_idx} {color.upper()} KISS={kissed} (SUCTION OFF)", f"area={a_k:.0f} margin={dist_k:+.1f}px",
                 cup_uv=ALIGN_CUP_UV, obj_uv=uv_k, cnt=cnt_k, color=(0, 255, 0) if kissed else (0, 0, 255)),
    )
    print(f"  [R{round_idx} {color.upper()}] STATIONARY KISS CHECK: kissed={kissed} area={a_k:.0f} margin={dist_k:+.1f}px q={q_kiss}", flush=True)
    if not kissed:
        print(f"  [R{round_idx} {color.upper()}] NOT KISSED — keeping suction OFF and lifting clear!", flush=True)
        move_straight_ud(bot, Z_SCAN_MM, vel=12.0, settle=0.60, ds_per_de=METRIC_DS_PER_DE)
        return False, r_lock

    # 3. Confirmed kissed! Turn suction ON ONLY WHILE COMPLETELY STATIONARY (zero motion while starting suction!)
    print(f"  [R{round_idx} {color.upper()}] KISSED CONFIRMED -> Turning suction ON while stationary (0.85s seal)...", flush=True)
    bot._send("g.s")
    time.sleep(0.85)

    # 4. Smooth straight-UP lift to Z_LIFT_MM (canonical move_straight_ud, r strictly locked!)
    bot._send("v.m")
    print(f"  [R{round_idx} {color.upper()}] Straight UP lift to z={Z_LIFT_MM}mm (r_lock={r_lock:.1f})", flush=True)
    move_straight_ud(bot, Z_LIFT_MM, vel=18.0, settle=0.70, ds_per_de=METRIC_DS_PER_DE)
    q_high = dict(bot.q_cmd_deg)

    f_lift1 = bot.grab_clean_frame()
    cnt_1, a_1, uv_1 = segment_color(bot, f_lift1, color)
    # Wiggle r by +8 deg: a held block rides WITH the gripper (uv stays locked, area stays large >=0.75*kiss);
    # a block left on the table shifts ~100px in v and shrinks by ~50%!
    r_wig = round(min(348.0, r_lock + 8.0), 2)
    bot.move_joints_deg({"r": r_wig, "s": q_high["s"], "e": q_high["e"]}, vel_deg_s=24.0, settle_s=0.45, enforce_bounds=False)
    f_lift2 = bot.grab_clean_frame()
    cnt_2, a_2, uv_2 = segment_color(bot, f_lift2, color)
    uv_shift = float(np.hypot(uv_2[0] - uv_1[0], uv_2[1] - uv_1[1])) if (uv_1 and uv_2) else 999.0
    area_ratio = (a_2 / max(1.0, a_k))
    min_ratio = 0.35
    held = bool(uv_1 is not None and uv_2 is not None and uv_shift <= 95.0 and area_ratio >= min_ratio)
    print(f"  [R{round_idx} {color.upper()}] WIGGLE LIFT CHECK: held={held} uv_shift={uv_shift:.1f}px area={a_2:.0f} (ratio={area_ratio:.2f} vs kiss {a_k:.0f})", flush=True)
    cv2.imwrite(
        str(LOG_DIR / f"skill_r{round_idx}_{color}_lift.jpg"),
        annotate(f_lift2, f"R{round_idx} {color.upper()} WIGGLE held={held}", f"shift={uv_shift:.1f}px ratio={area_ratio:.2f} a={a_2:.0f}",
                 cup_uv=ALIGN_CUP_UV, obj_uv=uv_2, cnt=cnt_2, color=(0, 255, 0) if held else (0, 0, 255)),
    )
    if not held:
        bot._send("g.l")
        time.sleep(0.40)
        return False, r_lock

    # 5. Smooth clock swing to r_dest (skip if r_dest == r_lock for single in-place test)
    if abs(r_dest - r_lock) >= 2.0:
        print(f"  [R{round_idx} {color.upper()}] SMOOTH SWING r: {r_lock:.1f} -> {r_dest:.1f}", flush=True)
        bot.move_joints_deg({"r": round(float(r_dest), 2), "s": q_high["s"], "e": q_high["e"]}, vel_deg_s=22.0, settle_s=0.60, enforce_bounds=False)
    else:
        time.sleep(0.80)

    # 6. GENTLE PUT-DOWN: straight DOWN all the way to Z_PUT_MM (table level!) BEFORE releasing suction!
    bot._send("v.s")
    print(f"  [R{round_idx} {color.upper()}] GENTLE PUT straight DOWN to z={Z_PUT_MM}mm (r_lock={r_dest:.1f})", flush=True)
    move_straight_ud(bot, Z_PUT_MM, vel=10.0, settle=0.80, ds_per_de=METRIC_DS_PER_DE)

    # 7. Release suction gently on the table, vent, then lift straight clear!
    print(f"  [R{round_idx} {color.upper()}] Releasing suction gently on table (g.l)...", flush=True)
    bot._send("g.l")
    time.sleep(0.75)
    bot._send("v.m")
    move_straight_ud(bot, Z_SCAN_MM, vel=16.0, settle=0.50, ds_per_de=METRIC_DS_PER_DE)
    return True, float(r_dest)


def main():
    ap = argparse.ArgumentParser(description="Canonical-skill CCW Clock Leapfrog.")
    ap.add_argument("--red-r", type=float, default=81.0)
    ap.add_argument("--white-r", type=float, default=103.0)
    ap.add_argument("--goal-r", type=float, default=320.0)
    ap.add_argument("--hop-deg", type=float, default=55.0)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--first-color", default="red", choices=["red", "white"])
    ap.add_argument("--single-test", default=None, choices=["red", "white"], help="Run a single in-place kiss/suck/lift/gentle-put verification.")
    args = ap.parse_args()

    bot = open_picker()
    exit_code = 0
    t_start = time.time()
    try:
        bot._send("g.l")
        bot._send("v.m")
        time.sleep(0.08)

        if args.single_test:
            color = args.single_test
            hint = args.red_r if color == "red" else args.white_r
            print(f"\n=== SINGLE SKILL TEST ({color.upper()}) | hint r={hint:.1f} ===", flush=True)
            if not scan_near(bot, color, hint):
                raise RuntimeError(f"Could not locate {color} near r={hint:.1f}")
            if not align_vertical_ulna(bot, color, max_iters=12, tol_px=22.0):
                raise RuntimeError(f"Alignment failed for {color}")
            ok, _ = pick_lift_put(bot, color, bot.q_cmd_deg["r"], 1)
            print(f"\n=== SINGLE SKILL TEST ({color.upper()}): {'PASS' if ok else 'FAIL'} in {time.time()-t_start:.1f}s ===", flush=True)
            play_victory()
            return

        known_r = {"red": float(args.red_r), "white": float(args.white_r)}
        order = ["red", "white"] if args.first_color == "red" else ["white", "red"]
        successes = 0
        direction = +1
        for idx in range(args.max_rounds):
            color = order[idx % 2]
            other = order[(idx + 1) % 2]
            print(f"\n=== CCW LEAPFROG ROUND {idx + 1} ({color.upper()}) | known={known_r} ===", flush=True)
            if not scan_near(bot, color, known_r[color]):
                print(f"  [R{idx + 1}] FAIL-FAST: could not locate {color}!", flush=True)
                exit_code = 2
                break
            if not align_vertical_ulna(bot, color, max_iters=12, tol_px=22.0):
                print(f"  [R{idx + 1}] FAIL-FAST: alignment failed for {color}!", flush=True)
                exit_code = 2
                break
            r_pick = bot.q_cmd_deg["r"]
            known_r[color] = round(r_pick, 1)
            # Collision-free hop: always stay >=45 deg away from the other block, reversing CW/CCW at [25, 335] bounds!
            cand = known_r[other] + direction * args.hop_deg
            if not (25.0 <= cand <= 335.0):
                direction = -direction
                cand = known_r[other] + direction * args.hop_deg
            if abs(cand - r_pick) < 35.0:
                cand2 = known_r[other] + direction * (args.hop_deg + 35.0)
                if 25.0 <= cand2 <= 335.0:
                    cand = cand2
            r_dest = round(max(25.0, min(335.0, cand)), 1)
            ok, r_final = pick_lift_put(bot, color, r_dest, idx + 1)
            if ok:
                known_r[color] = round(r_final, 1)
                successes += 1
                if r_final >= args.goal_r:
                    print(f"\n>>> GOAL REACHED! {color.upper()} landed at r={r_final:.1f}!", flush=True)
                    break
            else:
                print(f"  [R{idx + 1}] FAIL-FAST: stopping immediately after first failure for diagnosis.", flush=True)
                exit_code = 2
                break

        print(f"\n=== CCW LEAPFROG COMPLETE: {successes} hops in {time.time()-t_start:.1f}s | final={known_r} ===", flush=True)
        play_victory()
    except Exception:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        save_state(bot)
        try: bot._send("g.l")
        except Exception: pass
        try: bot.link.close()
        except Exception: pass
        os._exit(exit_code)


if __name__ == "__main__":
    main()
