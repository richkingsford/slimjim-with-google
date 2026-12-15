#!/usr/bin/env python3
"""Natural-language spatial commands for SlimJim using canonical hardened skills.

Supports:
  1. find          --color <white|red>
  2. pick          --color <white|red>
  3. place_clock   --color <white|red> --hour <1..12> [--radius-mm 50]
  4. place_relative --color <white|red> --anchor <white|red> --rel-hour <1..12>
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/rich/Slim Jim with Google")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from leapfrog_demo import (
    SCAN_E,
    SCAN_S,
    Z_KISS_MM,
    Z_LIFT_MM,
    Z_PUT_MM,
    Z_SCAN_MM,
    verify_true_kiss,
)
from straight_pick_skill import (
    ALIGN_CUP_UV,
    METRIC_DS_PER_DE,
    align_vertical_ulna,
    move_straight_ud,
    open_picker,
    save_state,
    segment_color,
)
import numpy as np


def clock_to_r(hour: float) -> float:
    """Convert clock hour (12=0/360, 11=30, 10=60, 9=90, ..., 1=330) into safe r deg [15..345]."""
    h = float(hour) % 12.0
    if abs(h) < 1e-3:
        return 18.0
    r = ((12.0 - h) % 12.0) * 30.0
    return max(15.0, min(345.0, r))


def r_to_clock(r_deg: float) -> int:
    """Convert r deg back to nearest clock hour 1..12."""
    h = int(round((12.0 - (float(r_deg) / 30.0)) % 12.0))
    return 12 if h == 0 else h


def scan_full_clock(bot, color: str):
    """Scan around the clock at hover height until `color` is clearly seen (area >= 12000)."""
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.05)
    # Start near current r, then sweep full clock every 35 deg
    cur_r = float(bot.q_cmd_deg.get("r", 180.0))
    sweep = [round(max(15.0, min(345.0, cur_r)), 1)]
    for rt in [30.0, 65.0, 100.0, 135.0, 170.0, 205.0, 240.0, 275.0, 310.0, 340.0]:
        if all(abs(rt - x) > 15.0 for x in sweep):
            sweep.append(rt)
    for rt in sweep:
        bot.move_joints_deg({"r": rt, "s": SCAN_S, "e": SCAN_E}, vel_deg_s=22.0, settle_s=0.60, enforce_bounds=False)
        f = bot.grab_clean_frame()
        cnt, area, uv = segment_color(bot, f, color)
        if uv is not None and area >= 12000.0:
            print(f"[SCAN] Found {color} at r={rt:.1f} (~{r_to_clock(rt)} o'clock) area={area:.0f}", flush=True)
            return True
    print(f"[SCAN] Could not find {color} anywhere around the clock.", flush=True)
    return False


def pick_aligned_block(bot, color: str) -> bool:
    """Hardened straight-down kiss (suction OFF) -> unified hull check -> stationary seal -> +50mm lift -> 8 deg wiggle."""
    bot._send("g.l")
    bot._send("v.s")
    time.sleep(0.05)
    r_lock = bot.q_cmd_deg["r"]
    z_kiss = -5.0 if color == "red" else Z_KISS_MM
    print(f"[PICK {color.upper()}] Straight DOWN to kiss z={z_kiss}mm (suction OFF, r_lock={r_lock:.1f})", flush=True)
    move_straight_ud(bot, z_kiss, vel=10.0, settle=0.90, ds_per_de=METRIC_DS_PER_DE)
    f_kiss = bot.grab_clean_frame()
    kissed, a_k, margin_k, _, _ = verify_true_kiss(bot, f_kiss, color)
    print(f"[PICK {color.upper()}] STATIONARY KISS: kissed={kissed} area={a_k:.0f} margin={margin_k:+.1f}px", flush=True)
    if not kissed:
        move_straight_ud(bot, Z_SCAN_MM, vel=12.0, settle=0.60, ds_per_de=METRIC_DS_PER_DE)
        return False

    bot._send("g.s")
    time.sleep(0.85)
    bot._send("v.m")
    move_straight_ud(bot, Z_LIFT_MM, vel=18.0, settle=0.70, ds_per_de=METRIC_DS_PER_DE)
    q_high = dict(bot.q_cmd_deg)

    f1 = bot.grab_clean_frame()
    _, a1, uv1 = segment_color(bot, f1, color)
    r_wig = round(min(348.0, r_lock + 8.0), 2)
    bot.move_joints_deg({"r": r_wig, "s": q_high["s"], "e": q_high["e"]}, vel_deg_s=24.0, settle_s=0.45, enforce_bounds=False)
    f2 = bot.grab_clean_frame()
    _, a2, uv2 = segment_color(bot, f2, color)
    uv_shift = float(np.hypot(uv2[0] - uv1[0], uv2[1] - uv1[1])) if (uv1 and uv2) else 999.0
    ratio = a2 / max(1.0, a_k)
    held = bool(uv1 is not None and uv2 is not None and uv_shift <= 95.0 and ratio >= 0.35)
    print(f"[PICK {color.upper()}] WIGGLE CHECK: held={held} shift={uv_shift:.1f}px ratio={ratio:.2f}", flush=True)
    if not held:
        bot._send("g.l")
        return False
    return True


INNER_S, INNER_E, INNER_R_MM = 157.0, 142.5, 57.0
OUTER_S, OUTER_E, OUTER_R_MM = 176.0, 162.0, 140.0


def ring_se_for_radius_mm(radius_mm: float):
    """Interpolate (s, e) smoothly between approved inner (57mm) and outer (140mm) rings."""
    t = max(0.0, min(1.0, (float(radius_mm) - INNER_R_MM) / (OUTER_R_MM - INNER_R_MM)))
    return round(INNER_S + (OUTER_S - INNER_S) * t, 2), round(INNER_E + (OUTER_E - INNER_E) * t, 2)


def gentle_put_at(bot, r_dest: float, radial_mm_offset: float = 0.0, target_radius_mm: float = None):
    """Swing smoothly to (r_dest, target_radius_mm or radial_mm_offset) at lift height, lower gently to z=0mm, release suction."""
    q_high = dict(bot.q_cmd_deg)
    if target_radius_mm is not None:
        s_ring, e_ring = ring_se_for_radius_mm(target_radius_mm)
        # Keep lift height (+25mm above ring hover) while swinging, then descend straight down
        s_dest = max(145.0, min(192.0, s_ring + 14.0))
        e_dest = max(120.0, min(185.0, e_ring - 15.5))
    else:
        ds_rad = max(-9.0, min(12.0, float(radial_mm_offset) / 4.4))
        de_rad = 1.03 * ds_rad
        s_dest = max(145.0, min(192.0, q_high["s"] + ds_rad))
        e_dest = max(120.0, min(185.0, q_high["e"] + de_rad))
    r_clamped = max(15.0, min(345.0, float(r_dest)))

    bot._send("v.m")
    print(f"[PUT] Swinging to r={r_clamped:.1f} (~{r_to_clock(r_clamped)} o'clock) radial_off={radial_mm_offset:+.1f}mm", flush=True)
    bot.move_joints_deg({"r": r_clamped, "s": s_dest, "e": e_dest}, vel_deg_s=22.0, settle_s=0.70, enforce_bounds=False)

    bot._send("v.s")
    move_straight_ud(bot, Z_PUT_MM, vel=10.0, settle=0.80, ds_per_de=METRIC_DS_PER_DE)
    bot._send("g.l")
    time.sleep(0.35)
    bot._send("v.m")
    move_straight_ud(bot, Z_SCAN_MM, vel=16.0, settle=0.50, ds_per_de=METRIC_DS_PER_DE)


def main():
    ap = argparse.ArgumentParser(description="SlimJim voice-triggered spatial commands.")
    ap.add_argument("--action", required=True, choices=["find", "pick", "place_clock", "place_relative"])
    ap.add_argument("--color", required=True, choices=["white", "red"])
    ap.add_argument("--hour", type=float, default=10.0)
    ap.add_argument("--radius-mm", type=float, default=50.0, help="0=inner ring, 50=center ring, 100=outer ring")
    ap.add_argument("--anchor", choices=["white", "red"], default="white")
    ap.add_argument("--rel-hour", type=float, default=12.0, help="Relative clock position around anchor (12=above/outward, 6=inward, 3/9=side)")
    args = ap.parse_args()

    bot = open_picker()
    exit_code = 0
    try:
        if args.action == "find":
            if not scan_full_clock(bot, args.color):
                print(f"RESULT: NOT_FOUND {args.color}", flush=True)
                exit_code = 2
            else:
                align_vertical_ulna(bot, args.color)
                r_now = bot.q_cmd_deg["r"]
                hr = r_to_clock(r_now)
                print(f"RESULT: FOUND {args.color} hour={hr} r={r_now:.1f}", flush=True)

        elif args.action == "pick":
            if not scan_full_clock(bot, args.color):
                exit_code = 2
            else:
                ok = bool(align_vertical_ulna(bot, args.color))
                if not ok and scan_full_clock(bot, args.color):
                    ok = bool(align_vertical_ulna(bot, args.color))
                if not ok or not pick_aligned_block(bot, args.color):
                    exit_code = 2
                else:
                    # Place gently back down after holding briefly
                    time.sleep(0.6)
                    gentle_put_at(bot, bot.q_cmd_deg["r"], radial_mm_offset=0.0)
                    print(f"RESULT: PICKED {args.color}", flush=True)

        elif args.action == "place_clock":
            if not scan_full_clock(bot, args.color):
                exit_code = 2
            else:
                ok = bool(align_vertical_ulna(bot, args.color))
                if not ok and scan_full_clock(bot, args.color):
                    ok = bool(align_vertical_ulna(bot, args.color))
                if not ok or not pick_aligned_block(bot, args.color):
                    exit_code = 2
                else:
                    r_dest = clock_to_r(args.hour)
                    # Map 0..100mm radius to [-28mm .. +28mm] around nominal sweet-spot ring (50mm = 0 offset)
                    r_phys = INNER_R_MM + (max(0.0, min(100.0, args.radius_mm)) / 100.0) * (OUTER_R_MM - INNER_R_MM)
                    gentle_put_at(bot, r_dest, target_radius_mm=r_phys)
                    print(f"RESULT: PLACED {args.color} hour={int(args.hour)} radius_mm={int(args.radius_mm)}", flush=True)

        elif args.action == "place_relative":
            # 1. Locate anchor block first
            if not scan_full_clock(bot, args.anchor):
                print(f"RESULT: ANCHOR_NOT_FOUND {args.anchor}", flush=True)
                exit_code = 2
            else:
                align_vertical_ulna(bot, args.anchor)
                r_anchor = float(bot.q_cmd_deg["r"])
                print(f"[REL] Anchor {args.anchor} at r={r_anchor:.1f} (~{r_to_clock(r_anchor)} o'clock)", flush=True)
                # 2. Locate and pick target block
                if not scan_full_clock(bot, args.color):
                    exit_code = 2
                else:
                    ok = bool(align_vertical_ulna(bot, args.color))
                    if not ok and scan_full_clock(bot, args.color):
                        ok = bool(align_vertical_ulna(bot, args.color))
                    if not ok or not pick_aligned_block(bot, args.color):
                        exit_code = 2
                    else:
                        # 3. TRUE GLOBAL clock offset (~62mm center-to-center) around anchor in table (X=East, Y=North):
                        #    Anchor polar: theta_a = radians(90 + r_anchor) where 12:00 (r=0) is +Y (North), 9:00 (r=90) is -X (West)
                        r_a_mm = 95.0  # nominal anchor ring
                        th_a = math.radians(90.0 + r_anchor)
                        ax, ay = r_a_mm * math.cos(th_a), r_a_mm * math.sin(th_a)
                        #    Global direction for rel_hour: 12=+Y (North), 3=+X (East), 6=-Y (South), 9=-X (West)
                        th_rel = math.radians(90.0 - (float(args.rel_hour) % 12.0) * 30.0)
                        dx, dy = 62.0 * math.cos(th_rel), 62.0 * math.sin(th_rel)
                        tx, ty = ax + dx, ay + dy
                        r_dest_mm = math.hypot(tx, ty)
                        r_dest_deg = (math.degrees(math.atan2(ty, tx)) - 90.0) % 360.0
                        gentle_put_at(bot, r_dest_deg, target_radius_mm=r_dest_mm)
                        print(f"RESULT: PLACED_REL {args.color} next_to={args.anchor} rel_hour={int(args.rel_hour)}", flush=True)

        save_state(bot.q_cmd_deg)
    finally:
        try:
            bot._send("g.l")
            bot.ser.close()
        except Exception:
            pass
    os._exit(exit_code)


if __name__ == "__main__":
    main()
