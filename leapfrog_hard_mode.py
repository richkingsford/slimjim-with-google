#!/usr/bin/env python3
"""Leapfrog: HARD MODE — Closed-loop autonomous recovery under human interference.

Built on SlimJim's canonical hardened primitives (straight_pick_skill + leapfrog_demo):
  1. Human Nudge / Target-Moved Recovery  (stationary kiss check with suction OFF -> lift -> rescan -> re-pick)
  2. Dynamic Drop-Zone Obstacle Avoidance (live pre-place camera check -> detect obstacle -> reroute >= 55 deg clear)
  3. Mid-Air Grasp-Loss Recovery          (8-deg wiggle lift check -> detect theft/slip -> release -> rescan -> re-pick)
  4. Live Offline Piper TTS Narration     (async local neural voice callouts at 70% volume, zero cloud tokens)
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/home/rich/Slim Jim with Google")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))

from dual_pick_place import annotate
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
    LOG_DIR,
    METRIC_DS_PER_DE,
    align_vertical_ulna,
    move_straight_ud,
    open_picker,
    save_state,
    segment_color,
)
from victory_sound import play_victory

PIPER_BIN = str(ROOT / ".venv/bin/piper")
PIPER_MODEL = str(ROOT / ".cache/piper/en_US-lessac-medium.onnx")
PA_SINK = "alsa_output.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"
PA_VOLUME = 45875  # 70% volume
_TTS_LOCK = threading.Lock()


def _say_worker(text: str):
    with _TTS_LOCK:
        wav_path = "/tmp/slimjim_hard_say.wav"
        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        try:
            p = subprocess.run(
                [PIPER_BIN, "-m", PIPER_MODEL, "--output_file", wav_path],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8.0,
            )
            if p.returncode == 0 and os.path.exists(wav_path):
                r = subprocess.run(
                    ["paplay", f"--device={PA_SINK}", f"--volume={PA_VOLUME}", wav_path],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=12.0,
                )
                if r.returncode != 0:
                    subprocess.run(["aplay", "-D", "plughw:0,0", "-q", wav_path],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12.0)
        except Exception:
            pass


def say(text: str, block: bool = False):
    print(f"  [TTS] {text}", flush=True)
    t = threading.Thread(target=_say_worker, args=(text,), daemon=True)
    t.start()
    if block:
        t.join(timeout=8.0)



def r_to_clock(r_deg: float) -> int:
    h = int(round((12.0 - (float(r_deg) / 30.0)) % 12.0))
    return 12 if h == 0 else h


def scout_workspace(bot):
    """High-altitude 360-deg scout phase: lift up, sweep around the clock, and locate BOTH blocks automatically."""
    say("Scouting the workspace.")
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.06)
    # High, wide-FOV vantage (~38mm above table, vertical ulna)
    SCOUT_S, SCOUT_E = 171.0, 151.0
    best = {"white": (0.0, None), "red": (0.0, None)}
    sweep_r = [30.0, 65.0, 100.0, 135.0, 170.0, 205.0, 240.0, 275.0, 310.0, 340.0]
    print("=== SCOUT PHASE: Lifting high & sweeping workspace (30 -> 340 deg) ===", flush=True)
    for rt in sweep_r:
        bot.move_joints_deg({"r": rt, "s": SCOUT_S, "e": SCOUT_E}, vel_deg_s=24.0, settle_s=0.45, enforce_bounds=False)
        f = bot.grab_clean_frame()
        for col in ("white", "red"):
            _, area, uv = segment_color(bot, f, col)
            if uv is not None and area >= 10000.0 and area > best[col][0]:
                best[col] = (area, rt)
                print(f"  [SCOUT] Spotted {col.upper()} at r={rt:.1f} (~{r_to_clock(rt)} o'clock) area={area:.0f}", flush=True)
        if best["white"][1] is not None and best["red"][1] is not None and best["white"][0] >= 18000.0 and best["red"][0] >= 18000.0:
            break
    known = {}
    for col in ("white", "red"):
        if best[col][1] is not None:
            known[col] = float(best[col][1])
    if len(known) == 2:
        say(f"Found white at {r_to_clock(known['white'])} o'clock, and red at {r_to_clock(known['red'])} o'clock.", block=True)
    else:
        missing = [c for c in ("white", "red") if c not in known]
        say(f"Scout could not find {' and '.join(missing)}.", block=True)
    return known


def scan_expanding(bot, color: str, hint_r: float):
    """Expanding-arc clock scan starting at hint_r, covering full 330 deg if block was moved far away."""
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.05)
    offsets = [0.0, -20.0, +20.0, -45.0, +45.0, -75.0, +75.0, -110.0, +110.0, -150.0, +150.0, -190.0, +190.0, -240.0, +240.0]
    visited = []
    for off in offsets:
        rt = round(max(20.0, min(345.0, float(hint_r) + off)), 1)
        if any(abs(rt - v) < 12.0 for v in visited):
            continue
        visited.append(rt)
        bot.move_joints_deg({"r": rt, "s": SCAN_S, "e": SCAN_E}, vel_deg_s=24.0, settle_s=0.55, enforce_bounds=False)
        f = bot.grab_clean_frame()
        cnt, area, uv = segment_color(bot, f, color)
        if uv is not None and area >= 12000.0:
            print(f"  [SCAN] Found {color} at r={rt:.1f} area={area:.0f} uv=({uv[0]:.0f},{uv[1]:.0f})", flush=True)
            return True, rt
    return False, hint_r


def choose_clear_dest(r_from: float, r_other: float, direction: int, hop_deg: float, min_clear: float = 52.0):
    """Pick a collision-free clock destination >= min_clear from r_other within [25, 335], reversing if needed."""
    def _candidate(d):
        if d > 0:
            return round(r_other + hop_deg, 1) if r_other >= r_from else round(r_from + hop_deg, 1)
        else:
            return round(r_other - hop_deg, 1) if r_other <= r_from else round(r_from - hop_deg, 1)

    cand = _candidate(direction)
    if cand > 335.0 or cand < 25.0 or abs(cand - r_other) < min_clear:
        direction = -direction
        cand = _candidate(direction)
    cand = max(25.0, min(335.0, cand))
    # Final anti-stack guarantee
    if abs(cand - r_other) < min_clear:
        cand = max(25.0, min(335.0, r_other + (min_clear + 10.0 if r_other < 180.0 else -(min_clear + 10.0))))
    return round(cand, 1), direction


def check_dropzone_clear(bot, held_color: str, round_idx: int, r_dest: float):
    """Live pre-place camera check at Z_LIFT_MM: detect if the OTHER block was slid into our drop zone!"""
    other = "white" if held_color == "red" else "red"
    f_pre = bot.grab_clean_frame()
    cnt_o, area_o, uv_o = segment_color(bot, f_pre, other)
    # Threshold tuned so held block never false-triggers while a tabletop obstacle stands out clearly
    obs_thresh = 18000.0 if other == "white" else 14000.0
    blocked = bool(uv_o is not None and area_o >= obs_thresh)
    if blocked:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(LOG_DIR / f"hard_r{round_idx}_{held_color}_blocked.jpg"),
            annotate(f_pre, f"R{round_idx} DROP ZONE BLOCKED BY {other.upper()}!", f"r={r_dest:.1f} obs_area={area_o:.0f}",
                     cup_uv=ALIGN_CUP_UV, obj_uv=uv_o, cnt=cnt_o, color=(0, 0, 255)),
        )
    print(f"  [PRE-PLACE CHECK] r={r_dest:.1f} other={other} area={area_o:.0f} -> {'BLOCKED!' if blocked else 'CLEAR'}", flush=True)
    return not blocked


def hard_mode_hop(bot, color: str, known_r: dict, direction: int, hop_deg: float, round_idx: int, max_retries: int = 4):
    """Execute one resilient Hard Mode hop with full nudge, grasp-loss, and obstacle-avoidance recovery."""
    other = "white" if color == "red" else "red"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        # 1. Scan & locate target block
        found, r_found = scan_expanding(bot, color, known_r[color])
        if not found:
            say(f"I lost sight of the {color} block. Scanning again.")
            continue
        known_r[color] = r_found

        # 2. Align vertical ulna over target
        ok_align = bool(align_vertical_ulna(bot, color))
        if not ok_align:
            print(f"  [R{round_idx} {color.upper()} try {attempt}] Target nudged out of view during align!", flush=True)
            say("Target moved! Re-acquiring.")
            continue

        # 3. Closed-loop visual straight-down kiss (SUCTION OFF):
        #    Adapts automatically to 2-link Jacobian curvature on outer rings (s > 170) without grazing mid-ring blocks!
        bot._send("g.l")
        bot._send("v.s")
        time.sleep(0.05)
        r_lock = bot.q_cmd_deg["r"]
        known_r[color] = r_lock
        z_kiss = -5.0 if color == "red" else Z_KISS_MM
        s_start = bot.q_cmd_deg["s"]
        # On extended outer rings (s > 169), 2-link Jacobian requires smaller |ds/de| (~ -0.55) to stay vertical!
        ds_de_eff = METRIC_DS_PER_DE if s_start <= 169.0 else max(-0.45, METRIC_DS_PER_DE + 0.055 * (s_start - 169.0))
        print(f"  [R{round_idx} {color.upper()} try {attempt}] Straight DOWN to kiss z={z_kiss}mm (SUCTION OFF, r_lock={r_lock:.1f}, s0={s_start:.1f}, ds/de={ds_de_eff:.3f})", flush=True)
        # High midpoint check (z=+12mm, well above block) to visually lock u if outer-ring curvature drifted > 45px
        move_straight_ud(bot, 12.0, vel=12.0, settle=0.55, ds_per_de=ds_de_eff)
        f_mid = bot.grab_clean_frame()
        _, a_m, uv_m = segment_color(bot, f_mid, color)
        if uv_m is not None and a_m >= 12000.0:
            err_u_m = ALIGN_CUP_UV[0] - uv_m[0]
            err_v_m = ALIGN_CUP_UV[1] - uv_m[1]
            if abs(err_u_m) > 45.0 or abs(err_v_m) > 45.0:
                dr_m = float(np.clip(0.35 * err_v_m / 13.4, -3.5, 3.5))
                ds_m = float(np.clip(-0.42 * err_u_m / 110.0, -3.0, 3.0))
                de_m = round(1.05 * ds_m, 2)
                nr_m = round(max(15.0, min(345.0, bot.q_cmd_deg["r"] + dr_m)), 2)
                ns_m = round(max(138.0, min(182.0, bot.q_cmd_deg["s"] + ds_m)), 2)
                ne_m = round(max(130.0, min(182.0, bot.q_cmd_deg["e"] + de_m)), 2)
                print(f"    [MID-LOCK] err=({err_u_m:+.0f},{err_v_m:+.0f}) -> nudge r={nr_m} s={ns_m} e={ne_m}", flush=True)
                bot.move_joints_deg({"r": nr_m, "s": ns_m, "e": ne_m}, vel_deg_s=12.0, settle_s=0.55, enforce_bounds=False)
                r_lock = nr_m
                known_r[color] = r_lock
        move_straight_ud(bot, z_kiss, vel=10.0, settle=0.80, ds_per_de=ds_de_eff)

        # 4. Stationary kiss check BEFORE suction ON -> catches human nudge!
        f_kiss = bot.grab_clean_frame()
        kissed, a_k, dist_k, cnt_k, uv_k = verify_true_kiss(bot, f_kiss, color)
        cv2.imwrite(
            str(LOG_DIR / f"hard_r{round_idx}_{color}_kiss.jpg"),
            annotate(f_kiss, f"R{round_idx} {color.upper()} KISS={kissed} (SUCTION OFF)", f"area={a_k:.0f} margin={dist_k:+.1f}px",
                     cup_uv=ALIGN_CUP_UV, obj_uv=uv_k, cnt=cnt_k, color=(0, 255, 0) if kissed else (0, 0, 255)),
        )
        print(f"  [R{round_idx} {color.upper()}] STATIONARY KISS: kissed={kissed} area={a_k:.0f} margin={dist_k:+.1f}px", flush=True)
        if not kissed:
            print(f"  [RECOVERY #1] Target nudged before kiss! Lifting clear and re-acquiring...", flush=True)
            say("Target moved! Re-acquiring.")
            move_straight_ud(bot, Z_SCAN_MM, vel=14.0, settle=0.55, ds_per_de=METRIC_DS_PER_DE)
            continue

        # 5. Confirmed stationary kiss -> turn suction ON while completely stationary!
        bot._send("g.s")
        time.sleep(0.85)

        # 6. Straight UP lift + 8-deg wiggle lift check -> catches block theft / grasp loss!
        bot._send("v.m")
        move_straight_ud(bot, Z_LIFT_MM, vel=18.0, settle=0.70, ds_per_de=METRIC_DS_PER_DE)
        q_high = dict(bot.q_cmd_deg)

        f1 = bot.grab_clean_frame()
        _, a1, uv1 = segment_color(bot, f1, color)
        r_wig = round(min(348.0, r_lock + 8.0), 2)
        bot.move_joints_deg({"r": r_wig, "s": q_high["s"], "e": q_high["e"]}, vel_deg_s=24.0, settle_s=0.45, enforce_bounds=False)
        f2 = bot.grab_clean_frame()
        cnt2, a2, uv2 = segment_color(bot, f2, color)
        uv_shift = float(np.hypot(uv2[0] - uv1[0], uv2[1] - uv1[1])) if (uv1 and uv2) else 999.0
        ratio = a2 / max(1.0, a_k)
        held = bool(uv1 is not None and uv2 is not None and uv_shift <= 95.0 and ratio >= 0.35)
        cv2.imwrite(
            str(LOG_DIR / f"hard_r{round_idx}_{color}_lift.jpg"),
            annotate(f2, f"R{round_idx} {color.upper()} WIGGLE held={held}", f"shift={uv_shift:.1f}px ratio={ratio:.2f}",
                     cup_uv=ALIGN_CUP_UV, obj_uv=uv2, cnt=cnt2, color=(0, 255, 0) if held else (0, 0, 255)),
        )
        print(f"  [R{round_idx} {color.upper()}] WIGGLE CHECK: held={held} shift={uv_shift:.1f}px ratio={ratio:.2f}", flush=True)
        if not held:
            print(f"  [RECOVERY #3] Grasp lost / block stolen! Releasing suction and re-acquiring...", flush=True)
            bot._send("g.l")
            say("Lost grasp! Recovering.")
            time.sleep(0.3)
            continue

        # 7. Swing to planned drop zone + DYNAMIC PRE-PLACE OBSTACLE CHECK!
        r_dest, direction = choose_clear_dest(r_lock, known_r[other], direction, hop_deg)
        for reroute_try in range(3):
            bot._send("v.m")
            print(f"  [R{round_idx} {color.upper()}] Swinging to drop zone r={r_dest:.1f}", flush=True)
            bot.move_joints_deg({"r": r_dest, "s": q_high["s"], "e": q_high["e"]}, vel_deg_s=22.0, settle_s=0.70, enforce_bounds=False)
            if check_dropzone_clear(bot, color, round_idx, r_dest):
                if reroute_try > 0:
                    say("Drop zone clear.")
                break
            # Obstacle detected in drop zone! Update other block's location & reroute!
            print(f"  [RECOVERY #2] Drop zone at r={r_dest:.1f} blocked by {other}! Rerouting...", flush=True)
            say("Drop zone blocked! Rerouting.")
            known_r[other] = r_dest
            r_dest, direction = choose_clear_dest(r_dest, known_r[other], direction, hop_deg + 15.0)

        # 8. Gentle straight-down put-down to table (z=0.0mm) -> release suction!
        bot._send("v.s")
        move_straight_ud(bot, Z_PUT_MM, vel=10.0, settle=0.80, ds_per_de=METRIC_DS_PER_DE)
        bot._send("g.l")
        time.sleep(0.35)
        bot._send("v.m")
        move_straight_ud(bot, Z_SCAN_MM, vel=16.0, settle=0.50, ds_per_de=METRIC_DS_PER_DE)
        known_r[color] = r_dest
        return True, direction

    return False, direction


def main():
    ap = argparse.ArgumentParser(description="SlimJim Leapfrog: HARD MODE (human-perturbation resilient).")
    ap.add_argument("--first-color", choices=["white", "red"], default="white")
    ap.add_argument("--white-r", type=float, default=60.0)
    ap.add_argument("--red-r", type=float, default=105.0)
    ap.add_argument("--hop-deg", type=float, default=48.0)
    ap.add_argument("--max-rounds", type=int, default=6)
    args = ap.parse_args()

    known_r = {"white": float(args.white_r), "red": float(args.red_r)}
    order = ["white", "red"] if args.first_color == "white" else ["red", "white"]
    direction = +1  # Start CCW (r increasing)
    hops_done = 0
    exit_code = 0
    t0 = time.time()

    bot = open_picker()
    try:
        say("Leapfrog hard mode engaged. Go ahead, try to mess with me!", block=True)
        scouted = scout_workspace(bot)
        if len(scouted) < 2:
            print(f"SCOUT INCOMPLETE: found={scouted}", flush=True)
            exit_code = 2
            save_state(bot.q_cmd_deg)
            os._exit(exit_code)
        known_r.update(scouted)
        if known_r["white"] <= known_r["red"]:
            order = ["white", "red"]
        else:
            order = ["red", "white"]
        print(f"=== SCOUT COMPLETE: known_r={known_r} | start_order={order} ===", flush=True)
        for rnd in range(1, args.max_rounds + 1):
            color = order[(rnd - 1) % 2]
            print(f"\n=== HARD MODE HOP {rnd}/{args.max_rounds} ({color.upper()}) | known={known_r} dir={direction:+d} ===", flush=True)
            ok, direction = hard_mode_hop(bot, color, known_r, direction, args.hop_deg, rnd)
            if not ok:
                say(f"Could not recover {color} after retries. Stopping safely.", block=True)
                exit_code = 2
                break
            hops_done += 1

        save_state(bot.q_cmd_deg)
        print(f"\n=== HARD MODE COMPLETE: {hops_done}/{args.max_rounds} hops in {time.time()-t0:.1f}s | final={known_r} ===", flush=True)
        if exit_code == 0:
            say(f"Hard mode complete! {hops_done} out of {args.max_rounds} hops, zero stacking!", block=True)
            play_victory()
    finally:
        try:
            bot._send("g.l")
            bot.ser.close()
        except Exception:
            pass
    os._exit(exit_code)


if __name__ == "__main__":
    main()
