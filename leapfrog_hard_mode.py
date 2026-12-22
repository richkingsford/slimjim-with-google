#!/usr/bin/env python3
"""Leapfrog: HARD MODE v2 — Closed-loop autonomous recovery under human interference.

Capabilities:
  1. Full 1:00 -> 11:00 Thorough Scout (always sweeps full 330->30 deg arc; handles 0, 1, or 2 blocks)
  2. Vanishing Block + Graceful Solo Mode (explains disappearance, re-scouts, runs +/-2 clock-number solo hops, auto-resumes 2-block Leapfrog if second block returns)
  3. Surprise Tall Obstacle Mid-Hop (checkpointed carry swing watches forward ROI; climbs to Z=82mm over tall obstacles)
  4. Human Nudge, Dynamic Drop-Zone Obstacle Rerouting, and 8-deg Wiggle Grasp-Loss Recovery
  5. Live "Robot Brain" HUD Video Recorder (--record-hud -> logs/slimjim_hud_latest.mp4)
  6. Local Offline Piper TTS Narration (70% volume, zero cloud tokens)
"""
import argparse
import os
import random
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


class HudRecorder:
    """Lightweight Robot-Brain HUD MP4 recorder (1280x720, zero lag on Jetson Orin Nano)."""
    def __init__(self, enabled: bool, out_path: Path):
        self.enabled = enabled
        self.out_path = out_path
        self.writer = None
        self.frames = 0
        if enabled:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(out_path), fourcc, 4.0, (1280, 720))

    def record(self, frame, title: str, subtitle: str = "", cup_uv=ALIGN_CUP_UV, obj_uv=None, cnt=None, color=(0, 255, 0), repeat: int = 2):
        if not self.enabled or self.writer is None or frame is None:
            return
        img = annotate(frame, title, subtitle, cup_uv=cup_uv, obj_uv=obj_uv, cnt=cnt, color=color)
        if img.shape[1] != 1280 or img.shape[0] != 720:
            img = cv2.resize(img, (1280, 720))
        for _ in range(repeat):
            self.writer.write(img)
            self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print(f"[HUD] Saved {self.frames} frames to {self.out_path}", flush=True)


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


def scout_workspace(bot, hud: HudRecorder):
    """Full 1:00 -> 11:00 (330 -> 30 deg) thorough scout: never cuts short, counts 0, 1, or 2 blocks."""
    say("Scouting the workspace from 1 o'clock to 11 o'clock.")
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.06)
    SCOUT_S, SCOUT_E = 171.0, 151.0
    best = {"white": (0.0, None), "red": (0.0, None)}
    # Full 1:00 (330 deg) -> 11:00 (30 deg) sweep (every 30 deg = every clock hour!)
    sweep_r = [330.0, 300.0, 270.0, 240.0, 210.0, 180.0, 150.0, 120.0, 90.0, 60.0, 30.0]
    print("=== SCOUT PHASE: Full 1:00 -> 11:00 sweep (330 -> 30 deg) ===", flush=True)
    for rt in sweep_r:
        bot.move_joints_deg({"r": rt, "s": SCOUT_S, "e": SCOUT_E}, vel_deg_s=26.0, settle_s=0.40, enforce_bounds=False)
        f = bot.grab_clean_frame()
        spotted_txt = []
        for col in ("white", "red"):
            _, area, uv = segment_color(bot, f, col)
            if uv is not None and uv[0] <= 1060.0 and area >= 10000.0:
                spotted_txt.append(f"{col}:{area:.0f}")
                if area > best[col][0]:
                    best[col] = (area, rt)
                    print(f"  [SCOUT] Spotted {col.upper()} at r={rt:.1f} (~{r_to_clock(rt)} o'clock) area={area:.0f}", flush=True)
        hud.record(f, f"SCOUTING {r_to_clock(rt)} O'CLOCK (r={rt:.0f})", " | ".join(spotted_txt) or "scanning...", cup_uv=ALIGN_CUP_UV, color=(0, 220, 255), repeat=2)

    known = {col: float(best[col][1]) for col in ("white", "red") if best[col][1] is not None}
    if len(known) == 2:
        say(f"Scout complete! Found white at {r_to_clock(known['white'])} o'clock, and red at {r_to_clock(known['red'])} o'clock.", block=True)
    elif len(known) == 1:
        col = next(iter(known))
        say(f"Scout complete! I only see the {col} block at {r_to_clock(known[col])} o'clock.", block=True)
    else:
        say("Scout complete! I don't see any blocks on the table.", block=True)
    return known


def scan_expanding(bot, color: str, hint_r: float):
    """Expanding-arc clock scan starting at hint_r, covering [5, 355] deg."""
    bot._send("g.l")
    bot._send("v.m")
    time.sleep(0.05)
    offsets = [0.0, -20.0, +20.0, -45.0, +45.0, -80.0, +80.0, -120.0, +120.0, -165.0, +165.0, -220.0, +220.0]
    visited = []
    for off in offsets:
        rt = round(max(5.0, min(355.0, float(hint_r) + off)), 1)
        if any(abs(rt - v) < 12.0 for v in visited):
            continue
        visited.append(rt)
        bot.move_joints_deg({"r": rt, "s": SCAN_S, "e": SCAN_E}, vel_deg_s=24.0, settle_s=0.50, enforce_bounds=False)
        f = bot.grab_clean_frame()
        _, area, uv = segment_color(bot, f, color)
        if uv is not None and uv[0] <= 1060.0 and area >= 12000.0:
            print(f"  [SCAN] Found {color} at r={rt:.1f} area={area:.0f} uv=({uv[0]:.0f},{uv[1]:.0f})", flush=True)
            return True, rt
    return False, hint_r


def choose_clear_dest(r_from: float, r_other, hop_deg: float = 58.0):
    """Always place ~2 clock numbers (~58 deg) randomly left (+1) or right (-1) of r_other (or r_from in solo mode) within [25, 335]."""
    anchor = float(r_other) if r_other is not None else float(r_from)
    step = float(hop_deg)
    sides = [-1, +1]
    random.shuffle(sides)
    for side in sides:
        cand = round(anchor + side * step, 1)
        if 25.0 <= cand <= 335.0 and abs(cand - r_from) >= 22.0:
            return cand, side
    for side in sides:
        cand = round(anchor + side * step, 1)
        if 25.0 <= cand <= 335.0:
            return cand, side
    side = +1 if anchor < 180.0 else -1
    return round(max(25.0, min(335.0, anchor + side * step)), 1), side


def detect_tall_obstacle(frame) -> tuple:
    """Detect a surprise tall non-wood obstacle in the forward/outer swing ROI (clear of held block under cup)."""
    # ROI: lower-right/outer band (y: 450..710, x: 660..1240) — normally dark wood tabletop!
    roi = frame[450:710, 660:1240]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Dark wood tabletop has low V (<115) or low S+V; a tall obstacle (box/mug/bottle/hand) is much brighter or colorful
    bright_or_color = ((hsv[:, :, 2] >= 135) | ((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 95)))
    frac = float(np.mean(bright_or_color))
    return (frac >= 0.34), frac


def carry_with_obstacle_check(bot, r_dest: float, q_high: dict, held_color: str, round_idx: int, hud: HudRecorder):
    """Swing smoothly in ~28-deg checkpoints; if a surprise tall obstacle appears mid-hop, climb to Z=82mm over it!"""
    r_cur = float(bot.q_cmd_deg["r"])
    s_carry, e_carry = q_high["s"], q_high["e"]
    climbed = False
    bot._send("v.m")
    diff = r_dest - r_cur
    steps = max(1, int(abs(diff) / 28.0))
    for i in range(1, steps + 1):
        rt = round(r_cur + diff * (i / steps), 1)
        bot.move_joints_deg({"r": rt, "s": s_carry, "e": e_carry}, vel_deg_s=24.0, settle_s=0.30, enforce_bounds=False)
        f = bot.grab_clean_frame()
        if i < steps and not climbed:
            obs, frac = detect_tall_obstacle(f)
            if obs:
                print(f"  [OBSTACLE MID-HOP] Tall obstacle detected at r={rt:.1f} (roi_frac={frac:.2f}) -> CLIMBING TO Z=82mm!", flush=True)
                say("Whoa! Tall obstacle in my path. Climbing over it.")
                hud.record(f, f"R{round_idx} TALL OBSTACLE DETECTED!", f"r={rt:.0f} roi={frac:.2f} -> CLIMBING Z=82mm", color=(0, 0, 255), repeat=6)
                cv2.imwrite(str(LOG_DIR / f"hard_r{round_idx}_{held_color}_tall_obstacle.jpg"),
                            annotate(f, f"R{round_idx} TALL OBSTACLE DETECTED!", f"r={rt:.0f} roi={frac:.2f} -> CLIMBING"))
                move_straight_ud(bot, 82.0, vel=18.0, settle=0.50, ds_per_de=METRIC_DS_PER_DE)
                s_carry, e_carry = bot.q_cmd_deg["s"], bot.q_cmd_deg["e"]
                climbed = True
            else:
                hud.record(f, f"R{round_idx} CARRYING {held_color.upper()}", f"r={rt:.0f} -> {r_dest:.0f} path clear", cup_uv=ALIGN_CUP_UV, color=(0, 255, 180), repeat=1)
        else:
            hud.record(f, f"R{round_idx} CARRYING {held_color.upper()}", f"r={rt:.0f} {'(HIGH CLEARANCE)' if climbed else ''}", cup_uv=ALIGN_CUP_UV, color=(0, 255, 180), repeat=1)
    return climbed


def check_dropzone_clear(bot, held_color: str, round_idx: int, r_dest: float, hud: HudRecorder):
    other = "white" if held_color == "red" else "red"
    f_pre = bot.grab_clean_frame()
    cnt_o, area_o, uv_o = segment_color(bot, f_pre, other)
    obs_thresh = 18000.0 if other == "white" else 14000.0
    blocked = bool(uv_o is not None and area_o >= obs_thresh)
    if blocked:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        hud.record(f_pre, f"R{round_idx} DROP ZONE BLOCKED BY {other.upper()}!", f"r={r_dest:.1f} -> REROUTING", cup_uv=ALIGN_CUP_UV, obj_uv=uv_o, cnt=cnt_o, color=(0, 0, 255), repeat=6)
        cv2.imwrite(str(LOG_DIR / f"hard_r{round_idx}_{held_color}_blocked.jpg"),
                    annotate(f_pre, f"R{round_idx} DROP ZONE BLOCKED BY {other.upper()}!", f"r={r_dest:.1f} obs_area={area_o:.0f}",
                             cup_uv=ALIGN_CUP_UV, obj_uv=uv_o, cnt=cnt_o, color=(0, 0, 255)))
    print(f"  [PRE-PLACE CHECK] r={r_dest:.1f} other={other} area={area_o:.0f} -> {'BLOCKED!' if blocked else 'CLEAR'}", flush=True)
    return not blocked


def hard_mode_hop(bot, color: str, known_r: dict, hop_deg: float, round_idx: int, hud: HudRecorder, max_retries: int = 4):
    """Returns ('OK', ...) | ('VANISHED', ...) | ('FAILED', ...)."""
    other = "white" if color == "red" else "red"
    solo = (other not in known_r)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    taunts = [
        f"Going for {color}. Try nudging it!",
        f"Picking up {color}. Try blocking my landing spot!",
        f"Next up, {color}. Try putting a tall obstacle in my way!",
    ]
    say(taunts[(round_idx - 1) % len(taunts)])

    vanished_count = 0
    for attempt in range(1, max_retries + 1):
        found, r_found = scan_expanding(bot, color, known_r.get(color, 180.0))
        if not found:
            vanished_count += 1
            print(f"  [VANISHED] {color} not found anywhere around the clock!", flush=True)
            say(f"Wait! The {color} block vanished! Someone removed it. Going back to scouting.", block=True)
            return "VANISHED"

        known_r[color] = r_found
        say(f"Found {color} at {r_to_clock(r_found)} o'clock.")

        ok_align = bool(align_vertical_ulna(bot, color))
        f_al = bot.grab_clean_frame()
        hud.record(f_al, f"R{round_idx} ALIGNED {color.upper()}", f"r={bot.q_cmd_deg['r']:.1f} s={bot.q_cmd_deg['s']:.1f}", cup_uv=ALIGN_CUP_UV, color=(0, 255, 255), repeat=2)
        if not ok_align:
            vanished_count += 1
            if vanished_count >= 2:
                say(f"Wait! The {color} block disappeared during alignment. Going back to scouting.", block=True)
                return "VANISHED"
            say("Target moved! Re-acquiring.")
            continue

        # Exact dead-center cup offset + canonical straight-down kiss (SUCTION OFF!)
        bot._send("g.l")
        bot._send("v.s")
        time.sleep(0.05)
        q_al = dict(bot.q_cmd_deg)
        r_cup = round(max(2.0, min(358.0, q_al["r"] - 2.2)), 2)
        s_cup = round(q_al["s"] + 1.25, 2)
        e_cup = round(q_al["e"] + 1.58, 2)
        bot.move_joints_deg({"r": r_cup, "s": s_cup, "e": e_cup}, vel_deg_s=12.0, settle_s=0.65, enforce_bounds=False)
        r_lock = r_cup
        known_r[color] = r_lock
        z_kiss = round(-2.5 - 1.55 * max(0.0, q_al["s"] - 164.5) - (2.0 if color == "red" else 0.0), 1)
        print(f"  [R{round_idx} {color.upper()} try {attempt}] Straight DOWN to kiss z={z_kiss}mm (SUCTION OFF, r_lock={r_lock:.1f})", flush=True)
        move_straight_ud(bot, z_kiss, vel=10.0, settle=0.90, ds_per_de=METRIC_DS_PER_DE)

        f_kiss = bot.grab_clean_frame()
        kissed, a_k, dist_k, cnt_k, uv_k = verify_true_kiss(bot, f_kiss, color)
        hud.record(f_kiss, f"R{round_idx} {color.upper()} KISS={kissed} (SUCTION OFF)", f"area={a_k:.0f} margin={dist_k:+.1f}px",
                   cup_uv=(455.0, 375.0), obj_uv=uv_k, cnt=cnt_k, color=(0, 255, 0) if kissed else (0, 0, 255), repeat=4)
        cv2.imwrite(str(LOG_DIR / f"hard_r{round_idx}_{color}_kiss.jpg"),
                    annotate(f_kiss, f"R{round_idx} {color.upper()} KISS={kissed} (SUCTION OFF)", f"area={a_k:.0f} margin={dist_k:+.1f}px",
                             cup_uv=(455.0, 375.0), obj_uv=uv_k, cnt=cnt_k, color=(0, 255, 0) if kissed else (0, 0, 255)))
        print(f"  [R{round_idx} {color.upper()}] STATIONARY KISS: kissed={kissed} area={a_k:.0f} margin={dist_k:+.1f}px", flush=True)
        if not kissed:
            say("Target moved! Re-acquiring.")
            move_straight_ud(bot, Z_SCAN_MM, vel=14.0, settle=0.55, ds_per_de=METRIC_DS_PER_DE)
            continue

        # Confirmed stationary kiss -> stationary suction seal
        bot._send("g.s")
        time.sleep(0.85)

        # Straight UP lift + 8-deg wiggle lift check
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
        hud.record(f2, f"R{round_idx} {color.upper()} WIGGLE held={held}", f"shift={uv_shift:.1f}px ratio={ratio:.2f}",
                   cup_uv=ALIGN_CUP_UV, obj_uv=uv2, cnt=cnt2, color=(0, 255, 0) if held else (0, 0, 255), repeat=4)
        cv2.imwrite(str(LOG_DIR / f"hard_r{round_idx}_{color}_lift.jpg"),
                    annotate(f2, f"R{round_idx} {color.upper()} WIGGLE held={held}", f"shift={uv_shift:.1f}px ratio={ratio:.2f}",
                             cup_uv=ALIGN_CUP_UV, obj_uv=uv2, cnt=cnt2, color=(0, 255, 0) if held else (0, 0, 255)))
        print(f"  [R{round_idx} {color.upper()}] WIGGLE CHECK: held={held} shift={uv_shift:.1f}px ratio={ratio:.2f}", flush=True)
        if not held:
            bot._send("g.l")
            say("Lost grasp! Recovering.")
            time.sleep(0.3)
            continue

        # Choose destination (~2 clock numbers away) & announce reasoning!
        r_other = None if solo else known_r[other]
        r_dest, _ = choose_clear_dest(r_lock, r_other, hop_deg=hop_deg)
        if solo:
            say(f"I only see the {color} block, so I will move it two clock numbers from {r_to_clock(r_lock)} o'clock to {r_to_clock(r_dest)} o'clock.")
        else:
            say(f"I see {other} at {r_to_clock(r_other)} o'clock, so I will put the {color} block at {r_to_clock(r_dest)} o'clock.")

        # Carry swing with mid-hop tall-obstacle detection + pre-place drop-zone check!
        for reroute_try in range(3):
            carry_with_obstacle_check(bot, r_dest, q_high, color, round_idx, hud)
            if solo or check_dropzone_clear(bot, color, round_idx, r_dest, hud):
                if reroute_try > 0:
                    say("Drop zone clear.")
                break
            say("Drop zone blocked! Rerouting.")
            known_r[other] = r_dest
            r_dest, _ = choose_clear_dest(r_dest, known_r[other], hop_deg=hop_deg)

        # Gentle straight-down put-down to table -> release suction
        bot._send("v.s")
        move_straight_ud(bot, round(z_kiss + 2.5, 1), vel=10.0, settle=0.80, ds_per_de=METRIC_DS_PER_DE)
        bot._send("g.l")
        time.sleep(0.35)
        f_put = bot.grab_clean_frame()
        hud.record(f_put, f"R{round_idx} GENTLE PUT COMPLETE", f"{color.upper()} placed at {r_to_clock(r_dest)} o'clock", color=(0, 255, 0), repeat=3)
        bot._send("v.m")
        move_straight_ud(bot, Z_SCAN_MM, vel=16.0, settle=0.50, ds_per_de=METRIC_DS_PER_DE)
        known_r[color] = r_dest
        return "OK"

    return "FAILED"


def main():
    ap = argparse.ArgumentParser(description="SlimJim Leapfrog: HARD MODE v2.")
    ap.add_argument("--hop-deg", type=float, default=58.0)
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--duration-min", type=float, default=0.0)
    ap.add_argument("--record-hud", action="store_true", help="Record Robot-Brain HUD video to logs/slimjim_hud_latest.mp4.")
    args = ap.parse_args()

    hud = HudRecorder(args.record_hud, LOG_DIR / "slimjim_hud_latest.mp4")
    hops_done = 0
    exit_code = 0
    t0 = time.time()
    deadline = (t0 + args.duration_min * 60.0) if args.duration_min > 0 else None

    bot = open_picker()
    try:
        say("Leapfrog hard mode engaged. Go ahead, try to mess with me!", block=True)
        known_r = scout_workspace(bot, hud)
        rnd = 0
        solo_streak = 0
        last_color = None

        while True:
            if deadline is not None:
                if time.time() >= deadline:
                    break
            elif hops_done >= args.max_rounds:
                break

            if len(known_r) == 0:
                time.sleep(4.0)
                known_r = scout_workspace(bot, hud)
                continue

            # Pick next color (alternating in 2-block mode; single block in solo mode)
            if len(known_r) == 2:
                solo_streak = 0
                if last_color is None:
                    color = "white" if known_r["white"] <= known_r["red"] else "red"
                else:
                    color = "red" if last_color == "white" else "white"
            else:
                color = next(iter(known_r))
                solo_streak += 1

            rnd += 1
            mode_tag = "SOLO" if len(known_r) == 1 else "LEAPFROG"
            print(f"\n=== HARD MODE {mode_tag} HOP {hops_done+1}/{args.max_rounds} ({color.upper()}) | known={known_r} ===", flush=True)
            res = hard_mode_hop(bot, color, known_r, args.hop_deg, rnd, hud)

            if res == "OK":
                hops_done += 1
                last_color = color
                # In solo mode, re-scout every 2 hops to check if the missing block came back!
                if len(known_r) == 1 and solo_streak >= 2 and hops_done < args.max_rounds:
                    say("Checking if the other block came back.")
                    known_r = scout_workspace(bot, hud)
                    solo_streak = 0
            elif res == "VANISHED":
                known_r = scout_workspace(bot, hud)
                last_color = None
            else:
                say("Re-scouting the workspace to recover.", block=True)
                known_r = scout_workspace(bot, hud)
                if len(known_r) == 0:
                    exit_code = 2
                    break

        save_state(bot.q_cmd_deg)
        print(f"\n=== HARD MODE v2 COMPLETE: {hops_done} hops in {time.time()-t0:.1f}s | final={known_r} ===", flush=True)
        if exit_code == 0:
            say(f"Hard mode complete! {hops_done} hops, zero stacking!", block=True)
            play_victory()
    finally:
        hud.close()
        try:
            bot._send("g.l")
        except Exception:
            pass
    os._exit(exit_code)


if __name__ == "__main__":
    main()
