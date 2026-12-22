#!/usr/bin/env python3
"""Local offline hands-free voice commander + Piper TTS vocal feedback for SlimJim on WhiteOrin.

Uses ReSpeaker Lite for mic input (faster-whisper tiny.en) and speaker output (piper-tts en_US-lessac-medium).
100% local & offline — zero cloud API calls, zero AI tokens burned.
"""
import argparse
import collections
import glob
import io
import os
import random
import re
import select
import signal
import subprocess
import sys
import time
import wave
import numpy as np
import serial
from faster_whisper import WhisperModel

ROOT = "/home/rich/Slim Jim with Google"
PYTHON = f"{ROOT}/.venv/bin/python3"
PIPER_BIN = f"{ROOT}/.venv/bin/piper"
PIPER_MODEL = f"{ROOT}/.cache/piper/en_US-lessac-medium.onnx"
PA_SINK = "alsa_output.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"
PA_SOURCE = "alsa_input.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"
PA_VOLUME = 45875  # 70% volume
ALSA_DEV = "plughw:0,0"
SAMPLE_RATE = 16000
CHUNK_SEC = 0.25
CHUNK_BYTES = int(SAMPLE_RATE * 2 * CHUNK_SEC)

DAD_JOKES = [
    "Why did the robot go on a diet? Because he had too many bytes!",
    "Why was the robot so bad at soccer? Because he kept kicking up sparks!",
    "What is a robot's favorite snack? Computer chips!",
    "Why did the robot cross the road? Because he was programmed by a chicken!",
    "How do robots eat guacamole? With microchips!",
    "Why did Slim Jim get an A in geometry? Because he always goes straight up and down!",
]

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


def _extract_clock_hour(t: str):
    """Extract clock hour 1..12 from phrases like '10 o clock', 'ten o clock', 'at 12'."""
    m = re.search(r"\b(\d{1,2})\s*o\s*clock\b", t)
    if m and 1 <= int(m.group(1)) <= 12:
        return int(m.group(1))
    for w, n in WORD_NUMS.items():
        if 1 <= n <= 12 and re.search(rf"\b{w}\s*o\s*clock\b", t):
            return n
    m2 = re.search(r"\b(?:at|to)\s+(?:your\s+|its\s+)?(\d{1,2})\b", t)
    if m2 and 1 <= int(m2.group(1)) <= 12:
        return int(m2.group(1))
    return None


def _extract_radius_mm(t: str):
    """Extract radial distance in mm from phrases like '20 millimeters', '40 mm'."""
    m = re.search(r"\b(\d{1,3})\s*(?:millimeters?|millimetres?|mm)\b", t)
    if m:
        return max(0, min(100, int(m.group(1))))
    for w, n in WORD_NUMS.items():
        if re.search(rf"\b{w}\s*(?:millimeters?|millimetres?|mm)\b", t):
            return max(0, min(100, n))
    return 50


def speak(text: str, rec_proc=None):
    """Synthesize and play vocal feedback via local Piper TTS at 50% volume, draining mic echo."""
    if not text:
        return
    print(f"[SLIMJIM SAYS] {text}", flush=True)
    wav_path = "/tmp/slimjim_say.wav"
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        p = subprocess.run(
            [PIPER_BIN, "-m", PIPER_MODEL, "--output_file", wav_path],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )
        if p.returncode == 0 and os.path.exists(wav_path):
            r = subprocess.run(
                ["paplay", f"--device={PA_SINK}", f"--volume={PA_VOLUME}", wav_path],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
            )
            if r.returncode != 0:
                subprocess.run(
                    ["aplay", "-D", ALSA_DEV, "-q", wav_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15.0,
                )
    except Exception as exc:
        print(f"[VOICE] TTS warning: {exc}", flush=True)
    if rec_proc is not None and rec_proc.stdout is not None:
        time.sleep(0.15)
        while select.select([rec_proc.stdout], [], [], 0.0)[0]:
            if not os.read(rec_proc.stdout.fileno(), 65536):
                break


def emergency_stop(active_proc, rec_proc=None):
    print("[VOICE] >>> EMERGENCY STOP! Killing active motion & releasing suction...", flush=True)
    if active_proc is not None and active_proc.poll() is None:
        try:
            active_proc.terminate()
            active_proc.wait(timeout=2.0)
        except Exception:
            try:
                active_proc.kill()
            except Exception:
                pass
    try:
        ports = sorted(glob.glob("/dev/serial/by-id/*"))
        if ports:
            with serial.Serial(ports[0], 1000000, timeout=0.1) as ser:
                ser.write(b"g.l\n")
                ser.flush()
    except Exception as exc:
        print(f"[VOICE] Suction release warning: {exc}", flush=True)
    speak("Stopping now. Suction released.", rec_proc)


def parse_command(text: str, require_wake: bool = True):
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return None
    # Always-on safety stop (no wake word required!)
    if re.search(r"\b(stop|halt|freeze|abort|release)\b", t):
        return ("stop", [], "")

    if require_wake:
        if not re.search(r"\b(slim\s*jim|hey\s*jim|jim|robot)\b", t):
            return None

    # 1a. Leapfrog Hard Mode (voice-triggered with HUD recording!)
    if "hard mode" in t or "hardmode" in t or "challenge" in t:
        return (
            "hard_mode",
            [PYTHON, "-u", f"{ROOT}/leapfrog_hard_mode.py", "--max-rounds", "6", "--record-hud"],
            "Starting leapfrog hard mode with HUD recording!",
        )

    # 1b. Leapfrog demo
    if "leapfrog" in t or "leap frog" in t or "play" in t or "demo" in t:
        return (
            "leapfrog",
            [PYTHON, "-u", f"{ROOT}/leapfrog_demo.py", "--first-color", "white",
             "--white-r", "60", "--red-r", "105", "--goal-r", "360", "--hop-deg", "45", "--max-rounds", "6"],
            "Starting leapfrog!",
        )

    # Identify ordered color mentions (first = target, second = anchor)
    colors = re.findall(r"\b(red|white)\b", t)

    # 2. Relative placement: "put the red brick right next to the white brick above it at its 12 o'clock"
    if len(colors) >= 2 and any(w in t for w in ("put", "place", "move", "next to", "beside", "above", "below", "left", "right", "up", "down")):
        target_c, anchor_c = colors[0], colors[1]
        if target_c != anchor_c:
            rel_hr = _extract_clock_hour(t)
            if rel_hr is None:
                if re.search(r"\b(below|under|bottom|down|south)\b", t):
                    rel_hr = 6
                elif re.search(r"\b(left|west)\b", t):
                    rel_hr = 9
                elif re.search(r"\b(right|east)\b", t):
                    rel_hr = 3
                elif re.search(r"\b(above|top|north)\b", t) or re.search(r"(?<!pick )\bup\b", t):
                    rel_hr = 12
                else:
                    rel_hr = 12
            return (
                f"place_{target_c}_next_to_{anchor_c}",
                [PYTHON, "-u", f"{ROOT}/spatial_commands.py",
                 "--action", "place_relative", "--color", target_c,
                 "--anchor", anchor_c, "--rel-hour", str(rel_hr)],
                f"Putting the {target_c} block next to the {anchor_c} block at its {rel_hr} o'clock.",
            )

    # 3. Polar clock placement: "put the red block at 10 o'clock about 20 millimeters from the center"
    hr = _extract_clock_hour(t)
    if colors and hr is not None and any(w in t for w in ("put", "place", "move", "set", "drop")):
        target_c = colors[0]
        rad_mm = _extract_radius_mm(t)
        return (
            f"place_{target_c}_at_{hr}",
            [PYTHON, "-u", f"{ROOT}/spatial_commands.py",
             "--action", "place_clock", "--color", target_c,
             "--hour", str(hr), "--radius-mm", str(rad_mm)],
            f"Putting the {target_c} block at {hr} o'clock, {rad_mm} millimeters out.",
        )

    # 4. Find / look for a block (scan + center + announce location, no pickup!)
    if colors and any(w in t for w in ("look for", "find", "where", "locate", "search")):
        target_c = colors[0]
        return (
            f"find_{target_c}",
            [PYTHON, "-u", f"{ROOT}/spatial_commands.py", "--action", "find", "--color", target_c],
            f"Looking for the {target_c} block.",
        )

    # 5. Pick up a block (now scans full clock first!)
    if colors and any(w in t for w in ("pick", "grab", "lift")):
        target_c = colors[0]
        return (
            f"pick_{target_c}",
            [PYTHON, "-u", f"{ROOT}/spatial_commands.py", "--action", "pick", "--color", target_c],
            f"Picking up the {target_c} block.",
        )

    # 6. Utility & fun commands
    if "elbow" in t or "check" in t:
        return ("check_elbow", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--check-elbow"], "Checking the elbow servo.")
    if "practice" in t or "drill" in t or "vertical" in t:
        return ("vertical_drill", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "white", "--vertical-drill", "10"], "Running ten straight vertical drills.")
    if "joke" in t or "funny" in t:
        return ("say", [], random.choice(DAD_JOKES))
    if any(w in t for w in ("help", "commands", "what can you do")):
        return ("say", [], "You can say look for white, put red at 10 o'clock, put red next to white at 12 o'clock, play leapfrog, tell me a joke, or stop.")
    if any(w in t for w in ("hello", "hi", "status", "ready", "there")):
        return ("say", [], "Slim Jim is online and ready for your command!")
    return None


def main():
    ap = argparse.ArgumentParser(description="SlimJim offline voice commander (ReSpeaker Lite + faster-whisper + Piper TTS).")
    ap.add_argument("--no-wake", action="store_true", help="Accept commands without saying 'Slim Jim'.")
    ap.add_argument("--model", default="tiny.en", help="Whisper model name (default: tiny.en).")
    ap.add_argument("--rms-thresh", type=float, default=450.0, help="Speech RMS trigger threshold.")
    ap.add_argument("--quiet-startup", action="store_true", help="Skip spoken startup greeting.")
    args = ap.parse_args()

    print(f"[VOICE] Loading faster-whisper ({args.model})...", flush=True)
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    rec = subprocess.Popen(
        ["parecord", f"--device={PA_SOURCE}", "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1", "--raw"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.3)
    if rec.poll() is not None:
        rec = subprocess.Popen(
            ["arecord", "-D", ALSA_DEV, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw", "-q"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    print(f"[VOICE] Listening (wake_word={'OFF' if args.no_wake else 'Slim Jim'}, always-on STOP)...", flush=True)
    if not args.quiet_startup:
        speak("Slim Jim is ready with spatial voice commands.", rec)

    active_proc = None
    active_name = None
    active_log_path = "/tmp/slimjim_cmd.log"
    preroll = collections.deque(maxlen=2)
    speech_buf = []
    silent_chunks = 0
    in_speech = False
    noise_floor = 180.0
    first_rms_logged = False

    def _cleanup(*_):
        rec.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    while True:
        # Check if background robot command finished
        if active_proc is not None and active_proc.poll() is not None:
            rc = active_proc.returncode
            done_name = active_name
            active_proc = None
            active_name = None
            result_line = ""
            try:
                for ln in open(active_log_path).read().splitlines():
                    if ln.startswith("RESULT:"):
                        result_line = ln
            except Exception:
                pass
            if result_line.startswith("RESULT: FOUND"):
                m = re.search(r"FOUND (\w+) hour=(\d+)", result_line)
                if m:
                    speak(f"I found the {m.group(1)} block at {m.group(2)} o'clock!", rec)
                else:
                    speak("Found the block!", rec)
            elif rc == 0:
                speak(f"{done_name.replace('_', ' ')} complete!", rec)
            else:
                speak(f"Sorry, I could not finish {done_name.replace('_', ' ')}.", rec)

        raw = rec.stdout.read(CHUNK_BYTES)
        if not raw:
            break
        pcm = np.frombuffer(raw, dtype=np.int16)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        if not first_rms_logged:
            print(f"[VOICE] Live ReSpeaker mic active (ambient rms={rms:.1f}, thresh={max(args.rms_thresh, noise_floor*2.2):.1f})", flush=True)
            first_rms_logged = True
        thresh = max(args.rms_thresh, noise_floor * 2.2)

        if not in_speech:
            preroll.append(raw)
            if rms >= thresh:
                in_speech = True
                speech_buf = list(preroll)
                silent_chunks = 0
            else:
                noise_floor = 0.92 * noise_floor + 0.08 * rms
        else:
            speech_buf.append(raw)
            if rms < thresh * 0.75:
                silent_chunks += 1
            else:
                silent_chunks = 0
            # End of utterance after 1.25s silence or 8.0s max length (captures full spatial commands!)
            if silent_chunks >= 5 or len(speech_buf) >= 32:
                audio_bytes = b"".join(speech_buf)
                in_speech = False
                speech_buf = []
                silent_chunks = 0

                if len(audio_bytes) < SAMPLE_RATE * 2 * 0.45:
                    continue
                wav_buf = io.BytesIO()
                with wave.open(wav_buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(audio_bytes)
                wav_buf.seek(0)
                t0 = time.time()
                segs, _ = model.transcribe(wav_buf, language="en", beam_size=1)
                text = " ".join(s.text.strip() for s in segs).strip()
                dt = time.time() - t0
                if not text:
                    continue
                print(f"[VOICE] ({dt:.2f}s) Heard: {text!r}", flush=True)
                parsed = parse_command(text, require_wake=(not args.no_wake))
                if parsed is None:
                    continue
                action, cmd, reply = parsed
                if action == "stop":
                    emergency_stop(active_proc, rec)
                    active_proc = None
                    active_name = None
                elif action == "say":
                    speak(reply, rec)
                else:
                    if active_proc is not None and active_proc.poll() is None:
                        speak("I am busy right now. Say stop to interrupt.", rec)
                        continue
                    speak(reply, rec)
                    print(f"[VOICE] Executing {action}: {' '.join(cmd)}", flush=True)
                    log_f = open(active_log_path, "w")
                    active_proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
                    active_name = action


if __name__ == "__main__":
    main()
