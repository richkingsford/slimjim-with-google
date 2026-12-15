#!/usr/bin/env python3
"""Local hands-free voice command listener for SlimJim using ReSpeaker Lite + faster-whisper (tiny.en)."""
import argparse
import glob
import io
import os
import re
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
ALSA_DEV = "plughw:0,0"
SAMPLE_RATE = 16000
CHUNK_SEC = 0.25
CHUNK_BYTES = int(SAMPLE_RATE * 2 * CHUNK_SEC)


def emergency_stop(active_proc):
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


def parse_command(text: str, require_wake: bool = True):
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return None
    # Always-on safety stop (no wake word required!)
    if re.search(r"\b(stop|halt|freeze|abort|release)\b", t):
        return ("stop", [])

    if require_wake:
        if not re.search(r"\b(slim\s*jim|hey\s*jim|jim|robot)\b", t):
            return None

    if "leapfrog" in t or "leap frog" in t or "play" in t or "demo" in t:
        return ("leapfrog", [PYTHON, "-u", f"{ROOT}/leapfrog_demo.py", "--first-color", "white", "--white-r", "60", "--red-r", "105", "--goal-r", "360", "--hop-deg", "45", "--max-rounds", "6"])
    if "white" in t and any(w in t for w in ("pick", "grab", "lift", "block", "brick")):
        return ("pick_white", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "white"])
    if "red" in t and any(w in t for w in ("pick", "grab", "lift", "block", "brick")):
        return ("pick_red", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "red"])
    if "elbow" in t or "check" in t:
        return ("check_elbow", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--check-elbow"])
    return None


def main():
    ap = argparse.ArgumentParser(description="SlimJim local voice commander (ReSpeaker Lite + faster-whisper).")
    ap.add_argument("--no-wake", action="store_true", help="Accept commands without saying 'Slim Jim'.")
    ap.add_argument("--model", default="tiny.en", help="Whisper model name (default: tiny.en).")
    ap.add_argument("--rms-thresh", type=float, default=900.0, help="Speech RMS trigger threshold.")
    args = ap.parse_args()

    print(f"[VOICE] Loading faster-whisper ({args.model})...", flush=True)
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    print(f"[VOICE] Listening on {ALSA_DEV} (wake_word={'OFF' if args.no_wake else 'Slim Jim'}, always-on STOP)...", flush=True)

    rec = subprocess.Popen(
        ["arecord", "-D", ALSA_DEV, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw", "-q"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    active_proc = None
    speech_buf = []
    silent_chunks = 0
    in_speech = False
    noise_floor = 350.0

    def _cleanup(*_):
        rec.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    while True:
        raw = rec.stdout.read(CHUNK_BYTES)
        if not raw:
            break
        pcm = np.frombuffer(raw, dtype=np.int16)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        thresh = max(args.rms_thresh, noise_floor * 2.4)

        if not in_speech:
            if rms >= thresh:
                in_speech = True
                speech_buf = [raw]
                silent_chunks = 0
            else:
                noise_floor = 0.92 * noise_floor + 0.08 * rms
        else:
            speech_buf.append(raw)
            if rms < thresh * 0.75:
                silent_chunks += 1
            else:
                silent_chunks = 0
            # End of utterance after 0.75s silence or 4.5s max length
            if silent_chunks >= 3 or len(speech_buf) >= 18:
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
                action, cmd = parsed
                if action == "stop":
                    emergency_stop(active_proc)
                    active_proc = None
                else:
                    if active_proc is not None and active_proc.poll() is None:
                        print(f"[VOICE] Busy running previous task; say 'stop' to interrupt.", flush=True)
                        continue
                    print(f"[VOICE] Executing {action}: {' '.join(cmd)}", flush=True)
                    active_proc = subprocess.Popen(cmd)


if __name__ == "__main__":
    main()
