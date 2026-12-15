#!/usr/bin/env python3
"""Local offline hands-free voice commander + Piper TTS vocal feedback for SlimJim on WhiteOrin.

Uses ReSpeaker Lite for both mic input (faster-whisper tiny.en) and speaker output (piper-tts en_US-lessac-medium).
100% local & offline — zero cloud API calls, zero AI tokens burned.
"""
import argparse
import collections
import glob
import io
import os
import random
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
PIPER_BIN = f"{ROOT}/.venv/bin/piper"
PIPER_MODEL = f"{ROOT}/.cache/piper/en_US-lessac-medium.onnx"
PA_SINK = "alsa_output.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"
PA_SOURCE = "alsa_input.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"
PA_VOLUME = 32768  # 50% volume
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


def speak(text: str, rec_proc=None):
    """Synthesize and play vocal feedback via local Piper TTS, draining mic echo afterward."""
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
    # Drain any audio captured while speaking so SlimJim doesn't hear himself!
    if rec_proc is not None and rec_proc.stdout is not None:
        import select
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

    if "leapfrog" in t or "leap frog" in t or "play" in t or "demo" in t:
        return (
            "leapfrog",
            [PYTHON, "-u", f"{ROOT}/leapfrog_demo.py", "--first-color", "white",
             "--white-r", "60", "--red-r", "105", "--goal-r", "360", "--hop-deg", "45", "--max-rounds", "6"],
            "Starting leapfrog!",
        )
    if "white" in t and any(w in t for w in ("pick", "grab", "lift", "block", "brick")):
        return ("pick_white", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "white"], "Picking up the white block.")
    if "red" in t and any(w in t for w in ("pick", "grab", "lift", "block", "brick")):
        return ("pick_red", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "red"], "Picking up the red block.")
    if "elbow" in t or "check" in t:
        return ("check_elbow", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--check-elbow"], "Checking the elbow servo.")
    if "practice" in t or "drill" in t or "vertical" in t:
        return ("vertical_drill", [PYTHON, "-u", f"{ROOT}/straight_pick_skill.py", "--color", "white", "--vertical-drill", "10"], "Running ten straight vertical drills.")
    if "joke" in t or "funny" in t:
        return ("say", [], random.choice(DAD_JOKES))
    if any(w in t for w in ("help", "commands", "what can you do")):
        return ("say", [], "You can say play leapfrog, pick white, pick red, check elbow, practice, tell me a joke, or stop.")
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
    # Explicitly capture from ReSpeaker Lite PulseAudio source (full-duplex with paplay!)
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
        speak("Slim Jim voice commander is ready. Say Slim Jim followed by your command.", rec)

    active_proc = None
    active_name = None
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
            if rc == 0:
                speak(f"{done_name.replace('_', ' ')} complete!", rec)
            else:
                speak(f"{done_name.replace('_', ' ')} stopped early.", rec)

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
                    active_proc = subprocess.Popen(cmd)
                    active_name = action


if __name__ == "__main__":
    main()
