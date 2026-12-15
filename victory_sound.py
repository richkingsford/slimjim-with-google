#!/usr/bin/env python3
"""Generate and play a short 0.55s funny cartoon 'Woo-hoo!' victory sound on WhiteOrin's ReSpeaker Lite."""
import subprocess
import wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WAV_PATH = ROOT / "victory_yay.wav"
SINK = "alsa_output.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.analog-stereo"


def formant_vowel(t, f0_curve, f1, f2, f3=2600.0, sr=16000):
    """Simple glottal pulse train filtered by 3 vowel formants."""
    phase = 2.0 * np.pi * np.cumsum(f0_curve) / sr
    # Rich harmonic buzz (glottal approximation)
    buzz = np.zeros_like(t)
    for k in range(1, 14):
        buzz += (1.0 / k) * np.sin(k * phase)
    # Apply resonant formant peaks via FFT bandpass weighting
    freqs = np.fft.rfftfreq(len(t), 1.0 / sr)
    spec = np.fft.rfft(buzz)
    resp = (
        1.0 / (1.0 + ((freqs - f1) / 90.0) ** 2)
        + 0.65 / (1.0 + ((freqs - f2) / 140.0) ** 2)
        + 0.25 / (1.0 + ((freqs - f3) / 220.0) ** 2)
    )
    out = np.fft.irfft(spec * resp, n=len(t))
    return out


def build_woohoo(out_path: Path = WAV_PATH, sr: int = 16000):
    dur = 0.55
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Syllable 1: "Woo-" (0.00 - 0.20s), rising pitch 280 -> 430 Hz
    n1 = int(0.20 * sr)
    t1 = t[:n1]
    f0_1 = np.linspace(280.0, 430.0, n1)
    env1 = np.sin(np.pi * t1 / 0.20) ** 0.7
    s1 = formant_vowel(t1, f0_1, f1=340.0, f2=880.0, sr=sr) * env1

    # Syllable 2: "-hoo!" (0.20 - 0.55s), cheerful swoop 450 -> 640 -> 540 Hz
    n2 = n - n1
    t2 = np.linspace(0.0, 0.35, n2, endpoint=False)
    f0_2 = 450.0 + 190.0 * np.sin(np.pi * (t2 / 0.35) ** 0.8)
    env2 = (1.0 - np.exp(-t2 / 0.015)) * np.exp(-np.maximum(0.0, t2 - 0.14) / 0.11)
    s2 = formant_vowel(t2, f0_2, f1=380.0, f2=960.0, sr=sr) * env2

    sig = np.concatenate([s1, s2])
    sig = sig / max(1e-6, np.max(np.abs(sig))) * 0.90
    pcm = (sig * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return out_path


def play_victory():
    if not WAV_PATH.exists():
        build_woohoo(WAV_PATH)
    r = subprocess.run(["paplay", f"--device={SINK}", str(WAV_PATH)], capture_output=True, text=True)
    if r.returncode != 0:
        subprocess.run(["aplay", "-D", "plughw:2,0", str(WAV_PATH)], capture_output=True, text=True)


if __name__ == "__main__":
    build_woohoo()
    play_victory()
    print(f"Played 0.55s {WAV_PATH}")

