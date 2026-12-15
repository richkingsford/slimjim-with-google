#!/usr/bin/env python3
"""Gemini 4 Argon robotics vision brain for SlimJim on WhiteOrin."""
import json
import os
import pathlib
import re
import time
import cv2
from google import genai
from google.genai import types

ROOT = pathlib.Path("/home/rich/Slim Jim with Google")
ENV_PATH = ROOT / ".env"
DEFAULT_MODEL = "gemini-robotics-er-2-preview"


def load_api_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    os.environ["GEMINI_API_KEY"] = v.strip()
                    return v.strip()
    raise RuntimeError(f"GEMINI_API_KEY not found in env or {ENV_PATH}")


class ArgonBrain:
    def __init__(self, model=DEFAULT_MODEL):
        self.model = model
        self.client = genai.Client(api_key=load_api_key())

    def _encode_jpeg(self, frame_bgr, max_w=640):
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            scale = max_w / float(w)
            frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes()

    def _parse_json(self, text):
        text = text.strip()
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"No JSON object in response: {text!r}")
        return json.loads(m.group(0))

    def locate_block(self, frame_bgr, target_desc="the white square block on the wooden table"):
        """Return pixel coords (u, v) of target block and suction cup, ignoring robot parts/base."""
        h, w = frame_bgr.shape[:2]
        jpg = self._encode_jpeg(frame_bgr)
        prompt = (
            f"You are the vision brain of a tabletop suction-cup robot arm looking straight down.\n"
            f"Locate {target_desc}. IGNORE the robot's white plastic suction bracket, clear silicone tube, "
            f"blue tape, and the robot's own white base platform.\n"
            f"Return ONLY valid JSON with keys:\n"
            f'  "visible": true or false,\n'
            f'  "block_point": [y, x] in 0..1000 normalized coords of the center of the top face of {target_desc} (null if not visible),\n'
            f'  "cup_point": [y, x] in 0..1000 normalized coords of the center of the round rubber suction cup opening,\n'
            f'  "aligned": true if the rubber suction cup opening is directly centered over {target_desc} ready to descend, else false,\n'
            f'  "note": short 5-word description.\n'
        )
        t0 = time.time()
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=jpg, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        dt = time.time() - t0
        data = self._parse_json(resp.text)
        res = {
            "visible": bool(data.get("visible", False)),
            "aligned": bool(data.get("aligned", False)),
            "note": data.get("note", ""),
            "latency_s": round(dt, 2),
            "block_uv": None,
            "cup_uv": None,
        }
        bp = data.get("block_point")
        if isinstance(bp, list) and len(bp) == 2 and bp[0] is not None and bp[1] is not None:
            res["block_uv"] = (round(float(bp[1]) * w / 1000.0, 1), round(float(bp[0]) * h / 1000.0, 1))
        cp = data.get("cup_point")
        if isinstance(cp, list) and len(cp) == 2 and cp[0] is not None and cp[1] is not None:
            res["cup_uv"] = (round(float(cp[1]) * w / 1000.0, 1), round(float(cp[0]) * h / 1000.0, 1))
        return res

    def check_held(self, frame_bgr, target_desc="the white square block"):
        """Verify whether the suction cup is physically holding the block in the air."""
        jpg = self._encode_jpeg(frame_bgr)
        prompt = (
            f"You are the vision brain of a tabletop suction-cup robot arm.\n"
            f"Is {target_desc} currently stuck to / held by the suction cup (lifted off the table)?\n"
            f"Return ONLY valid JSON: "
            f'{{"held": true or false, "note": "short 5-word reason"}}'
        )
        t0 = time.time()
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=jpg, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        dt = time.time() - t0
        data = self._parse_json(resp.text)
        return {"held": bool(data.get("held", False)), "note": data.get("note", ""), "latency_s": round(dt, 2)}


if __name__ == "__main__":
    brain = ArgonBrain()
    for fn, desc in [
        ("look_white_r0.jpg", "the white square block on the wooden table"),
        ("back_308.jpg", "the pink/red square foam block on the wooden table"),
    ]:
        p = ROOT / "logs" / fn
        if p.exists():
            im = cv2.imread(str(p))
            r = brain.locate_block(im, desc)
            print(f"{fn} ({desc}): {r}", flush=True)
