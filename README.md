# SlimJim with Google Robotics

Autonomous **6-hop Leapfrog**, hardened straight-vertical suction pick-and-place, and offline voice control for the **SlimJim** 3-DOF + suction robot arm running on an NVIDIA Jetson Orin Nano.

## Technology Stack
- **Google DeepMind Antigravity + Robotics Plugin** — Workflow orchestration, safety guardrails, and reusable robotics skills.
- **MuJoCo (`mujoco 3.17.0` + `slimjim.xml`)** — Forward kinematics, workspace calibration (`.robot_calibration.json`), and 3D coordinate frames.
- **Google Robotics Helpers (`google_robotics/`)** — Camera-to-base calibration, RGB localization, visual servoing, and motion planning helpers.
- **Gemini Robotics-ER 2 (`google-genai`, `gemini-robotics-er-2-preview`)** — Open-vocabulary VLM pointing and pick-and-place (`argon_brain.py`, `er2_pick_place.py`).
- **Luxonis OAK-D Lite (`depthai`) + OpenCV** — Eye-in-hand closed-loop XY alignment, unified convex-hull stationary kiss verification, and 8° wiggle lift confirmation.
- **Seeed ReSpeaker Lite + `faster-whisper` (`tiny.en`)** — Local offline voice commands (`voice_commander.py`, wake word `"Slim Jim"`, always-on `"stop"`).

## Key Engineering Breakthroughs
- **True straight-vertical Z-axis motion (`ds/de = -0.909`)** keeping the forearm/ulna vertical with `< 1 mm` lateral drift (verified over ChArUco drills).
- **Constant-Z radial alignment (`de = +1.32 * ds`)** and direct straight-down descent with suction **OFF** until a stationary camera-verified kiss is confirmed.
- **Unified convex-hull kiss check** bridging nozzle/hose occlusion when the suction cup lands dead-center on a block.
- **8° `r`-wiggle lift verification** (`uv_shift <= 95 px`, `area_ratio >= 0.35`) to guarantee the block is actually held before swinging.
- **Collision-free clock leapfrog** with `>= 45°` clearance and automatic CW/CCW reversal at `[25°, 335°]` bounds, plus gentle table put-down (`z = 0 mm`).

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your GEMINI_API_KEY

# Hardware elbow preflight
python3 -u straight_pick_skill.py --check-elbow

# Run 6-hop collision-free Leapfrog (White @ 11:00, Red @ 10:00)
python3 -u leapfrog_demo.py --first-color white --white-r 60 --red-r 105 --goal-r 360 --hop-deg 45 --max-rounds 6

# Start offline voice commander ("Slim Jim, play leapfrog" / "stop")
python3 -u voice_commander.py
```
