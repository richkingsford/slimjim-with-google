#!/usr/bin/env python3
"""Deliberate 3D movement over the ChArUco grid using Google Robotics + 12-bit servo counts."""
import glob
import json
import math
import signal
import sys
import time
from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import serial

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "google_robotics"))
import calibration as gcal
import ibvs as gibvs
import motion_planner as mp

MANUAL_HOME = {"r": 177.0, "s": 154.0, "e": 161.0}
SAFE_BOUNDS = {"r": (145.0, 210.0), "s": (136.0, 170.0), "e": (136.0, 172.0)}
CAM_TO_TIP_Z_MM = 122.2
SOFT_FLOOR_TIP_MM = 5.0    # cam_z >= 127.2 mm
HARD_FLOOR_TIP_MM = -1.0   # cam_z >= 121.2 mm


def deg_to_cnt(deg: float) -> int:
    return int(max(0, min(4095, round(float(deg) * 4095.0 / 360.0))))


class SlimJim3D:
    def __init__(self, start_deg=None):
        self.cal = gcal.load_calibration(ROOT / ".robot_calibration.json")
        self.home_deg = dict(MANUAL_HOME)
        self.bounds = dict(SAFE_BOUNDS)
        self.mjcf_path = str(ROOT / "slimjim.xml")
        self.planner = mp.RobotArmPlanner(self.mjcf_path)

        self.scene = mp.Scene3D()
        soft_cam_z_m = (CAM_TO_TIP_Z_MM + SOFT_FLOOR_TIP_MM) / 1000.0
        self.scene.add_aligned_box(
            "soft_floor",
            [0.091, 0.117, soft_cam_z_m / 2.0],
            [0.40, 0.40, soft_cam_z_m / 2.0],
            group="table",
        )

        self.K = np.array(self.cal["K"], dtype=float)
        self.D = np.array(self.cal["D"], dtype=float)
        self.servo = gibvs.Ibvs(self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2])

        self._dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
        self._board = cv2.aruco.CharucoBoard_create(7, 9, 26.0, 16.0, self._dict)
        self._params = cv2.aruco.DetectorParameters_create()
        self._params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.link = None
        self.dev = None
        self.q_rgb = None
        self.q_cmd_deg = dict(start_deg or self.home_deg)

    def __enter__(self):
        ports = sorted(glob.glob("/dev/serial/by-id/*"))
        if len(ports) != 1:
            raise RuntimeError(f"Expected 1 serial device, found {ports}")
        self.link = serial.Serial(ports[0], 1000000, timeout=0.05, write_timeout=0.5, exclusive=True)
        signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        time.sleep(2.2)
        self.link.reset_input_buffer()
        self._send("v.s")
        time.sleep(0.1)

        p = dai.Pipeline()
        c = p.create(dai.node.ColorCamera)
        c.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        c.setVideoSize(1280, 720)
        c.setInterleaved(False)
        c.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        x = p.create(dai.node.XLinkOut)
        x.setStreamName("rgb")
        c.video.link(x.input)
        self.dev = dai.Device(p)
        self.q_rgb = self.dev.getOutputQueue("rgb", maxSize=1, blocking=False)
        for _ in range(10):
            self.q_rgb.get()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.link is not None:
                self._send("g.l")
                time.sleep(0.08)
                self.move_joints_deg(self.home_deg, vel_deg_s=12.0, settle_s=1.0, enforce_bounds=False)
        finally:
            if self.dev is not None:
                self.dev.close()
                self.dev = None
            if self.link is not None:
                self.link.close()
                self.link = None

    def _send(self, cmd):
        self.link.write((cmd + "\n").encode("ascii"))
        self.link.flush()

    def _send_counts(self, q_deg):
        rc = deg_to_cnt(q_deg["r"])
        sc = deg_to_cnt(q_deg["s"])
        ec = deg_to_cnt(q_deg["e"])
        self._send(f"c.{rc}.{sc}.{ec}")

    def _deg_to_rad_rel(self, q_deg):
        return np.deg2rad([
            q_deg["r"] - self.home_deg["r"],
            q_deg["s"] - self.home_deg["s"],
            q_deg["e"] - self.home_deg["e"],
        ])

    def _rad_rel_to_deg(self, q_rad):
        d = np.rad2deg(q_rad)
        return {
            "r": float(self.home_deg["r"] + d[0]),
            "s": float(self.home_deg["s"] + d[1]),
            "e": float(self.home_deg["e"] + d[2]),
        }

    def _fk_jacobian(self, q_rad):
        eps = np.deg2rad(0.5)
        J = np.zeros((3, 3), dtype=float)
        for j in range(3):
            qp = q_rad.copy(); qp[j] += eps
            qm = q_rad.copy(); qm[j] -= eps
            J[:, j] = (self.planner.fk(qp)[0] - self.planner.fk(qm)[0]) / (2.0 * eps)
        return J

    def move_joints_deg(self, target_deg, vel_deg_s=11.0, settle_s=1.0, enforce_bounds=True):
        clamped = {}
        for a in ("r", "s", "e"):
            v = float(target_deg[a])
            if enforce_bounds:
                lo, hi = self.bounds[a]
                v = max(lo, min(hi, v))
            clamped[a] = round(v, 3)

        start = dict(self.q_cmd_deg)
        max_delta = max(abs(clamped[a] - start[a]) for a in ("r", "s", "e"))
        if max_delta < 0.05:
            self._send_counts(clamped)
            self.q_cmd_deg = dict(clamped)
            time.sleep(settle_s)
            return dict(self.q_cmd_deg)

        dur = max(0.25, max_delta / float(vel_deg_s))
        steps = max(2, int(math.ceil(dur / 0.08)))
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            cur_step = {
                a: start[a] + (clamped[a] - start[a]) * alpha
                for a in ("r", "s", "e")
            }
            self._send_counts(cur_step)
            time.sleep(dur / steps)
        self._send_counts(clamped)
        self.q_cmd_deg = dict(clamped)
        time.sleep(settle_s)
        return dict(self.q_cmd_deg)

    def observe_cam_pose(self, retries=3):
        for _ in range(retries):
            while self.q_rgb.tryGet() is not None:
                pass
            frame = None
            for _ in range(5):
                frame = self.q_rgb.get().getCvFrame()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dict, parameters=self._params)
            if ids is None:
                time.sleep(0.25)
                continue
            n_ch, ch_c, ch_ids = cv2.aruco.interpolateCornersCharuco(
                corners, ids, gray, self._board, cameraMatrix=self.K, distCoeffs=self.D
            )
            cands = []
            if ch_ids is not None and n_ch >= 6:
                ok, rv, tv = cv2.aruco.estimatePoseCharucoBoard(
                    ch_c, ch_ids, self._board, self.K, self.D, None, None
                )
                if ok:
                    obj = np.asarray(self._board.chessboardCorners[ch_ids.ravel()], np.float32)
                    img = np.asarray(ch_c[:, 0], np.float32)
                    R, _ = cv2.Rodrigues(rv)
                    cam_m = (-R.T @ tv).ravel() / 1000.0
                    proj, _ = cv2.projectPoints(obj, rv, tv, self.K, self.D)
                    rms = float(np.sqrt(np.mean(np.sum((proj[:, 0] - img) ** 2, axis=1))))
                    cands.append(("charuco", rms, R, cam_m))

            bids = np.asarray(self._board.ids).ravel()
            obj_l, img_l, seen = [], [], []
            for c, mid in zip(corners, ids.ravel()):
                idx = np.flatnonzero(bids == mid)
                if len(idx) and int(mid) not in seen:
                    obj_l.extend(self._board.objPoints[idx[0]])
                    img_l.extend(c[0])
                    seen.append(int(mid))
            if len(seen) >= 3:
                n_used, rvb, tvb = cv2.aruco.estimatePoseBoard(
                    corners, ids, self._board, self.K, self.D, None, None
                )
                if n_used >= 3 and rvb is not None:
                    obj = np.asarray(obj_l, np.float32)
                    img = np.asarray(img_l, np.float32)
                    R, _ = cv2.Rodrigues(rvb)
                    cam_m = (-R.T @ tvb).ravel() / 1000.0
                    proj, _ = cv2.projectPoints(obj, rvb, tvb, self.K, self.D)
                    rms = float(np.sqrt(np.mean(np.sum((proj[:, 0] - img) ** 2, axis=1))))
                    cands.append(("aruco_board", rms, R, cam_m))

            valid = [c for c in cands if 0.08 <= c[3][2] <= 0.45 and c[2].T[2, 2] < -0.5 and 0.05 < c[1] < 12.0]
            if valid:
                ch = [c for c in valid if c[0] == "charuco" and c[1] < 4.0]
                method, rms, R, cam_m = ch[0] if ch else min(valid, key=lambda c: c[1])
                z_tip_mm = cam_m[2] * 1000.0 - CAM_TO_TIP_Z_MM
                return {
                    "ok": True,
                    "method": method,
                    "pos_m": cam_m,
                    "tip_z_mm": round(float(z_tip_mm), 1),
                    "R_c2b": R.T,
                    "rms_px": round(rms, 3),
                    "n_markers": len(ids),
                }
            time.sleep(0.25)
        return {"ok": False}

    def closed_loop_trim(self, target_m, max_iters=18, tol_mm=2.5, xy_weight=1.0, z_weight=1.0, local_bounds=None):
        """Closed-loop ArUco trim with 12-bit count precision and guarded Broyden Jacobian update."""
        obs = self.observe_cam_pose()
        if not obs["ok"]:
            return obs, []

        bnds = local_bounds or self.bounds
        q_rad_prev = self._deg_to_rad_rel(self.q_cmd_deg)
        p_meas_prev = obs["pos_m"].copy()
        J = self._fk_jacobian(q_rad_prev)
        history = [{
            "iter": 0,
            "q_deg": {k: round(v, 2) for k, v in self.q_cmd_deg.items()},
            "cam_mm": (obs["pos_m"] * 1000).round(1).tolist(),
            "tip_z_mm": obs["tip_z_mm"],
            "err_mm": round(float(np.linalg.norm(obs["pos_m"] - target_m) * 1000.0), 1),
        }]

        for it in range(1, max_iters + 1):
            err_vec = target_m - obs["pos_m"]
            err_mm = float(np.linalg.norm(err_vec) * 1000.0)
            if err_mm <= tol_mm:
                break
            if obs["tip_z_mm"] <= HARD_FLOOR_TIP_MM:
                break

            w_err = np.array([xy_weight * err_vec[0], xy_weight * err_vec[1], z_weight * err_vec[2]])
            scale = min(0.75, 0.78 / max(1.0, xy_weight, z_weight))
            dq_rad = J.T @ np.linalg.solve(J @ J.T + (0.025 ** 2) * np.eye(3), scale * w_err)
            dq_deg = np.clip(np.rad2deg(dq_rad), -5.0, 5.0)
            next_deg = {
                a: round(float(max(bnds[a][0], min(bnds[a][1], self.q_cmd_deg[a] + dq_deg[i]))), 2)
                for i, a in enumerate(("r", "s", "e"))
            }
            if max(abs(next_deg[a] - self.q_cmd_deg[a]) for a in ("r", "s", "e")) < 0.09:
                break
            self.move_joints_deg(next_deg, vel_deg_s=11.0, settle_s=0.95, enforce_bounds=False)
            obs = self.observe_cam_pose()
            if not obs["ok"]:
                break

            q_rad_now = self._deg_to_rad_rel(self.q_cmd_deg)
            dq = q_rad_now - q_rad_prev
            dp = obs["pos_m"] - p_meas_prev
            # Guard Broyden update against noisy edge frames
            if np.linalg.norm(dq) > np.deg2rad(0.25) and np.linalg.norm(dp) < 0.06 and obs.get("rms_px", 99) < 3.0:
                J = J + 0.5 * np.outer(dp - J @ dq, dq) / float(dq @ dq)
            q_rad_prev = q_rad_now
            p_meas_prev = obs["pos_m"].copy()

            history.append({
                "iter": it,
                "q_deg": {k: round(v, 2) for k, v in self.q_cmd_deg.items()},
                "cam_mm": (obs["pos_m"] * 1000).round(1).tolist(),
                "tip_z_mm": obs["tip_z_mm"],
                "err_mm": round(float(np.linalg.norm(obs["pos_m"] - target_m) * 1000.0), 1),
            })
        return obs, history

    def move_to_tip_3d(self, target_tip_mm, max_trim_iters=14, tol_mm=2.8, allow_soft_floor=False):
        x_mm, y_mm, z_tip_mm = target_tip_mm
        if z_tip_mm < HARD_FLOOR_TIP_MM:
            raise ValueError(f"Hard floor violation: z_tip={z_tip_mm} mm < {HARD_FLOOR_TIP_MM} mm")
        if z_tip_mm < SOFT_FLOOR_TIP_MM:
            if not allow_soft_floor:
                raise ValueError(f"Soft floor violation: z_tip={z_tip_mm} mm < {SOFT_FLOOR_TIP_MM} mm")
            print(f"ALERT: Violating soft safety floor (z={z_tip_mm}mm < {SOFT_FLOOR_TIP_MM}mm) — being this close to the ground makes me uncomfortable!", flush=True)
        target_m = np.array([x_mm, y_mm, z_tip_mm + CAM_TO_TIP_Z_MM], dtype=float) / 1000.0

        if z_tip_mm >= 20.0:
            q_seed = self._deg_to_rad_rel({"r": self.q_cmd_deg["r"], "s": 160.0, "e": 149.0})
            bnds = {"r": (145.0, 215.0), "s": (140.0, 170.0), "e": (136.0, 162.0)}
        else:
            q_seed = self._deg_to_rad_rel(self.q_cmd_deg)
            bnds = self.bounds

        ik = self.planner.solve_ik(target_m, q_seed=q_seed, scene=self.scene, ignore_obstacles=("table",), num_restarts=16)
        q_goal_deg = self._rad_rel_to_deg(ik["q"])
        q_goal_deg = {a: round(float(max(bnds[a][0], min(bnds[a][1], q_goal_deg[a]))), 2) for a in ("r", "s", "e")}
        self.move_joints_deg(q_goal_deg, vel_deg_s=11.0, settle_s=1.1, enforce_bounds=False)

        obs, history = self.closed_loop_trim(target_m, max_iters=max_trim_iters, tol_mm=tol_mm, local_bounds=bnds)
        return {
            "ok": obs.get("ok", False),
            "target_tip_mm": list(target_tip_mm),
            "final_cam_mm": (obs["pos_m"] * 1000).round(1).tolist() if obs.get("ok") else None,
            "final_tip_z_mm": obs.get("tip_z_mm"),
            "final_err_mm": history[-1]["err_mm"] if history else None,
            "q_deg": {k: round(v, 2) for k, v in self.q_cmd_deg.items()},
            "iters": history,
        }
