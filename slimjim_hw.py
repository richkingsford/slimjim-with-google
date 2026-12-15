"""Shared hardware interface for Slim Jim (Uno STS3215 servos + suction + OAK-D Lite)."""
import glob
import math
import signal
import time
import cv2
import depthai as dai
import numpy as np
import serial

HOME_DEG = {"r": 180, "s": 133, "e": 155}
BOUNDS_DEG = {"r": (90, 270), "s": (64, 270), "e": (90, 270)}
MAX_VEL_DEG_S = 18.0  # <= 0.31 rad/s (physical_robot_safety.md)


class SlimJimHW:
    """Owns the Uno serial port and OAK-D Lite camera in a single process."""

    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.link = None
        self.dev = None
        self.q_rgb = None
        self.K = None
        self.D = None
        self.q_cmd = dict(HOME_DEG)
        self._dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
        self._board = cv2.aruco.CharucoBoard_create(7, 9, 26.0, 16.0, self._dict)
        self._params = cv2.aruco.DetectorParameters_create()
        self._params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    def __enter__(self):
        ports = sorted(glob.glob("/dev/serial/by-id/*"))
        if len(ports) != 1:
            raise RuntimeError(f"Expected 1 serial device, found {ports}")
        self.link = serial.Serial(ports[0], 1000000, timeout=0.05, write_timeout=0.5, exclusive=True)
        signal.signal(signal.SIGINT, self._on_sig)
        signal.signal(signal.SIGTERM, self._on_sig)
        time.sleep(2.2)
        self.link.reset_input_buffer()

        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setVideoSize(self.width, self.height)
        cam.setInterleaved(False)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        xout = pipeline.create(dai.node.XLinkOut)
        xout.setStreamName("rgb")
        cam.video.link(xout.input)

        self.dev = dai.Device(pipeline)
        calib = self.dev.readCalibration()
        self.K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, self.width, self.height), dtype=float)
        self.D = np.array(calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A), dtype=float)
        self.q_rgb = self.dev.getOutputQueue("rgb", maxSize=1, blocking=False)
        for _ in range(10):
            self.q_rgb.get()
        return self

    def _on_sig(self, signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.link is not None:
                self.release_suction()
                self.move_joints_deg(HOME_DEG, vel_deg_s=MAX_VEL_DEG_S)
        finally:
            if self.dev is not None:
                self.dev.close()
                self.dev = None
            if self.link is not None:
                self.link.close()
                self.link = None

    def send(self, cmd):
        self.link.write((cmd + "\n").encode("ascii"))
        self.link.flush()

    def move_home_raw(self):
        self.send("h")
        self.q_cmd = dict(HOME_DEG)
        time.sleep(2.5)

    def move_joints_deg(self, target_deg, vel_deg_s=MAX_VEL_DEG_S, settle_s=0.5):
        clamped = {}
        for axis in ("r", "s", "e"):
            lo, hi = BOUNDS_DEG[axis]
            v = int(round(target_deg[axis]))
            if not lo <= v <= hi:
                raise ValueError(f"{axis}={v} outside bounds [{lo}, {hi}]")
            clamped[axis] = v

        start = dict(self.q_cmd)
        max_delta = max(abs(clamped[a] - start[a]) for a in ("r", "s", "e"))
        if max_delta == 0:
            time.sleep(settle_s)
            return dict(self.q_cmd)

        duration = max(0.35, max_delta / float(vel_deg_s))
        step_dt = 0.08
        steps = max(2, int(math.ceil(duration / step_dt)))
        last_sent = dict(start)
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            for a in ("r", "s", "e"):
                val = int(round(start[a] + (clamped[a] - start[a]) * alpha))
                if val != last_sent[a]:
                    self.send(f"{a}.{val}")
                    last_sent[a] = val
            time.sleep(duration / steps)
        for a in ("r", "s", "e"):
            if last_sent[a] != clamped[a]:
                self.send(f"{a}.{clamped[a]}")
        self.q_cmd = dict(clamped)
        time.sleep(settle_s)
        return dict(self.q_cmd)

    def suck(self):
        self.send("g.s")

    def release_suction(self):
        self.send("g.l")

    def grab_frame(self, flush=4):
        while self.q_rgb.tryGet() is not None:
            pass
        frame = None
        for _ in range(flush):
            frame = self.q_rgb.get().getCvFrame()
        return frame

    def observe_board(self, frame=None):
        if frame is None:
            frame = self.grab_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dict, parameters=self._params)
        if ids is None:
            return {"ok": False, "reason": "no_markers"}
        board_ids = np.asarray(self._board.ids).ravel()
        obj, img, seen = [], [], []
        for c, mid in zip(corners, ids.ravel()):
            idx = np.flatnonzero(board_ids == mid)
            if len(idx) and int(mid) not in seen:
                obj.extend(self._board.objPoints[idx[0]])
                img.extend(c[0])
                seen.append(int(mid))
        if len(seen) < 3:
            return {"ok": False, "reason": f"few_markers:{seen}"}
        obj = np.asarray(obj, np.float32)
        img = np.asarray(img, np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.D)
        if not ok:
            return {"ok": False, "reason": "solvePnP_failed"}
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.D, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        cam_mm = (-R.T @ tvec).ravel()
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.D)
        rms = float(np.sqrt(np.mean(np.sum((proj[:, 0] - img) ** 2, axis=1))))
        return {
            "ok": True,
            "markers": sorted(seen),
            "cam_in_board_mm": cam_mm.tolist(),
            "R_board_to_cam": R.tolist(),
            "t_board_to_cam_mm": tvec.ravel().tolist(),
            "rms_px": round(rms, 3),
        }
