#!/usr/bin/env python3
"""Dual-object (green bar / red cube) pick-and-place with estimatePoseBoard, z<=8mm suction, z<=6mm pick, and Yay! victory sound."""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "google_robotics"))
import rgb_localization as grgb
from slimjim_3d import SlimJim3D, CAM_TO_TIP_Z_MM
from victory_sound import play_victory

CUP_UV = (565.2, 352.0)
BAR_Z_PLANE_M = 0.015
LEVEL_SE_SUM_DEG = 315.0
CAM_TO_TIP_REAL_MM = 122.2


def annotate(img, title, subtitle, cup_uv=CUP_UV, obj_uv=None, cnt=None, color=(0, 255, 0)):
    vis = img.copy()
    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (0, 255, 255), 2)
    if obj_uv is not None:
        cv2.circle(vis, (int(obj_uv[0]), int(obj_uv[1])), 9, (255, 160, 0), -1)
    cv2.circle(vis, (int(cup_uv[0]), int(cup_uv[1])), 11, (0, 0, 255), 3)
    cv2.rectangle(vis, (10, 10), (1260, 92), (0, 0, 0), -1)
    cv2.putText(vis, title, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 255, 255), 2)
    cv2.putText(vis, subtitle, (22, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.76, color, 2)
    return vis


class DualPicker(SlimJim3D):
    def grab_clean_frame(self):
        while self.q_rgb.tryGet() is not None:
            pass
        frame = None
        for _ in range(5):
            frame = self.q_rgb.get().getCvFrame()
        return frame

    def segment_object(self, frame, color="green"):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if color == "green":
            mask = cv2.inRange(hsv, np.array([32, 45, 45]), np.array([88, 255, 255]))
        elif color == "red":
            m1 = cv2.inRange(hsv, np.array([0, 75, 115]), np.array([5, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([166, 65, 115]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        elif color == "purple":
            mask = cv2.inRange(hsv, np.array([130, 30, 65]), np.array([168, 255, 255]))
        else:
            raise ValueError(f"Unknown color: {color}")
        mask[:140, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        k_close = 25 if color == "purple" else 15
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, mask, 0.0, None
        cnt = max(cnts, key=cv2.contourArea)
        area_max = float(cv2.contourArea(cnt))
        if area_max < 1200.0:
            return None, mask, area_max, None
        # Merge nearby contour pieces (e.g. split by suction tube/white streaks) so centroid never ping-pongs
        m_main = cv2.moments(cnt)
        cx0, cy0 = float(m_main["m10"] / m_main["m00"]), float(m_main["m01"] / m_main["m00"])
        mask_largest = np.zeros_like(mask)
        area = 0.0
        for c in cnts:
            ac = float(cv2.contourArea(c))
            if ac >= 1200.0:
                mc = cv2.moments(c)
                if mc["m00"] > 0:
                    cx, cy = float(mc["m10"] / mc["m00"]), float(mc["m01"] / mc["m00"])
                    if np.hypot(cx - cx0, cy - cy0) < 380.0:
                        cv2.drawContours(mask_largest, [c], -1, 255, -1)
                        area += ac
        m = cv2.moments(mask_largest)
        if m["m00"] <= 0:
            return None, mask, 0.0, None
        uv = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
        return cnt, mask_largest, area, uv

    def _pose_or_fk(self):
        obs = self.observe_cam_pose(retries=3)
        if obs.get("ok"):
            obs = dict(obs)
            obs["tip_z_mm"] = round(float(obs["pos_m"][2] * 1000.0 - CAM_TO_TIP_REAL_MM), 1)
            return obs
        q_rad = self._deg_to_rad_rel(self.q_cmd_deg)
        pos_m, rot = self.planner.fk(q_rad)
        return {
            "ok": False,
            "pos_m": pos_m,
            "R_c2b": rot,
            "tip_z_mm": round(float(pos_m[2] * 1000.0 - CAM_TO_TIP_REAL_MM), 1),
        }

    def localize(self, color="green"):
        obs = self._pose_or_fk()
        frame = self.grab_clean_frame()
        cnt, mask, area, uv = self.segment_object(frame, color=color)
        if cnt is None:
            return {"ok": False, "reason": f"no_{color}", "area": area, "frame": frame, "obs": obs}
        T_world_cam = np.eye(4, dtype=float)
        T_world_cam[:3, :3] = obs["R_c2b"]
        T_world_cam[:3, 3] = obs["pos_m"]
        pose = grgb.ray_plane_contour_pose(mask, self.K, T_world_cam, BAR_Z_PLANE_M)
        if pose is None:
            return {"ok": False, "reason": "ray_plane_none", "area": area, "frame": frame, "obs": obs}
        return {
            "ok": True,
            "board_ok": obs.get("ok", False),
            "xy_mm": [round(float(pose["x_m"] * 1000.0), 1), round(float(pose["y_m"] * 1000.0), 1)],
            "uv": [round(uv[0], 1), round(uv[1], 1)],
            "area": area,
            "obs": obs,
            "frame": frame,
            "cnt": cnt,
        }

    def align_to_cup(self, color="green", z_hover_mm=26.0, max_iters=10, tol_px=25.0):
        last_ok = None
        for it in range(max_iters):
            loc = self.localize(color)
            if not loc.get("ok"):
                break
            last_ok = loc
            u, v = loc["uv"]
            obs = loc["obs"]
            du, dv = abs(u - CUP_UV[0]), abs(v - CUP_UV[1])
            print(f"    align({color}@{z_hover_mm}) it={it}: uv={loc['uv']} du={du:.1f} dv={dv:.1f} tip_z={obs['tip_z_mm']}", flush=True)
            if du <= tol_px and dv <= tol_px + 5.0:
                return loc, True

            ray_obj = obs["R_c2b"] @ (np.linalg.inv(self.K) @ np.array([u, v, 1.0]))
            ray_cup = obs["R_c2b"] @ (np.linalg.inv(self.K) @ np.array([CUP_UV[0], CUP_UV[1], 1.0]))
            t_o = (BAR_Z_PLANE_M - obs["pos_m"][2]) / ray_obj[2]
            t_c = (BAR_Z_PLANE_M - obs["pos_m"][2]) / ray_cup[2]
            dxy = 0.34 * ((obs["pos_m"] + t_o * ray_obj) - (obs["pos_m"] + t_c * ray_cup))[:2]

            q_rad = self._deg_to_rad_rel(self.q_cmd_deg)
            J = self._fk_jacobian(q_rad)
            dz_m = ((z_hover_mm + CAM_TO_TIP_REAL_MM) / 1000.0) - obs["pos_m"][2]
            dpos = np.array([dxy[0], dxy[1], 0.35 * dz_m])
            dq_rad = J.T @ np.linalg.solve(J @ J.T + (0.03 ** 2) * np.eye(3), dpos)
            dq_deg = np.rad2deg(dq_rad)
            dq_deg[0] = np.clip(dq_deg[0], -2.8, 2.8)
            dq_deg[1] = np.clip(dq_deg[1], -2.5, 2.5)
            dq_deg[2] = np.clip(dq_deg[2], -2.5, 2.5)
            bnds = {"r": self.bounds["r"], "s": (146.0, 170.0), "e": (140.0, 169.0)}
            nxt = {a: round(float(max(bnds[a][0], min(bnds[a][1], self.q_cmd_deg[a] + dq_deg[i]))), 2) for i, a in enumerate(("r", "s", "e"))}
            self.move_joints_deg(nxt, vel_deg_s=10.0, settle_s=0.8, enforce_bounds=False)
        loc_end = self.localize(color)
        final = loc_end if loc_end.get("ok") else last_ok
        ok = bool(final and final.get("ok") and abs(final["uv"][0] - CUP_UV[0]) <= tol_px + 15.0)
        return final, ok

    def level_head(self):
        s_cur = self.q_cmd_deg["s"]
        e_lvl = max(self.bounds["e"][0], min(176.5, round(LEVEL_SE_SUM_DEG - s_cur, 2)))
        if abs(self.q_cmd_deg["e"] - e_lvl) > 0.3:
            self.move_joints_deg({"r": self.q_cmd_deg["r"], "s": s_cur, "e": e_lvl}, vel_deg_s=9.0, settle_s=0.6, enforce_bounds=False)

    def descend_to_z(self, color="green", z_target_mm=5.8, min_safe_z_mm=4.5, suck_at_z_mm=None, max_steps=28, init_anchor=None):
        anchor_s, anchor_z = init_anchor if init_anchor is not None else (None, None)
        last_z = 30.0
        suction_on = False
        log_f = (ROOT / "z_training_log.jsonl").open("a")
        try:
            for step in range(max_steps):
                obs = self.observe_cam_pose(retries=3)
                if obs.get("ok"):
                    z_cur = round(float(obs["pos_m"][2] * 1000.0 - CAM_TO_TIP_REAL_MM), 1)
                    anchor_s = self.q_cmd_deg["s"]
                    anchor_z = z_cur
                    src = f"{obs['method']}, rms={obs['rms_px']}"
                    # Log training row for grid-free Z calibration
                    fr = self.grab_clean_frame()
                    _, _, area, _ = self.segment_object(fr, color=color)
                    log_f.write(json.dumps({
                        "color": color, "q": dict(self.q_cmd_deg), "tip_z_mm": z_cur,
                        "area_px": round(area, 1), "method": obs["method"], "rms": obs["rms_px"],
                    }) + "\n")
                elif anchor_s is not None:
                    z_cur = round(float(anchor_z - 1.20 * (anchor_s - self.q_cmd_deg["s"])), 1)
                    src = "anchor_dS"
                else:
                    print(f"    descend step={step}: no board anchor, stopping", flush=True)
                    break

                last_z = z_cur
                if suck_at_z_mm is not None and not suction_on and z_cur <= suck_at_z_mm:
                    print(f"    descend step={step}: tip_z={z_cur:.1f}mm <= {suck_at_z_mm}mm -> SUCTION ON (g.s)", flush=True)
                    self._send("g.s")
                    suction_on = True
                    time.sleep(0.15)
                print(f"    descend step={step}: tip_z={z_cur:.1f}mm ({src}) q={self.q_cmd_deg}", flush=True)
                if z_cur <= z_target_mm or z_cur <= min_safe_z_mm or self.q_cmd_deg["e"] >= 176.5:
                    break
                delta = 0.8 if z_cur < 14.0 else 1.4
                ns = max(self.bounds["s"][0], round(self.q_cmd_deg["s"] - delta, 2))
                ne = min(176.5, round(LEVEL_SE_SUM_DEG - ns, 2))
                self.move_joints_deg({"r": self.q_cmd_deg["r"], "s": ns, "e": ne}, vel_deg_s=9.0, settle_s=0.75, enforce_bounds=False)
        finally:
            log_f.close()
        return last_z, suction_on

    def find_object(self, color="green"):
        for r_try in (165.0, 155.0, 177.0, 192.0):
            self.move_joints_deg({"r": r_try, "s": 164.0, "e": 151.0}, vel_deg_s=11.0, settle_s=0.9, enforce_bounds=False)
            loc = self.localize(color)
            if loc.get("ok"):
                return loc
        return {"ok": False}

    def run_trial(self, trial_idx: int, color: str):
        print(f"\n================ {color.upper()} TRIAL {trial_idx} ================", flush=True)
        self._send("g.l")
        r_reset = 158.0 if self.q_cmd_deg["r"] > 175.0 else 196.0
        self.move_joints_deg({"r": r_reset, "s": 164.0, "e": 151.0}, vel_deg_s=11.0, settle_s=0.9, enforce_bounds=False)
        loc0 = self.find_object(color)
        if not loc0.get("ok"):
            return {"trial": trial_idx, "color": color, "ok": False, "reason": f"{color}_not_found"}
        x0, y0 = loc0["xy_mm"]
        print(f"  [1] BEFORE: ({x0}, {y0})mm uv={loc0['uv']} area={loc0['area']:.0f}", flush=True)
        img1 = annotate(loc0["frame"], f"{color.upper()} T{trial_idx} 1. BEFORE", f"xy=({x0},{y0})mm uv={loc0['uv']}", obj_uv=loc0["uv"], cnt=loc0["cnt"])

        # 2. Hover align -> mid-Z (12mm) -> re-center -> level -> pick z<=6mm
        aligned, _ = self.align_to_cup(color, z_hover_mm=26.0, max_iters=10, tol_px=25.0)
        self.level_head()
        obs_h = self.observe_cam_pose(retries=3)
        anc_h = (self.q_cmd_deg["s"], round(float(obs_h["pos_m"][2]*1000 - CAM_TO_TIP_REAL_MM), 1)) if obs_h.get("ok") else None
        self.descend_to_z(color, z_target_mm=12.0, min_safe_z_mm=11.0, suck_at_z_mm=None, max_steps=16, init_anchor=anc_h)

        # Mid-Z re-center (with slight lead for final 6mm drop)
        aligned_mid, ok_stage = self.align_to_cup(color, z_hover_mm=12.0, max_iters=6, tol_px=25.0)
        self.level_head()
        print(f"  [2] STAGED@12mm: uv={aligned_mid['uv']} ok={ok_stage} s+e={self.q_cmd_deg['s']+self.q_cmd_deg['e']:.1f}", flush=True)
        img2 = annotate(aligned_mid["frame"], f"{color.upper()} T{trial_idx} 2. STAGED@12mm", f"uv={aligned_mid['uv']} s+e={self.q_cmd_deg['s']+self.q_cmd_deg['e']:.1f}", obj_uv=aligned_mid["uv"], cnt=aligned_mid["cnt"])

        obs_m = self.observe_cam_pose(retries=3)
        anc_m = (self.q_cmd_deg["s"], round(float(obs_m["pos_m"][2]*1000 - CAM_TO_TIP_REAL_MM), 1)) if obs_m.get("ok") else None
        pick_z, sucked = self.descend_to_z(color, z_target_mm=5.8, min_safe_z_mm=4.5, suck_at_z_mm=8.0, max_steps=26, init_anchor=anc_m)
        print(f"  [3a] PICKED: tip_z={pick_z}mm sucked={sucked}", flush=True)
        time.sleep(1.1)

        # 3. Lift & transit
        self.move_joints_deg({"r": self.q_cmd_deg["r"], "s": 164.0, "e": 151.0}, vel_deg_s=10.0, settle_s=0.9, enforce_bounds=False)
        r_new = self.q_cmd_deg["r"] + 15.0 if self.q_cmd_deg["r"] <= 177.0 else self.q_cmd_deg["r"] - 15.0
        self.move_joints_deg({"r": r_new, "s": 164.0, "e": 151.0}, vel_deg_s=10.0, settle_s=1.0, enforce_bounds=False)

        loc_lift = self.localize(color)
        min_area = 90000.0 if color == "green" else 38000.0
        lift_moved = float(np.hypot(loc_lift["xy_mm"][0] - x0, loc_lift["xy_mm"][1] - y0)) if loc_lift.get("ok") else 0.0
        lift_ok = bool(sucked and loc_lift.get("ok") and loc_lift.get("area", 0) >= min_area and abs(loc_lift["uv"][0] - CUP_UV[0]) <= 150.0 and lift_moved >= 10.0)
        print(f"  [3b] LIFT VERIFY: ok={lift_ok} area={loc_lift.get('area',0):.0f} uv={loc_lift.get('uv')} lift_moved={lift_moved:.1f}mm", flush=True)
        img3 = annotate(loc_lift["frame"], f"{color.upper()} T{trial_idx} 3. LIFT ({'HELD' if lift_ok else 'DROPPED'})",
                        f"uv={loc_lift.get('uv')} area={loc_lift.get('area',0):.0f}", obj_uv=loc_lift.get("uv"), cnt=loc_lift.get("cnt"),
                        color=(0, 255, 0) if lift_ok else (0, 0, 255))

        # 4. Gentle place + Honest Reset + Verify
        obs_l = self.observe_cam_pose(retries=3)
        anc_l = (self.q_cmd_deg["s"], round(float(obs_l["pos_m"][2]*1000 - CAM_TO_TIP_REAL_MM), 1)) if obs_l.get("ok") else None
        self.descend_to_z(color, z_target_mm=10.5, min_safe_z_mm=8.5, suck_at_z_mm=None, max_steps=18, init_anchor=anc_l)
        self._send("g.l")
        time.sleep(0.9)
        self.move_joints_deg({"r": self.q_cmd_deg["r"], "s": 164.0, "e": 151.0}, vel_deg_s=11.0, settle_s=0.9, enforce_bounds=False)

        r_away = r_new + 15.0 if r_new < 190.0 else r_new - 15.0
        self.move_joints_deg({"r": r_away, "s": 164.0, "e": 151.0}, vel_deg_s=11.0, settle_s=0.8, enforce_bounds=False)
        self.grab_clean_frame()
        self.move_joints_deg({"r": r_new, "s": 164.0, "e": 151.0}, vel_deg_s=11.0, settle_s=0.9, enforce_bounds=False)

        loc1 = self.localize(color)
        if not loc1.get("ok"):
            loc1 = self.find_object(color)
        x1, y1 = loc1.get("xy_mm", [0.0, 0.0]) if loc1.get("ok") else (0.0, 0.0)
        moved_mm = round(float(np.hypot(x1 - x0, y1 - y0)), 1) if loc1.get("ok") else 0.0
        passed = bool(lift_ok and loc1.get("ok") and moved_mm >= 7.0)
        print(f"  [4] VERIFIED: AFTER=({x1},{y1})mm MOVED={moved_mm}mm PASS={passed}", flush=True)
        img4 = annotate(loc1["frame"], f"{color.upper()} T{trial_idx} 4. PLACED ({'PASS' if passed else 'FAIL'})",
                        f"({x0},{y0})->({x1},{y1}) | MOVED={moved_mm}mm", obj_uv=loc1.get("uv"), cnt=loc1.get("cnt"),
                        color=(0, 255, 0) if passed else (0, 0, 255))

        sheet = np.vstack([
            np.hstack([cv2.resize(img1, (640, 360)), cv2.resize(img2, (640, 360))]),
            np.hstack([cv2.resize(img3, (640, 360)), cv2.resize(img4, (640, 360))]),
        ])
        cv2.imwrite(str(ROOT / f"dual_{color}_t{trial_idx}.jpg"), sheet)
        if passed:
            play_victory()
        return {"trial": trial_idx, "color": color, "ok": passed, "lift_ok": lift_ok, "pick_z": pick_z, "moved_mm": moved_mm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", choices=["green", "red"], default="green")
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args()
    results = []
    with DualPicker() as bot:
        for t in range(1, args.trials + 1):
            res = bot.run_trial(t, args.color)
            results.append(res)
            (ROOT / f"dual_{args.color}_results.json").write_text(json.dumps(results, indent=2))
            print(f"  [RESULT] {res}", flush=True)
    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"\n=== {args.color.upper()} SUMMARY: {n_ok}/{len(results)} PASSED ===", flush=True)


if __name__ == "__main__":
    main()

