#!/usr/bin/env python3
"""Build a map with ORB-SLAM3 from the LeKiwi front camera.

  python app/map_run.py                      # robot: start-up strafe + scale, then drive with the keyboard
  python app/map_run.py --skip-startup       # robot, no automatic strafe (use SCALE_OVERRIDE or no metric map)
  python app/map_run.py --source usb:0       # camera on this laptop, move it by hand (no robot)
  python app/map_run.py --source run1.mkv    # offline, recorded video

Keys in the camera window (robot mode):
  w/s forward/back   a/d strafe left/right   q/e turn left/right   space stop   x or Esc finish
Ctrl-C in the terminal also stops the robot and saves.

Outputs in runs/<timestamp>/: poses.csv, map_points.ply (SLAM units), KeyFrameTrajectory.txt,
orbslam.log, summary.json and, when the scale and camera mount are known,
map_points_floor.ply (metres, floor frame) and map_topdown.png.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import config as C
import geometry as G
from camera_source import open_source
from slam_bridge import LOST, OK, SlamBridge, quat_to_R


class EndOfStream(Exception):
    pass


class FinishRequested(Exception):
    pass


class Session:
    """One loop step = read a frame, track it, send the base command, log, draw."""

    def __init__(self, source, slam, robot, run_dir):
        self.source, self.slam, self.robot = source, slam, robot
        self.phase = "start"
        self.last_pose = None
        self.key = -1
        self._csv_file = open(os.path.join(run_dir, "poses.csv"), "w", newline="")
        self.csv = csv.writer(self._csv_file)
        self.csv.writerow(["t", "phase", "seq", "state", "n_points", "tx", "ty", "tz", "qw", "qx", "qy", "qz",
                           "cmd_vx", "cmd_vy", "cmd_wz_deg"])

    def tick(self, vx=0.0, vy=0.0, wz_deg=0.0):
        frame, ts = self.source.read()
        if frame is None:
            raise EndOfStream()
        pose = self.slam.step(frame, ts)
        if self.robot is not None:
            self.robot.send(vx, vy, wz_deg)
        self.last_pose = pose
        self.csv.writerow([f"{ts:.4f}", self.phase, pose.seq, pose.state, pose.n_points,
                           *(f"{v:.6f}" for v in pose.t), *(f"{v:.6f}" for v in pose.quat),
                           f"{vx:.3f}", f"{vy:.3f}", f"{wz_deg:.2f}"])
        self._draw(frame, pose, vx, vy, wz_deg)
        if self.key in (ord("x"), 27):
            raise FinishRequested()
        return pose

    def _draw(self, frame, pose, vx, vy, wz):
        img = frame.copy()
        color = (0, 180, 0) if pose.ok else ((0, 165, 255) if pose.state != LOST else (0, 0, 255))
        cv2.rectangle(img, (0, 0), (img.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(img, f"{self.phase}  SLAM {pose.state_name}  pts {pose.n_points}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"cmd vx {vx:+.2f} vy {vy:+.2f} wz {wz:+.0f}   [wasd qe, space stop, x finish]", (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow("lekiwi map_run", img)
        self.key = cv2.waitKey(1) & 0xFF

    def move_for(self, vx, vy, wz, duration, stop_when=None):
        """Drive at a fixed velocity for `duration` s, or until stop_when(pose) is true.
        Returns (pose, seconds the command was active, stopped_early)."""
        t_start = time.monotonic()
        pose, early = None, False
        while time.monotonic() - t_start < duration:
            pose = self.tick(vx, vy, wz)
            if stop_when is not None and stop_when(pose):
                early = True
                break
        pose = self.tick(0, 0, 0)          # the stop command
        return pose, time.monotonic() - t_start, early

    def hold(self, seconds):
        t_end = time.monotonic() + seconds
        pose = self.tick()
        while time.monotonic() < t_end:
            pose = self.tick()
        return pose

    def close(self):
        self._csv_file.close()


def startup(session):
    """Strafe until monocular SLAM initializes, then strafe a known distance to measure the scale.
    Returns (scale_m_per_unit or None, reference Twc, info dict)."""
    v = C.INIT_STRAFE_SPEED_MPS
    print("\n=== Start-up ===")
    print(f"The robot will strafe up to {C.INIT_MAX_DIST_M:.1f} m LEFT, then {C.SCALE_STRAFE_DIST_M:.1f} m RIGHT.")
    print("Clear that space, point the camera at a well-lit, cluttered scene (no blank walls).")
    input("Press Enter to start (Ctrl-C to abort)... ")

    direction = +1
    for attempt in range(1, C.INIT_ATTEMPTS + 1):
        side = "left" if direction > 0 else "right"
        session.phase = f"init {attempt}/{C.INIT_ATTEMPTS}"
        session.hold(0.5)
        print(f"[startup] attempt {attempt}: strafing {side} until SLAM initializes")
        _, _, initialized = session.move_for(0, direction * v, 0, C.INIT_MAX_DIST_M / v, stop_when=lambda p: p.ok)
        pose = session.hold(C.SETTLE_S)
        if not initialized or not pose.ok:
            print(f"[startup] no initialization (state {pose.state_name}); trying the other way")
            direction = -direction
            continue
        print(f"[startup] SLAM initialized, {pose.n_points} tracked points")

        if C.SCALE_OVERRIDE:
            print(f"[startup] using SCALE_OVERRIDE = {C.SCALE_OVERRIDE}")
            return C.SCALE_OVERRIDE, pose.Twc, {"method": "override"}

        session.phase = "scale strafe"
        T_ref = pose.Twc.copy()
        p0 = pose.t.copy()
        _, active_s, lost = session.move_for(0, -direction * v, 0, C.SCALE_STRAFE_DIST_M / v,
                                             stop_when=lambda p: not p.ok)
        pose = session.hold(C.SETTLE_S)
        if lost or not pose.ok:
            print(f"[startup] tracking dropped during the scale strafe ({pose.state_name}); retrying")
            direction = -direction
            continue

        commanded = v * active_s
        slam_dist = float(np.linalg.norm(pose.t - p0))
        try:
            scale = G.strafe_scale(commanded, C.ODOM_FACTOR_Y, slam_dist)
        except ValueError as e:
            print(f"[startup] {e}; retrying")
            continue
        rel = np.linalg.inv(T_ref) @ pose.Twc
        rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rel[:3, :3]) - 1) / 2))))
        info = {"method": "strafe", "commanded_m": commanded, "odom_factor_y": C.ODOM_FACTOR_Y,
                "slam_units": slam_dist, "rotation_during_strafe_deg": rot_deg}
        print(f"[startup] scale = {scale:.4f} m per SLAM unit "
              f"({commanded * C.ODOM_FACTOR_Y:.3f} m / {slam_dist:.4f} units)")
        if rot_deg > 5:
            print(f"[startup] warning: SLAM saw {rot_deg:.1f} deg of rotation during a pure strafe. "
                  "The scale may be off; check BASE_SIGN_* and the calibration.")
        return scale, T_ref, info

    raise RuntimeError(
        "SLAM did not initialize. Check: calibration values in the yaml, a textured well-lit scene, "
        "focus fixed, and that the camera isn't seeing mostly floor. See runs/*/orbslam.log."
    )


def teleop(session, robot):
    session.phase = "mapping"
    print("\n=== Mapping === drive with w/a/s/d (move), q/e (turn) in the camera window; x to finish.")
    print("Tips: move slowly, turn while moving rather than spinning in place, return to the start to close the loop.")
    keymap = {
        ord("w"): (C.TELEOP_SPEED_MPS, 0, 0), ord("s"): (-C.TELEOP_SPEED_MPS, 0, 0),
        ord("a"): (0, C.TELEOP_SPEED_MPS, 0), ord("d"): (0, -C.TELEOP_SPEED_MPS, 0),
        ord("q"): (0, 0, C.TELEOP_TURN_DEG_S), ord("e"): (0, 0, -C.TELEOP_TURN_DEG_S),
    }
    cmd, cmd_until, was_ok = (0, 0, 0), 0.0, False
    while True:
        now = time.monotonic()
        active = cmd if (robot is not None and now < cmd_until) else (0, 0, 0)
        pose = session.tick(*active)
        k = session.key
        if k in keymap:
            cmd, cmd_until = keymap[k], time.monotonic() + C.TELEOP_HOLD_S
        elif k == ord(" "):
            cmd_until = 0.0
        if was_ok and not pose.ok:  # tracking dropped: stop and let the driver back up to known ground
            cmd_until = 0.0
            print(f"[mapping] tracking {pose.state_name}: stopped. Back up slowly toward a mapped area.")
        was_ok = pose.ok


def postprocess(run_dir, scale, T_ref, startup_info, n_saved):
    summary = {"scale_m_per_slam_unit": scale, "startup": startup_info, "map_points_saved": n_saved,
               "mount": {"height_m": C.CAM_HEIGHT_M, "tilt_deg": C.CAM_TILT_DEG,
                         "offset_x_m": C.CAM_OFFSET_X_M, "offset_y_m": C.CAM_OFFSET_Y_M}}
    ply = os.path.join(run_dir, "map_points.ply")
    if scale and T_ref is not None and C.mount_known() and os.path.exists(ply):
        T_bc = G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M, C.CAM_OFFSET_Y_M)
        ff = G.FloorFrame(T_ref, scale, T_bc)
        P = ff.points(G.read_ply(ply))
        G.write_ply(os.path.join(run_dir, "map_points_floor.ply"), P)
        traj = []
        with open(os.path.join(run_dir, "poses.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["state"]) == OK:
                    T = np.eye(4)
                    T[:3, :3] = quat_to_R(*(float(row[k]) for k in ("qw", "qx", "qy", "qz")))
                    T[:3, 3] = [float(row[k]) for k in ("tx", "ty", "tz")]
                    traj.append(ff.base_pose(T))
        traj = np.array(traj).reshape(-1, 3)
        np.savetxt(os.path.join(run_dir, "trajectory_floor.csv"), traj, delimiter=",",
                   header="x_m,y_m,yaw_rad", comments="", fmt="%.4f")
        shape = G.topdown_png(os.path.join(run_dir, "map_topdown.png"), P, traj[:, :2],
                              C.MAP_RES_M, C.MAP_Z_MIN_M, C.MAP_Z_MAX_M)
        if len(P):
            floorish = P[P[:, 2] < np.percentile(P[:, 2], 10)]
            summary["lowest_10pct_points_median_height_m"] = float(np.median(floorish[:, 2]))
        summary["floor_map"] = {"points": int(len(P)), "png_size": list(shape)}
        print(f"[map] floor-frame map: {len(P)} points -> map_points_floor.ply, map_topdown.png")
    else:
        print("[map] floor-frame map skipped (needs the scale, a reference pose and the camera mount values)")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="lekiwi", help="lekiwi | usb:0 | udp:5000 | path/to/video")
    ap.add_argument("--skip-startup", action="store_true", help="no automatic strafe / scale measurement")
    ap.add_argument("--no-viewer", action="store_true", help="hide the ORB-SLAM3 3D viewer")
    args = ap.parse_args()

    use_robot = args.source == "lekiwi"
    C.validate(robot=use_robot)
    run_dir = os.path.join(C.RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"[run] output: {run_dir}")

    robot = slam = source = session = None
    scale, T_ref, info, n_saved = C.SCALE_OVERRIDE, None, {}, None
    try:
        if use_robot:
            from robot_io import LeKiwiIO
            robot = LeKiwiIO()
            robot.connect()
        slam = SlamBridge(C.MONO_PIPE, C.VOCAB, C.SLAM_SETTINGS, run_dir, viewer=C.SLAM_VIEWER and not args.no_viewer)
        source = open_source(args.source, slam.width, slam.height, robot=robot)
        session = Session(source, slam, robot, run_dir)
        if use_robot and not args.skip_startup:
            scale, T_ref, info = startup(session)
        teleop(session, robot)
    except (KeyboardInterrupt, FinishRequested):
        print("\n[run] finishing")
    except EndOfStream:
        print("[run] end of video")
    finally:
        if robot is not None:
            robot.disconnect()
        if slam is not None:
            n_saved = slam.close()
            print(f"[slam] saved {n_saved} map points" if n_saved is not None else "[slam] map not saved")
        if source is not None:
            source.close()
        if session is not None:
            session.close()
        cv2.destroyAllWindows()
        try:
            postprocess(run_dir, scale, T_ref, info, n_saved)
        except Exception as e:  # never lose the raw outputs because of post-processing
            print(f"[map] post-processing failed: {e}")
        print(f"[run] done: {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
