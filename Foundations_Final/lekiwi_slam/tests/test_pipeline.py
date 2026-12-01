"""Exercise the Python side without ORB-SLAM3 or the robot. Needs numpy + opencv-python.

    python tests/test_pipeline.py

1. SlamBridge against fake_mono_pipe.py (real subprocess, real protocol).
2. map_run.startup() against a simulated robot + simulated SLAM: checks that the
   start-up state machine strafes, initializes and recovers the true map scale.
3. map_run.postprocess() on the result: floor PLY, trajectory CSV, top-down PNG.
"""
import csv
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "app"))

import config as C  # noqa: E402
import geometry as G  # noqa: E402
import map_run  # noqa: E402
from slam_bridge import OK, NOT_INITIALIZED, SlamBridge, SlamPose  # noqa: E402

W, H = 64, 48


def write_settings(d):
    p = os.path.join(d, "s.yaml")
    with open(p, "w") as f:
        f.write(f"%YAML:1.0\nCamera1.fx: 50.0\nCamera1.fy: 50.0\nCamera1.cx: 32.0\nCamera1.cy: 24.0\n"
                f"Camera.width: {W}\nCamera.height: {H}\n")
    return p


def test_bridge():
    with tempfile.TemporaryDirectory() as d:
        # SlamBridge runs [binary, vocab, settings, outdir]; use python + script as binary + "vocab".
        b = SlamBridge(sys.executable, os.path.join(HERE, "fake_mono_pipe.py"), write_settings(d), d)
        states = []
        for i in range(12):
            img = np.full((H, W, 3), i, np.uint8)
            pose = b.step(img, ts=0.0)  # same ts every time: the bridge must make them increasing
            states.append(pose.state)
        assert states[:5] == [NOT_INITIALIZED] * 5 and states[5:] == [OK] * 7, states
        assert math.isclose(pose.t[0], 0.11) and pose.n_points == 120
        try:
            b.step(np.zeros((H + 1, W), np.uint8))
            raise AssertionError("wrong frame size should be rejected")
        except ValueError:
            pass
        assert b.close() == 3
        assert os.path.exists(os.path.join(d, "map_points.ply"))
        log = open(os.path.join(d, "orbslam.log")).read()
        assert "must go to stderr" in log


class SimWorld:
    """Simulated LeKiwi + ORB-SLAM3: the base integrates commanded velocity (with wheel slip),
    SLAM initializes after 0.1 m of travel and reports camera poses in a random world frame
    at an unknown scale."""

    def __init__(self, true_scale, slip, T_bc):
        self.x = self.y = self.yaw = 0.0
        self.cmd = (0.0, 0.0, 0.0)
        self.t_last = time.monotonic()
        self.travel = 0.0
        self.true_scale, self.slip, self.T_bc = true_scale, slip, T_bc
        rng = np.random.default_rng(3)
        from slam_bridge import quat_to_R
        q = rng.normal(size=4)
        self.Gw = np.eye(4)
        self.Gw[:3, :3] = quat_to_R(*(q / np.linalg.norm(q)))
        self.Gw[:3, 3] = rng.normal(size=3)
        self.seq = 0

    def advance(self):
        now = time.monotonic()
        dt, self.t_last = now - self.t_last, now
        vx, vy, wz = self.cmd
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = (vx * c - vy * s) * dt * self.slip, (vx * s + vy * c) * dt * self.slip
        self.x, self.y, self.yaw = self.x + dx, self.y + dy, self.yaw + math.radians(wz) * dt
        self.travel += math.hypot(dx, dy)

    # robot interface
    def send(self, vx=0.0, vy=0.0, wz_deg=0.0):
        self.advance()
        self.cmd = (vx, vy, wz_deg)

    # camera source interface
    def read(self):
        return np.zeros((H, W, 3), np.uint8), time.monotonic()

    def close(self):
        pass

    # slam interface
    def step(self, frame, ts):
        self.advance()
        Tb = np.eye(4)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        Tb[:2, :2] = [[c, -s], [s, c]]
        Tb[:2, 3] = (self.x, self.y)
        Tc = G.inv(self.T_bc) @ Tb @ self.T_bc
        Tc[:3, 3] /= self.true_scale
        Twc = self.Gw @ Tc
        state = OK if self.travel > 0.1 else NOT_INITIALIZED
        self.seq += 1
        return SlamPose(self.seq, state, False, 100, Twc, (1.0, 0, 0, 0), ts)


def test_startup_and_postprocess():
    import cv2

    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: -1
    cv2.destroyAllWindows = lambda: None
    import builtins
    builtins.input = lambda *a, **k: ""

    # speed things up 10x so the test runs in a couple of seconds
    C.INIT_STRAFE_SPEED_MPS, C.SETTLE_S = 0.8, 0.1
    C.MAX_SPEED_MPS = 1.0
    C.ODOM_FACTOR_Y = 0.9                    # as if measured with check_base.py
    C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M, C.CAM_OFFSET_Y_M = 0.18, 20.0, 0.12, 0.0
    T_bc = G.T_base_cam(C.CAM_HEIGHT_M, C.CAM_TILT_DEG, C.CAM_OFFSET_X_M, C.CAM_OFFSET_Y_M)
    sim = SimWorld(true_scale=0.42, slip=0.9, T_bc=T_bc)

    with tempfile.TemporaryDirectory() as d:
        session = map_run.Session(sim, sim, sim, d)
        scale, T_ref, info = map_run.startup(session)
        err = abs(scale - 0.42) / 0.42
        print(f"    recovered scale {scale:.4f} (true 0.42, error {err * 100:.1f}%), info {info}")
        assert err < 0.05, scale
        assert info["rotation_during_strafe_deg"] < 1e-6

        # a little mapping motion, then post-process
        session.phase = "mapping"
        session.move_for(0.5, 0.0, 10.0, 0.3)
        session.close()
        with open(os.path.join(d, "map_points.ply"), "w") as f:
            P_floor = np.array([[1.0, 0.0, 0.0], [1.5, 0.5, 0.4], [2.0, -0.3, 0.9]])
            T_cb = G.inv(T_bc)
            Pc = (T_cb[:3, :3] @ P_floor.T + T_cb[:3, 3:4]) / sim.true_scale
            ref_world = T_ref  # world pose of the reference camera
            Pw = (ref_world[:3, :3] @ Pc + ref_world[:3, 3:4]).T
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(Pw)}\nproperty float x\nproperty float y\n"
                    "property float z\nend_header\n")
            np.savetxt(f, Pw)
        map_run.postprocess(d, scale, T_ref, info, 3)
        back = G.read_ply(os.path.join(d, "map_points_floor.ply"))
        assert np.allclose(back, P_floor, atol=0.05 * 2.0), back   # within the scale error
        for name in ("map_topdown.png", "trajectory_floor.csv", "summary.json", "poses.csv"):
            assert os.path.exists(os.path.join(d, name)), name
        traj = np.loadtxt(os.path.join(d, "trajectory_floor.csv"), delimiter=",", skiprows=1)
        assert traj[-1, 0] > 0.05, traj[-1]          # moved forward during the mapping motion
        summary = json.load(open(os.path.join(d, "summary.json")))
        assert summary["floor_map"]["points"] == 3
        rows = list(csv.DictReader(open(os.path.join(d, "poses.csv"))))
        assert {r["phase"] for r in rows} >= {"scale strafe", "mapping"}


if __name__ == "__main__":
    for name in ("test_bridge", "test_startup_and_postprocess"):
        globals()[name]()
        print(f"ok  {name}")
    print("all pipeline tests passed")
