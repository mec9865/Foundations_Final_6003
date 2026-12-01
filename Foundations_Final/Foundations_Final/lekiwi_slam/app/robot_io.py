"""Thin wrapper around LeRobot's LeKiwi client: front-camera frames in, base velocities out.

The arm is not used for mapping. It is held at the joint positions read when we connect,
because LeKiwi's host expects arm targets in every action.
"""
import time

import numpy as np

import config as C


def _import_lerobot():
    # The module path changed between LeRobot releases; support both.
    try:
        from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    except ImportError:
        try:
            from lerobot.common.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
        except ImportError as e:
            raise SystemExit(
                "Could not import LeRobot's LeKiwi client. Install LeRobot with the LeKiwi extra in this "
                "Python environment (pip install -e '.[lekiwi]' inside the lerobot repo)."
            ) from e
    return LeKiwiClient, LeKiwiClientConfig


def _clamp(v, lim):
    return max(-lim, min(lim, v))


class LeKiwiIO:
    def __init__(self, ip=None, robot_id=None, dry_run=False, camera=None):
        """camera: expect front-camera frames from the host. Defaults to FRONT_CAMERA == "lekiwi";
        False when the camera is plugged into the laptop and the Pi only drives the motors."""
        self.ip = ip or C.LEKIWI_IP
        self.robot_id = robot_id or C.LEKIWI_ID
        self.dry_run = dry_run
        self.camera = (C.FRONT_CAMERA == "lekiwi") if camera is None else camera
        self.robot = None
        self.arm_hold = {}

    def connect(self):
        client_cls, cfg_cls = _import_lerobot()
        self.robot = client_cls(cfg_cls(remote_ip=self.ip, id=self.robot_id))
        self.robot.connect()
        obs = self.observe(timeout=15.0)
        self.arm_hold = {k: float(v) for k, v in obs.items() if k.startswith("arm_") and k.endswith(".pos")}
        if not self.arm_hold:
            print("[robot] warning: no arm joint positions in the observation; sending base commands only")
        if self.camera:
            print(f"[robot] connected to {self.ip}; front image {np.asarray(obs[C.FRONT_CAM_KEY]).shape}")
        else:
            print(f"[robot] connected to {self.ip} (motors only; the camera is on this laptop)")

    def observe(self, timeout=5.0):
        """Latest observation: one with a front-camera image if self.camera, else any non-empty one."""
        deadline = time.monotonic() + timeout
        while True:
            obs = self.robot.get_observation()
            if self.camera:
                img = obs.get(C.FRONT_CAM_KEY)
                if img is not None and np.asarray(img).size > 0:
                    return obs
            elif obs:
                return obs
            if time.monotonic() > deadline:
                if self.camera:
                    raise TimeoutError(
                        f"no '{C.FRONT_CAM_KEY}' frames from the LeKiwi host at {self.ip}. Is lekiwi_host running "
                        f"on the Pi, is the IP right, and is FRONT_CAM_KEY correct? Keys seen: {sorted(obs.keys())}. "
                        "If the camera is plugged into this laptop, set FRONT_CAMERA = \"usb:0\" in config.py."
                    )
                raise TimeoutError(
                    f"no data from the LeKiwi host at {self.ip}. Is lekiwi_host running on the Pi and is the IP right?"
                )
            time.sleep(0.01)

    @staticmethod
    def front_bgr(obs):
        import cv2

        img = np.ascontiguousarray(obs[C.FRONT_CAM_KEY])
        if img.ndim == 3 and C.FRONT_IMAGE_IS_RGB:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    def send(self, vx=0.0, vy=0.0, wz_deg=0.0):
        """Body-frame velocity: vx forward m/s, vy left m/s, wz counter-clockwise deg/s."""
        action = dict(self.arm_hold)
        action["x.vel"] = C.BASE_SIGN_X * _clamp(vx, C.MAX_SPEED_MPS)
        action["y.vel"] = C.BASE_SIGN_Y * _clamp(vy, C.MAX_SPEED_MPS)
        action["theta.vel"] = C.BASE_SIGN_THETA * _clamp(wz_deg, C.MAX_TURN_DEG_S)
        if not self.dry_run and self.robot is not None:
            self.robot.send_action(action)

    def stop(self):
        for _ in range(3):
            self.send(0.0, 0.0, 0.0)
            time.sleep(0.03)

    def disconnect(self):
        if self.robot is None:
            return
        try:
            self.stop()
        finally:
            try:
                self.robot.disconnect()
            except Exception as e:  # already disconnected, host gone, etc.
                print(f"[robot] disconnect: {e}")
            self.robot = None
