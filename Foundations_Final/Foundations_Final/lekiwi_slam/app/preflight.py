#!/usr/bin/env python3
"""Check that everything needed for a mapping run is in place. Nothing moves.

    python app/preflight.py           # build, files, Python packages, display, ORB-SLAM3 smoke test
    python app/preflight.py --robot   # also check the network path to the Pi (lekiwi_host running)
    python app/preflight.py --quick   # skip the ORB-SLAM3 smoke test (it loads the vocabulary, ~30 s)

Exit code 1 if anything FAILs.
"""
import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile

import config as C

results = []


def report(status, what, hint=""):
    results.append(status)
    mark = {"PASS": "\033[32mPASS\033[0m", "WARN": "\033[33mWARN\033[0m", "FAIL": "\033[31mFAIL\033[0m"}[status]
    print(f"[{mark}] {what}" + (f"\n         -> {hint}" if hint else ""))


def check_build():
    for path, what in [(C.VOCAB, "ORB vocabulary"), (C.MONO_PIPE, "mono_pipe")]:
        if os.path.exists(path):
            report("PASS", f"{what}: {path}")
        else:
            report("FAIL", f"{what} missing: {path}",
                   "run: bash install.sh   (or set ORB_SLAM3_DIR if ORB-SLAM3 was built elsewhere)")
    if os.path.exists(C.MONO_PIPE):
        if not os.access(C.MONO_PIPE, os.X_OK):
            report("FAIL", "mono_pipe is not executable", f"chmod +x {C.MONO_PIPE}")
        if shutil.which("ldd"):
            out = subprocess.run(["ldd", C.MONO_PIPE], capture_output=True, text=True).stdout
            missing = [l.split()[0] for l in out.splitlines() if "not found" in l]
            if missing:
                report("FAIL", f"mono_pipe cannot find libraries: {', '.join(missing)}",
                       "run: sudo ldconfig   (Pangolin/ORB_SLAM3 libs); otherwise rebuild with install.sh")
            else:
                report("PASS", "mono_pipe shared libraries resolve")


def check_settings():
    try:
        import cv2
    except ImportError:
        return
    fs = cv2.FileStorage(C.SLAM_SETTINGS, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        report("FAIL", f"cannot parse {C.SLAM_SETTINGS}", "check YAML syntax (spaces, no tabs)")
        return
    vals = {k: fs.getNode(k).real() for k in ("Camera1.fx", "Camera1.fy", "Camera1.cx", "Camera1.cy",
                                               "Camera.width", "Camera.height")}
    fs.release()
    if min(vals.values()) <= 0:
        report("FAIL", "calibration not filled in (a value is 0)", f"edit {C.SLAM_SETTINGS}")
    else:
        w, h = vals["Camera.width"], vals["Camera.height"]
        report("PASS", f"calibration: fx={vals['Camera1.fx']:.1f} fy={vals['Camera1.fy']:.1f} "
                       f"cx={vals['Camera1.cx']:.1f} cy={vals['Camera1.cy']:.1f} for {w:.0f}x{h:.0f}")
        if not (0.3 * w < vals["Camera1.cx"] < 0.7 * w and 0.3 * h < vals["Camera1.cy"] < 0.7 * h):
            report("WARN", "cx/cy are far from the image centre",
                   "is the calibration for this resolution? Rescale fx,fy,cx,cy if not")


def check_python():
    try:
        import numpy  # noqa: F401
        report("PASS", f"numpy {numpy.__version__}")
    except ImportError:
        report("FAIL", "numpy missing", "pip install -r requirements.txt")
    try:
        import cv2
        gui = re.search(r"GUI:\s+(\S+)", cv2.getBuildInformation())
        if gui and gui.group(1).upper() != "NONE":
            report("PASS", f"opencv {cv2.__version__} with GUI ({gui.group(1)})")
        else:
            report("FAIL", f"opencv {cv2.__version__} has no GUI (headless build): the driving window can't open",
                   "pip uninstall -y opencv-python-headless && pip install opencv-python")
    except ImportError:
        report("FAIL", "opencv missing", "pip install -r requirements.txt")
    try:
        from robot_io import _import_lerobot
        _import_lerobot()
        report("PASS", "LeRobot LeKiwi client importable")
    except SystemExit as e:
        report("FAIL", "LeRobot LeKiwi client not importable", str(e))


def check_display():
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        report("PASS", "display available")
    else:
        report("FAIL", "no display (DISPLAY unset)",
               "run from the laptop's desktop session, not over plain ssh (or use ssh -X)")


def check_config():
    if C.LEKIWI_IP:
        report("PASS", f"LEKIWI_IP = {C.LEKIWI_IP}")
    else:
        report("FAIL", "LEKIWI_IP not set", "edit app/config.py")
    cam = str(C.FRONT_CAMERA)
    if cam == "lekiwi":
        report("PASS", "FRONT_CAMERA = 'lekiwi' (camera plugged into the Pi)")
    elif cam.startswith("usb:") and cam[4:].isdigit():
        dev = f"/dev/video{cam[4:]}"
        if os.path.exists(dev):
            report("PASS", f"FRONT_CAMERA = {cam!r}: {dev} present (camera on this laptop, Pi drives motors only)")
        else:
            report("FAIL", f"FRONT_CAMERA = {cam!r} but {dev} does not exist",
                   "plug the camera into the laptop; list cameras with: v4l2-ctl --list-devices")
    else:
        report("FAIL", f"FRONT_CAMERA = {cam!r} is not 'lekiwi' or 'usb:N'", "edit app/config.py")
    if C.mount_known():
        report("PASS", f"camera mount: h={C.CAM_HEIGHT_M} m, tilt={C.CAM_TILT_DEG} deg, x={C.CAM_OFFSET_X_M} m")
    else:
        report("WARN", "camera mount values not set: no metric floor map", "edit CAM_* in app/config.py")
    if (C.ODOM_FACTOR_Y == 1.0) and not C.SCALE_OVERRIDE:
        report("WARN", "ODOM_FACTOR_Y is still 1.0 (not measured)", "python app/check_base.py --axis y")


def check_robot_network():
    if not C.LEKIWI_IP:
        return
    if shutil.which("ping"):
        ok = subprocess.run(["ping", "-c", "1", "-W", "2", C.LEKIWI_IP], capture_output=True).returncode == 0
        report("PASS" if ok else "FAIL", f"ping {C.LEKIWI_IP}", "" if ok else "same Wi-Fi? right IP? (hostname -I on the Pi)")
    for port, what in [(5555, "command"), (5556, "observation")]:
        try:
            with socket.create_connection((C.LEKIWI_IP, port), timeout=2):
                report("PASS", f"lekiwi_host {what} port {port} reachable")
        except OSError:
            report("WARN", f"cannot connect to {C.LEKIWI_IP}:{port} ({what})",
                   "is lekiwi_host running on the Pi? (ports differ if you changed LeKiwiClientConfig)")


def check_slam_smoke():
    if not (os.path.exists(C.MONO_PIPE) and os.path.exists(C.VOCAB)):
        return
    try:
        import numpy as np
        from slam_bridge import SlamBridge
        with tempfile.TemporaryDirectory() as d:
            b = SlamBridge(C.MONO_PIPE, C.VOCAB, C.SLAM_SETTINGS, d, viewer=False, ready_timeout=180)
            states = [b.step(np.zeros((b.height, b.width), np.uint8)).state for _ in range(5)]
            b.close(timeout=60)
        report("PASS", f"ORB-SLAM3 smoke test: loaded vocabulary, tracked 5 blank frames (states {states})")
    except SystemExit as e:
        report("FAIL", "ORB-SLAM3 smoke test skipped", str(e))
    except Exception as e:
        report("FAIL", f"ORB-SLAM3 smoke test: {e}", "see the orbslam.log path printed above")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", action="store_true", help="also check the network path to the Pi")
    ap.add_argument("--quick", action="store_true", help="skip the ORB-SLAM3 smoke test")
    a = ap.parse_args()
    print(f"Python {sys.version.split()[0]} at {sys.executable}\n")
    check_build()
    check_settings()
    check_python()
    check_display()
    check_config()
    if a.robot:
        check_robot_network()
    if not a.quick:
        check_slam_smoke()
    fails, warns = results.count("FAIL"), results.count("WARN")
    print(f"\n{fails} fail, {warns} warn, {results.count('PASS')} pass")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
