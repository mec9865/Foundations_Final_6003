# CLAUDE.md

This project does monocular ORB-SLAM3 mapping for a LeKiwi omni robot. Read [ARCHITECTURE.md](ARCHITECTURE.md) for the design and [README.md](README.md) for the run steps.

## Scope
- **Current scope:** ORB-SLAM3 map making, plus start-up. Start-up means strafing until SLAM initializes, then measuring the scale with a known strafe. After that a person drives with the keyboard while the map grows.
- **Out of scope for now:** YOLO detection, autonomous approach or navigation, and arm grasping. Don't add them unless asked. When they come, they should use `SlamBridge` poses and `geometry.FloorFrame`, not a second SLAM path.

## Environment facts
- **Target machine:** the Linux laptop (Ubuntu 20.04 or 22.04). ORB-SLAM3 doesn't build on Windows. Code is often edited on a Windows laptop where it can't be compiled or run against hardware.
- **The Pi** runs only LeRobot's `lekiwi_host`. The laptop gets frames and sends base velocities through LeRobot's `LeKiwiClient` (see `app/robot_io.py`).
- **ORB-SLAM3** is built by `orbslam/setup_orbslam3.sh` into `~/slam_ws/ORB_SLAM3`, or `$ORB_SLAM3_DIR`. Our C++ files are copied into its `Examples/Monocular/` and built by its CMake.
- **Python:** the same environment as LeRobot. `app/geometry.py` must stay numpy-only (cv2 imported lazily) so its tests run anywhere.

## Commands
```bash
python package.py                    # on Windows: dist/lekiwi_slam_*.tar.gz (LF endings, exec bits)
bash install.sh                      # on Linux: build ORB-SLAM3 + python deps + tests + preflight
python app/preflight.py [--robot]    # readiness check, nothing moves
python tests/test_geometry.py        # numpy only
python tests/test_pipeline.py        # numpy + opencv; fake mono_pipe, simulated robot
bash orbslam/setup_orbslam3.sh       # build (Linux)
# after editing the C++ only:
cp orbslam/*.cc orbslam/*.h $ORB_SLAM3_DIR/Examples/Monocular/ && make -C $ORB_SLAM3_DIR/build -j4 mono_live mono_pipe
python app/check_camera.py           # then: python app/check_base.py --axis y, then: python app/map_run.py
```

## Rules for changes
- **Settings and measurements** go in `app/config.py` only. Camera calibration goes in `orbslam/lekiwi_mono.yaml`, which both C++ and Python read. Don't duplicate either.
- **The pipe protocol** is documented in the header of `orbslam/mono_pipe.cc`. If you change it, update `slam_bridge.py`, `tests/fake_mono_pipe.py` and ARCHITECTURE.md together.
- **Stdout of `mono_pipe`** carries only protocol lines. ORB-SLAM3's logging is redirected to stderr; keep it that way.
- **Units and conventions:** metres, seconds and radians internally, with degrees only where a name ends in `_DEG` or `wz_deg`. LeRobot base commands are `x.vel` forward (m/s), `y.vel` left (m/s), and `theta.vel` counter-clockwise (deg/s).
- **Frames:** camera axes are x right, y down, z forward. Base and floor axes are x forward, y left, z up. Change frame math only together with `tests/test_geometry.py`.
- **Every control-loop step** must send a base command, even zero, so LeKiwi's host watchdog doesn't stop the wheels mid-run. Always stop the base in `finally`.
- **Shell scripts** must keep LF line endings. They run on Linux and the Pi. `package.py` normalizes line endings anyway. When you add a file the robot needs, add it to `REQUIRED` in `package.py`.
- **Status:** the C++ has never been compiled here, and nothing has been run on the robot. Only the Python tests have run. Don't describe untested paths as working.
