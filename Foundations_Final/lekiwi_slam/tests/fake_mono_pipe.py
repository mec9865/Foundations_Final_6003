"""Stand-in for the C++ mono_pipe that speaks the same stdin/stdout protocol.
Used by tests/test_pipeline.py; no ORB-SLAM3 needed.

    python fake_mono_pipe.py SETTINGS OUTDIR

Reports NOT_INITIALIZED for the first 5 frames, then OK, with the camera moving 1 cm
(in SLAM units) along x per frame.
"""
import os
import struct
import sys


def main():
    settings, outdir = sys.argv[1], sys.argv[2]
    vals = {}
    for line in open(settings):
        if ":" in line and not line.lstrip().startswith(("#", "%")):
            k, v = line.split(":", 1)
            vals[k.strip()] = v.split("#")[0].strip()
    w, h = int(vals["Camera.width"]), int(vals["Camera.height"])
    print("ORB-SLAM3 style log line that must go to stderr", file=sys.stderr)
    out = sys.stdout
    out.write(f"READY {w} {h}\n")
    out.flush()
    stdin = sys.stdin.buffer
    seq, last_ts = 0, -1.0
    while True:
        head = stdin.read(8)
        if len(head) < 8:
            break
        (ts,) = struct.unpack("<d", head)
        img = stdin.read(w * h)
        if len(img) < w * h:
            break
        assert ts > last_ts, "timestamps must increase"
        last_ts = ts
        state = 1 if seq < 5 else 2
        x = 0.01 * seq
        out.write(f"POSE {seq} {state} 0 {0 if state == 1 else 120} {x:.6f} 0 0 1 0 0 0\n")
        out.flush()
        seq += 1
    with open(os.path.join(outdir, "map_points.ply"), "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 1\n0.5 0.1 2\n-0.2 0.3 1.5\n")
    out.write("DONE 3\n")
    out.flush()


if __name__ == "__main__":
    main()
