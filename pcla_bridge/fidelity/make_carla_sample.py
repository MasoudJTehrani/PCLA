"""Export a record_live.py recording as a bridge_sample.py log, then replay it.

The shipped samples/carla_run/ is made with this script from a live PCLA run, so the
camera, GNSS, route and turn commands are exactly what the agent saw in CARLA:

    # repo copy (small):
    python make_carla_sample.py --rec ~/pcla_fidelity_data/neat_aim2dsem/live_00 \\
        --out ../samples/carla_run --crf 28 --overlay-crf 34 --replay neat_aim2dsem
    # Hugging Face copy (high quality; replay_out made with bridge_sample_full.py):
    python make_carla_sample.py --rec ~/pcla_fidelity_data/neat_aim2dsem/live_00 --out carla_run --crf 10

Writes:
  route.json         {"waypoints": [[lat,lon,alt],...], "commands": [...], "geo_reference": [0,0]}
  video.mp4          the front camera (H.264, so slightly lossy)
  telemetry.jsonl    per frame {frame, gps, imu, speed, dt}: the agent's own GNSS/IMU/speed inputs
  live_controls.csv  what the agent commanded in the live CARLA run (for comparison)
  replay_out/        with --replay: control.csv + overlay.mp4 from replaying the log through the bridge
"""
import argparse
import csv
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_BRIDGE = os.path.dirname(_HERE)


def find_ffmpeg(given):
    for c in [given, shutil.which("ffmpeg"), *glob.glob(os.path.expanduser("~/miniconda3/envs/*/bin/ffmpeg"))]:
        if c and os.path.isfile(c):
            return c
    sys.exit("ffmpeg with libx264 not found; pass --ffmpeg")


def video_writer(ffmpeg, path, w, h, fps=20, crf=20):
    """BGR frames in -> H.264 mp4 (yuv420p, plays everywhere)."""
    return subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), path],
        stdin=subprocess.PIPE)


def export(rec, out, camera, ffmpeg, crf=20):
    meta = json.load(open(os.path.join(rec, "meta.json")))
    live = json.load(open(os.path.join(rec, "live_controls.json")))
    frames = sorted(glob.glob(os.path.join(rec, "frames", "*.pkl")))
    assert frames and len(frames) == len(live), "recording has no (or partial) frames"
    os.makedirs(out, exist_ok=True)

    plan = meta["plan"]
    json.dump({"waypoints": plan["gps"], "commands": plan["command_names"], "geo_reference": [0.0, 0.0],
               "source": f"live PCLA run of {meta['agent']} on {meta['town']} "
                         f"(CARLA {meta['server_version']}), exported by pcla_bridge/fidelity/make_carla_sample.py"},
              open(os.path.join(out, "route.json"), "w"), indent=1)

    writer, prev_t = None, 0.0
    with open(os.path.join(out, "telemetry.jsonl"), "w") as tf:
        for i, (path, lv) in enumerate(zip(frames, live)):
            inp = pickle.load(open(path, "rb"))
            img = np.ascontiguousarray(inp[camera][1][:, :, :3])          # BGRA -> BGR
            if writer is None:
                writer = video_writer(ffmpeg, os.path.join(out, "video.mp4"), img.shape[1], img.shape[0], crf=crf)
            writer.stdin.write(img.tobytes())
            dt = lv["timestamp"] - prev_t
            prev_t = lv["timestamp"]
            tf.write(json.dumps({"frame": i, "gps": [float(v) for v in inp["gps"][1]],
                                 "imu": [float(v) for v in inp["imu"][1]],
                                 "speed": float(inp["speed"][1]["speed"]), "dt": round(dt, 6)}) + "\n")
    writer.stdin.close()
    writer.wait()

    with open(os.path.join(out, "live_controls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "throttle", "steer", "brake"])
        for i, r in enumerate(live):
            w.writerow([i, r["throttle"], r["steer"], r["brake"]])
    print(f"exported {len(frames)} frames ({camera}) -> {out}")
    return live


def draw_overlay(img, i, thr, steer, brake):
    """Controls drawn over the frame: a black strip with throttle / brake / steer bars."""
    import cv2
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 75), (0, 0, 0), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, f"frame {i:04d}", (10, 24), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    for x0, label, val, color, centred in [(130, "thr", thr, (0, 200, 0), False),
                                           (330, "brk", brake, (0, 0, 220), False),
                                           (530, "str", steer, (220, 160, 0), True)]:
        cv2.putText(img, f"{label} {val:+.2f}", (x0, 24), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, 34), (x0 + 150, 50), (60, 60, 60), -1)
        if centred:   # steer in [-1, 1], bar grows from the middle
            mid = x0 + 75
            cv2.rectangle(img, (min(mid, mid + int(75 * val)), 34), (max(mid, mid + int(75 * val)), 50), color, -1)
        else:
            cv2.rectangle(img, (x0, 34), (x0 + int(150 * val), 50), color, -1)
    return img


def replay(agent, out, live, ffmpeg, overlay_crf=28):
    """Replay the exported log exactly as bridge_sample.py does; write replay_out/."""
    import cv2
    sys.path.insert(0, _BRIDGE)
    cwd = os.getcwd()
    os.chdir(_BRIDGE)
    from bridge_sample import build_sensors, set_route_from_log
    from pcla_bridge import PCLAAgentBridge
    bridge = PCLAAgentBridge(agent)
    set_route_from_log(bridge, out)
    os.makedirs(os.path.join(out, "replay_out"), exist_ok=True)
    cap, warned, rows, writer = cv2.VideoCapture(os.path.join(out, "video.mp4")), set(), [], None
    for line in open(os.path.join(out, "telemetry.jsonl")):
        tele = json.loads(line)
        ok, frame = cap.read()
        if not ok:
            break
        c = bridge.step(build_sensors(bridge, frame, tele, warned), dt=tele["dt"])
        rows.append((tele["frame"], c.throttle, c.steer, c.brake))
        if writer is None:
            writer = video_writer(ffmpeg, os.path.join(out, "replay_out", "overlay.mp4"), frame.shape[1], frame.shape[0], crf=overlay_crf)
        writer.stdin.write(draw_overlay(frame, tele["frame"], c.throttle, c.steer, c.brake).tobytes())
    writer.stdin.close()
    writer.wait()
    os.chdir(cwd)
    with open(os.path.join(out, "replay_out", "control.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "throttle", "steer", "brake"])
        w.writerows(rows)

    # How close is the video replay to the live run? (Lossy video + resized second camera,
    # so not bit-identical; the lossless check is replay_bridge.py on the pickled frames.)
    n = len(rows)
    ls, bs = np.array([r["steer"] for r in live[:n]]), np.array([r[2] for r in rows])
    lb, bb = np.array([r["brake"] for r in live[:n]]) > 0.5, np.array([r[3] for r in rows]) > 0.5
    turning = np.abs(ls) > 0.1
    print(f"replayed {n} frames -> {out}/replay_out")
    print(f"  steer vs live: MAE {np.abs(ls - bs).mean():.4f}, correlation {np.corrcoef(ls, bs)[0, 1]:.3f}, "
          f"same turn direction in {100 * np.mean(np.sign(ls[turning]) == np.sign(bs[turning])):.1f}% "
          f"of live turning frames (|steer|>0.1)")
    print(f"  brake decision agrees with live in {100 * np.mean(lb == bb):.1f}% of frames "
          f"(full brake: live {100 * lb.mean():.0f}%, replay {100 * bb.mean():.0f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True, help="a record_live.py folder that still has frames/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default="rgb_front", help="sensor id written to video.mp4")
    ap.add_argument("--replay", metavar="AGENT", help="also replay the log through the bridge with this agent")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--crf", type=int, default=20, help="H.264 quality of video.mp4 (lower = better, larger)")
    ap.add_argument("--overlay-crf", type=int, default=28, help="H.264 quality of replay_out/overlay.mp4")
    args = ap.parse_args()
    ffmpeg = find_ffmpeg(args.ffmpeg)
    out = os.path.abspath(os.path.expanduser(args.out))
    live = export(os.path.expanduser(args.rec), out, args.camera, ffmpeg, crf=args.crf)
    if args.replay:
        replay(args.replay, out, live, ffmpeg, overlay_crf=args.overlay_crf)


if __name__ == "__main__":
    main()
