"""Replay a recorded live run through PCLA-Bridge, with NO CARLA server.

Feeds the exact per-tick inputs saved by record_live.py to the same agent via the
public bridge API (set_route + step), and saves the controls it returns. It also
checks, per tick, that what reached the agent's run_step is identical to what the
agent received live (array-for-array), and that the timestamps match.

Route modes:
  --route gps    (default) the bridge's public API: bridge.set_route(gps, commands).
                 The bridge builds its own metric plan from the GPS.
  --route exact  diagnostic: hand the agent the exact live plan (GPS + CARLA world
                 coords), to separate route-conversion effects from everything else.

Usage:
    python replay_bridge.py --agent neat_aim2dsem --rec ~/pcla_fidelity_data/neat_aim2dsem/live_00 \
                            --out ~/pcla_fidelity_data/neat_aim2dsem/live_00/replay_00
"""
import argparse
import copy
import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(_HERE))   # pcla_bridge/ first, so `pcla_bridge` is the module, not the folder

import carla  # noqa: E402  (client library only; no server is contacted)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def natural(stype, data):
    """Live input_data value -> the 'natural' reading the bridge's step() takes."""
    if stype == "sensor.speedometer":
        return float(data["speed"])
    return data   # camera BGRA, lidar Nx4, gnss[3], imu[7], radar Nx4: already natural


def make_deterministic(strict=False):
    """Undo per-process cuDNN autotuning (some agents set cudnn.benchmark=True at import).
    strict: also force PyTorch's deterministic kernels (warns, naming any op that has none)."""
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if strict:
        torch.use_deterministic_algorithms(True, warn_only=True)


def max_abs_diff(a, b):
    """Largest element-wise difference between two readings (0.0 = identical)."""
    if isinstance(a, dict):
        return max((max_abs_diff(a[k], b.get(k)) for k in a), default=0.0)
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--rec", required=True, help="a record_live.py output folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", choices=("gps", "exact", "georef"), default="gps",
                    help="gps: bridge.set_route (normal use); exact: the live world plan (diagnostic); "
                         "georef: bridge.set_route(..., geo_reference=--geo-ref)")
    ap.add_argument("--geo-ref", type=float, nargs=2, default=(0.0, 0.0), metavar=("LAT0", "LON0"),
                    help="map geo-reference for --route georef (Town02: 0 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--omit-type", nargs="*", default=[], metavar="SENSOR_TYPE",
                    help="don't feed sensors of these types (e.g. sensor.other.radar) - tests the bridge's "
                         "auto-fill for sensors the loaded model ignores; they are left out of the input check")
    ap.add_argument("--deterministic", action="store_true",
                    help="after loading the agent, turn off cuDNN autotuning (control run for GPU noise)")
    ap.add_argument("--strict", action="store_true",
                    help="--deterministic plus torch.use_deterministic_algorithms and a fixed cuBLAS workspace")
    args = ap.parse_args()
    if args.strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    rec = os.path.abspath(os.path.expanduser(args.rec))
    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(out, exist_ok=True)
    # Some agents load checkpoints by paths relative to the PCLA root (e.g. LMDrive).
    os.chdir(_ROOT)
    meta = json.load(open(os.path.join(rec, "meta.json")))
    live = json.load(open(os.path.join(rec, "live_controls.json")))
    frames = sorted(glob.glob(os.path.join(rec, "frames", "*.pkl")))
    assert len(frames) == len(live), (len(frames), len(live))

    seed_everything(args.seed)
    from pcla_bridge import PCLAAgentBridge
    from leaderboard_codes.route_manipulation import RoadOption

    t_load = time.time()
    bridge = PCLAAgentBridge(args.agent)
    load_s = time.time() - t_load
    if args.deterministic or args.strict:
        make_deterministic(strict=args.strict)
    specs = bridge.sensor_layout()

    plan = meta["plan"]
    commands = [RoadOption(c) for c in plan["commands"]]
    if args.route == "gps":
        bridge.set_route([tuple(g) for g in plan["gps"]], commands=commands)
    elif args.route == "georef":
        # The bridge's own set_route with the map's geo-reference.
        bridge.set_route([tuple(g) for g in plan["gps"]], commands=commands, geo_reference=tuple(args.geo_ref))
    else:
        gps = [({"lat": g[0], "lon": g[1], "z": g[2]}, c) for g, c in zip(plan["gps"], commands)]
        world = [(carla.Transform(carla.Location(*w[:3]), carla.Rotation(pitch=w[3], yaw=w[4], roll=w[5])), c)
                 for w, c in zip(plan["world"], commands)]
        bridge.agent.set_global_plan(gps, world)
        bridge._route_set = True

    # Spy on what actually reaches the agent through the bridge.
    seen = {}
    orig_run = bridge.agent.run_step

    def run_spy(input_data, timestamp, *a, **k):
        # Copy before the agent runs: some agents (TFv6) write processed values back into input_data.
        seen["input"], seen["timestamp"] = copy.deepcopy(input_data), float(timestamp)
        return orig_run(input_data, timestamp, *a, **k)
    bridge.agent.run_step = run_spy

    rows, prev_t, error = [], 0.0, None
    t0 = time.time()
    try:
        for i, (path, lv) in enumerate(zip(frames, live)):
            with open(path, "rb") as f:
                inp = pickle.load(f)
            sensors = {sid: natural(specs[sid]["type"], val[1]) for sid, val in inp.items()
                       if sid in specs and specs[sid]["type"] not in args.omit_type}
            dt = lv["timestamp"] - prev_t
            prev_t = lv["timestamp"]
            ctrl = bridge.step(sensors, dt=dt)
            in_diff = {sid: max_abs_diff(inp[sid][1], seen["input"][sid][1]) for sid in inp
                       if sid in seen["input"] and sid in sensors}
            missing = sorted(set(inp) - set(seen["input"]))
            rows.append(dict(step=i, timestamp=seen["timestamp"], live_timestamp=lv["timestamp"],
                             throttle=float(ctrl.throttle), steer=float(ctrl.steer), brake=float(ctrl.brake),
                             input_max_abs_diff=max(in_diff.values(), default=0.0),
                             input_diff_by_sensor=in_diff, inputs_not_delivered=missing))
    except Exception as exc:
        import traceback
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    summary = dict(agent=args.agent, rec=rec, route_mode=args.route, seed=args.seed, deterministic=args.deterministic or args.strict, strict=args.strict, omitted_types=args.omit_type, n_frames=len(rows),
                   n_live=len(live), error=error, agent_load_s=round(load_s, 1),
                   replay_s=round(time.time() - t0, 1),
                   max_input_diff=max((r["input_max_abs_diff"] for r in rows), default=None),
                   max_timestamp_diff=max((abs(r["timestamp"] - r["live_timestamp"]) for r in rows), default=None))
    json.dump(rows, open(os.path.join(out, "bridge_controls.json"), "w"))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("REPLAYED", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
