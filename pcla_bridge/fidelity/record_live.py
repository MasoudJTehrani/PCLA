"""Record a LIVE PCLA run: exactly what the agent received and what it returned, every tick.

The agent drives closed-loop in CARLA through the normal PCLA path. At the agent
boundary (`run_step`) we save, per tick:
  * input_data  -- the exact dict the agent got ({sensor_id: (frame, data)}), lossless (pickle)
  * timestamp   -- the GameTime value passed to run_step
  * control     -- throttle / steer / brake the agent returned
plus, once per run, the global plan PCLA gave the agent (GPS + world coords + route commands).

replay_bridge.py later feeds these identical inputs to the same agent through
PCLAAgentBridge (no CARLA server) and compare.py diffs the two control streams.

Usage (PCLA conda env, CARLA 0.9.16 server reachable):
    python record_live.py --agent neat_aim2dsem --out ~/pcla_fidelity_data/neat_aim2dsem/live_00
"""
import argparse
import copy
import json
import math
import os
import pickle
import random
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _ROOT)

import carla  # noqa: E402

DEFAULT_ROUTE = os.path.join(_HERE, "s_curve_town02.xml")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def tf_to_list(tf):
    l, r = tf.location, tf.rotation
    return [l.x, l.y, l.z, r.pitch, r.yaw, r.roll]


def make_deterministic(strict=False):
    """Undo per-process cuDNN autotuning (some agents set cudnn.benchmark=True at import).
    strict: also force PyTorch's deterministic kernels (warns, naming any op that has none)."""
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if strict:
        torch.use_deterministic_algorithms(True, warn_only=True)


def restore_world(world, settings):
    world.freeze_all_traffic_lights(False)
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="10.21.13.26")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--route", default=DEFAULT_ROUTE)
    ap.add_argument("--town", default="Town02")
    ap.add_argument("--max-ticks", type=int, default=1000, help="20 Hz ticks (1000 = 50 s sim time)")
    ap.add_argument("--goal-radius", type=float, default=3.0, help="stop when this close to the route end (m)")
    ap.add_argument("--stop-radius", type=float, default=10.0,
                    help="...or when stationary for --stop-ticks this close to the end (agents brake as the route runs out)")
    ap.add_argument("--stop-ticks", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true",
                    help="after loading the agent, turn off cuDNN autotuning (control run for GPU noise)")
    ap.add_argument("--strict", action="store_true",
                    help="--deterministic plus torch.use_deterministic_algorithms and a fixed cuBLAS workspace")
    args = ap.parse_args()
    if args.strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    out = os.path.abspath(os.path.expanduser(args.out))
    args.route = os.path.abspath(os.path.expanduser(args.route))
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    # Some agents load checkpoints by paths relative to the PCLA root (e.g. LMDrive).
    os.chdir(_ROOT)
    seed_everything(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if args.town not in world.get_map().name:
        world = client.load_world(args.town)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    # In synchronous mode a fresh client sees no actors until a tick arrives, so tick
    # first; otherwise leftovers from a crashed earlier run survive and block the spawn.
    world.tick()
    for a in list(world.get_actors().filter("sensor.*")) + list(world.get_actors().filter("vehicle.*")):
        a.destroy()
    world.set_weather(carla.WeatherParameters.ClearNoon)
    # Traffic lights cycle on world time, which differs from run to run; freeze them
    # green so repeated live runs see the same scenario.
    for tl in world.get_actors().filter("traffic.traffic_light"):
        tl.set_state(carla.TrafficLightState.Green)
    world.freeze_all_traffic_lights(True)
    world.tick()

    # Spawn the ego on the first route waypoint, facing along the lane.
    m = world.get_map()
    wp0 = [w.attrib for w in ET.parse(args.route).getroot().iter("waypoint")][0]
    start = m.get_waypoint(carla.Location(float(wp0["x"]), float(wp0["y"]), 0.0)).transform
    start.location.z += 0.5
    try:
        ego = world.spawn_actor(world.get_blueprint_library().filter("model3")[0], start)
    except BaseException:
        restore_world(world, settings)
        raise
    world.tick()
    end = [w.attrib for w in ET.parse(args.route).getroot().iter("waypoint")][-1]
    goal = carla.Location(float(end["x"]), float(end["y"]), 0.0)

    # Capture the global plan PCLA computes for the agent (setup_route calls this).
    import PCLA as pcla_module
    plan = {}
    orig_interp = pcla_module.interpolate_trajectory

    def interp_spy(w, trajectory):
        gps_route, route = orig_interp(w, trajectory)
        plan["gps"] = [[g["lat"], g["lon"], g["z"]] for g, _ in gps_route]
        plan["world"] = [tf_to_list(tf) for tf, _ in route]
        plan["commands"] = [int(c.value) for _, c in gps_route]
        plan["command_names"] = [c.name for _, c in gps_route]
        return gps_route, route
    pcla_module.interpolate_trajectory = interp_spy

    t_load = time.time()
    try:
        pcla = pcla_module.PCLA(args.agent, ego, args.route, client)
    except BaseException:
        # Leave the server clean for the next run: no ego on the start point, async mode.
        if ego.is_alive:
            ego.destroy()
        restore_world(world, settings)
        raise
    load_s = time.time() - t_load
    agent = pcla.agent_instance
    if args.deterministic or args.strict:
        make_deterministic(strict=args.strict)

    # Wrap run_step: keep a pristine copy of the inputs before the agent touches them.
    pending = {}
    orig_run = agent.run_step

    def run_spy(*a, **k):
        inp = k["input_data"] if "input_data" in k else a[0]
        ts = k["timestamp"] if "timestamp" in k else a[1]
        pending["input"] = copy.deepcopy(inp)
        pending["timestamp"] = float(ts)
        return orig_run(*a, **k)
    agent.run_step = run_spy

    rows, error, reached, still = [], None, False, 0
    try:
        for step in range(args.max_ticks):
            snap_frame = world.get_snapshot().frame
            ctrl = pcla.get_action()
            inp = pending.pop("input")
            with open(os.path.join(out, "frames", f"{step:05d}.pkl"), "wb") as f:
                pickle.dump(inp, f, protocol=pickle.HIGHEST_PROTOCOL)
            loc, vel = ego.get_location(), ego.get_velocity()
            rows.append(dict(step=step, timestamp=pending.pop("timestamp"), carla_frame=snap_frame,
                             sensor_frames={k: int(v[0]) for k, v in inp.items()},
                             throttle=float(ctrl.throttle), steer=float(ctrl.steer), brake=float(ctrl.brake),
                             hand_brake=bool(ctrl.hand_brake), reverse=bool(ctrl.reverse),
                             x=loc.x, y=loc.y, speed=math.hypot(vel.x, vel.y)))
            ego.apply_control(ctrl)
            world.tick()
            dist_goal = loc.distance(goal)
            still = still + 1 if (dist_goal < args.stop_radius and rows[-1]["speed"] < 0.05) else 0
            if dist_goal < args.goal_radius or still >= args.stop_ticks:
                reached = True
                break
    except Exception as exc:  # keep whatever was recorded
        import traceback
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    meta = dict(agent=args.agent, seed=args.seed, host=args.host, town=args.town, route=os.path.abspath(args.route),
                server_version=client.get_server_version(), client_version=client.get_client_version(),
                fixed_delta_seconds=0.05, n_frames=len(rows), reached_goal=reached, error=error,
                agent_load_s=round(load_s, 1), sensors=agent.sensors(), plan=plan,
                weather="ClearNoon", traffic_lights="frozen green", deterministic=args.deterministic or args.strict, strict=args.strict,
                start=tf_to_list(start))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
    json.dump(rows, open(os.path.join(out, "live_controls.json"), "w"))
    print(f"RECORDED {len(rows)} frames  reached_goal={reached}  error={error}  -> {out}", flush=True)

    try:
        pcla.cleanup()            # also destroys the ego and its sensors
        if ego.is_alive:
            ego.destroy()
    finally:
        restore_world(world, settings)


if __name__ == "__main__":
    main()
