# PCLA Bridge: run PCLA agents without CARLA

PCLA agents were written for the CARLA Leaderboard, but their real per-frame
contract is environment-agnostic:

This bridge lets you drive a PCLA agent from *any* source of
sensor data and route it to any sink:

- a **real vehicle** (sensors → drive-by-wire),
- **another simulator** — BeamNG, LGSVL/AWSIM, Gazebo, a custom rig,
- a **recorded log / video**, for offline evaluation.

---

## Files

| file | what it does |
|---|---|
| [`pcla_bridge.py`](pcla_bridge.py) | The bridge: `PCLAAgentBridge` — load an agent, feed sensors, get control |
| [`bridge_sample.py`](bridge_sample.py) | Minimal sample: replay a recorded drive through an agent, printing its per-frame control |
| [`samples/sensor_packs/`](samples/sensor_packs/) | Per-agent reference of the exact `input_data` each agent expects (specs, shapes, units, example frames, real captured values) |
| [`make_sensor_packs.py`](make_sensor_packs.py) | Regenerates the sensor packs from a CARLA server (needs one running) |

---

## Artifacts of offline and sim2sim
Artifacts from the offline evaluation and sim-to-sim runs in three simulations are available on [HuggingFace](https://huggingface.co/datasets/MasoudJTehrani/pcla-bridge-evaluations). That repository hosts the artifacts plus the sim-to-sim integration code used to produce them.

## Using the bridge in your own code

Activate the PCLA environment first.

```python
from pcla_bridge import PCLAAgentBridge

bridge = PCLAAgentBridge("neat_aim2dsem")          # any sensor-only agent
print(bridge.sensor_layout())                       # give you exactly what sensors to supply

bridge.set_route([(52.5200, 13.4040), (52.5205, 13.4040), ...])   # GPS waypoints
# Route from a CARLA map? Also pass its geo-reference (OpenDRIVE +lat_0/+lon_0):
# bridge.set_route(gps_waypoints, geo_reference=(0.0, 0.0))        # Town01-07, Town10HD, Town12

while driving:
    control = bridge.step(sensor_readings, dt=0.05)  # sensor_readings: {id: value} and delta-time 20fps
    apply(control.throttle, control.steer, control.brake)
```

`sensor_readings` is a dict keyed by the ids from `sensor_layout()`, each in its natural form: 
- camera → HxWx3 **BGR**; 
- gnss → `[lat,lon,alt]`; 
- imu → `[ax,ay,az,gx,gy,gz,compass]`; 
- speed → m/s

**`geo_reference`.** Several agents (SimLingo, MindDrive, ORION, TransFuser v5/v6) work out their GPS
reference point from the first point of the route. Without `geo_reference`, the bridge puts that point
at (0, 0), so these agents anchor at the route start instead of the map origin. They still drive the same
route, but rounding differs, so their controls are close to a live CARLA run but not bit-identical. If
your route comes from a CARLA map, pass that map's geo-reference: the bridge then builds exactly the plan
live PCLA gives the agent. For a real car there is no such map, so leave it out.

The bridge converts to CARLA's exact wire format for you.

## Know exactly what to feed each agent

`sensor_layout()` tells you an agent's sensor ids at runtime. For a concrete,
inspectable reference — the exact spec (resolution, FOV, placement, rate), array
shapes and dtypes, unit conventions, **example camera frames**, and **real captured
values** for every sensor — see [`samples/sensor_packs/`](samples/sensor_packs/).
Open its [`README.md`](samples/sensor_packs/) and look your agent up in the table;
agents with identical sensor rigs share one pack. This is the fastest way to match
your own source to what an agent expects (see "Sensor fidelity" below).

## Sample code

A real recorded sample (`samples/carla_run/`) ships with the repo, so you can run the
bridge immediately without a CARLA server. From this folder, with the `PCLA` conda
env active:

```bash
python bridge_sample.py neat_aim2dsem samples/carla_run
```

`bridge_sample.py` loads the agent standalone, sets the route, and replays the sample
one frame at a time, printing the throttle/steer/brake the agent produces each step —
all in ~90 lines you can read top to bottom. `neat_aim2dsem` is a good first target:
a single front camera (+ IMU / GPS / speed), **no LiDAR**.

A fuller version of this script — which also renders an `overlay.mp4` (the controls
drawn over the footage, so you can *watch* the agent react) and writes a `control.csv`
— ships with the evaluation artifacts as
[`bridge_sample_full.py`](https://huggingface.co/datasets/MasoudJTehrani/pcla-bridge-evaluations).

---

## Applying it to your own application

The point of the bridge is to drive an agent from **your** data, your simulator,
your vehicle, your logs. Export a sample directory in the layout below and point
`bridge_sample.py` at it, or call the bridge directly in your own loop (see the
snippet under "Using the bridge in your own code" above). A sample is just:

```
<sample>/
  route.json       # {"waypoints": [[lat,lon], ...]}   the global plan; optional:
                   #   "commands": ["LANEFOLLOW","LEFT",...] per waypoint, "geo_reference": [lat0,lon0]
  video.mp4        # front-camera frames, one per telemetry row
  telemetry.jsonl  # per-frame {gps:[lat,lon,alt], speed, imu:[7], dt}
```

The bundled `samples/carla_run/` is one such export: a live PCLA run of `neat_aim2dsem`
on Town02 (CARLA 0.9.16), exported with
[`fidelity/make_carla_sample.py`](fidelity/make_carla_sample.py). It also ships
`live_controls.csv`, the controls the agent produced in that live run. Replayed from the
video, the steering follows the live run closely (correlation 0.99, the same turn direction
in every turning frame). It is not bit-identical, because the video is compressed and the
agent's second camera is resized from it. To keep this repository small, the video here is
strongly compressed; a high-quality copy is in the
[evaluation artifacts](https://huggingface.co/datasets/MasoudJTehrani/pcla-bridge-evaluations).

Two things to get right when you make your own:
- Camera agents steer toward a **GPS-derived target point**, so the camera, GPS and route
  must be *consistent frame-for-frame*, in the same GPS convention. A video with an
  unrelated (or sign-flipped) GPS route loads fine but won't steer sensibly.
- Give **turn commands** if you have them. Without `commands`, every waypoint is
  LANEFOLLOW, and agents that condition on commands may never be told to turn.

---


### Which agents work

**Runnable:** the sensor-only agents:
`tt`, `minddrive`, `orion`, `simlingo`, `interfuser`, `neat*`, `lav*`, `tfv3/4/5/6`, `wor`, `lbc`. 
The bridge reads each agent's own `sensors()` and adapts automatically; it does **not** fabricate a
missing sensor (you get a clear error). Names are exactly as in `agents.json` / `sample.py`, including seed suffixes (`tfv4_lav_0`).

**Blocked** (with a clear message): 
privileged agents: `plant`, `plant2`, `carl`, `roach` read ground-truth pose + a simulator BEV map, and `lmdrive` builds its language instructions from the CARLA world (HD map and traffic-light actors); and `autoware`, which is an external ROS 2 stack, not a `run_step` model.

---

## The three things the bridge can't do for you

1. **Sensor fidelity.** Match resolution, FOV, placement and rate to what
   `sensor_layout()` declares. A mismatch loads fine and steers badly.
2. **Localization / frames.** Agents match live GPS against your route in a metric
   frame. In a simulator you control both ends; on a real vehicle this is a genuine
   localization task — validate, vehicle stationary at a known point, that the
   agent's computed position lands where you expect before trusting any steering.
3. **Actuation + safety.** Mapping normalized throttle/steer/brake to your
   vehicle/sim, behind an e-stop, is yours.
