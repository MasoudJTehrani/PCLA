"""Summarise the fidelity experiment for one or more agents.

Expected layout (made by run_campaign.sh):
    <data>/<agent>/live_00/{meta.json, live_controls.json, frames/}
                          /replay_gps_00/bridge_controls.json      (bridge, public set_route API)
                          /replay_gps_01/...                       (repeat replays, same inputs)
                          /replay_exact_00/...                     (diagnostic: exact live plan)
    <data>/<agent>/live_01/...

Three numbers per agent and control channel (steer / throttle / brake):
  1. fidelity       live vs bridge on IDENTICAL inputs, per frame  -> should be ~0
  2. repeatability  bridge replay k vs replay 0 of the same recording -> bridge determinism
  3. live spread    live run i vs live run j, aligned by tick (closed loop, so inputs
                    differ) -> the natural run-to-run variation, used as a yardstick

Usage:
    python compare.py ~/pcla_fidelity_data                 # every agent found
    python compare.py ~/pcla_fidelity_data --agents neat_aim2dsem
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np

CHANNELS = ("steer", "throttle", "brake")
TOL = 0.01


def load(path):
    return json.load(open(path))


def arr(rows, k):
    return np.array([r[k] for r in rows], dtype=np.float64)


def diff_stats(a_rows, b_rows):
    n = min(len(a_rows), len(b_rows))
    out = {"frames": n}
    for k in CHANNELS:
        d = np.abs(arr(a_rows[:n], k) - arr(b_rows[:n], k))
        out[k] = {"mae": float(d.mean()), "max": float(d.max()),
                  "identical_pct": float(np.mean(d == 0) * 100),
                  "within_tol_pct": float(np.mean(d <= TOL) * 100)}
    ba, bb = arr(a_rows[:n], "brake") > 0.5, arr(b_rows[:n], "brake") > 0.5
    out["brake_decision_agree_pct"] = float(np.mean(ba == bb) * 100)
    return out


def mean_of(stats, k, field):
    vals = [s[k][field] for s in stats]
    return float(np.mean(vals)) if vals else None


def good_replays(live_dir, pattern, notes):
    """bridge_controls.json of replays that ran; failed ones go into notes instead."""
    good = []
    for b in sorted(glob.glob(os.path.join(live_dir, pattern, "bridge_controls.json"))):
        s = load(os.path.join(os.path.dirname(b), "summary.json"))
        if s.get("error") is None and s.get("n_frames"):
            good.append(b)
        else:
            notes.append(f"{os.path.basename(live_dir)}/{os.path.basename(os.path.dirname(b))} failed: {s.get('error')}")
    return good


def summarise_agent(agent_dir):
    agent = os.path.basename(agent_dir)
    lives = sorted(glob.glob(os.path.join(agent_dir, "live_*")))
    fid, rep, inputs_ok, n_frames, notes, gps00 = [], [], [], [], [], []
    live_rows = []
    for ld in lives:
        if not os.path.exists(os.path.join(ld, "live_controls.json")):
            continue
        L = load(os.path.join(ld, "live_controls.json"))
        meta = load(os.path.join(ld, "meta.json"))
        live_rows.append((ld, L, meta))
        n_frames.append(len(L))
        gps = good_replays(ld, "replay_gps_*", notes)
        if not gps:
            continue
        B0 = load(gps[0])
        fid.append(diff_stats(L, B0))
        if os.path.basename(ld) == "live_00":
            gps00 = [fid[-1]]
        s0 = load(os.path.join(os.path.dirname(gps[0]), "summary.json"))
        inputs_ok.append(s0.get("max_input_diff") == 0.0 and s0.get("max_timestamp_diff") == 0.0)
        if len(B0) != len(L):
            notes.append(f"{os.path.basename(ld)}: replay has {len(B0)} frames, live {len(L)}")
        for g in gps[1:]:
            rep.append(diff_stats(B0, load(g)))
    exact, georef = [], []
    for ld, L, _ in live_rows:
        for e in good_replays(ld, "replay_exact_*", notes):
            exact.append(diff_stats(L, load(e)))
        for e in good_replays(ld, "replay_georef_*", notes):
            georef.append(diff_stats(L, load(e)))

    spread = [diff_stats(a[1], b[1]) for a, b in itertools.combinations(live_rows, 2)]

    def block(stats):
        if not stats:
            return None
        return {k: {"mae": mean_of(stats, k, "mae"), "max": float(max(s[k]["max"] for s in stats)),
                    "identical_pct": mean_of(stats, k, "identical_pct"),
                    "within_tol_pct": mean_of(stats, k, "within_tol_pct")} for k in CHANNELS} | {
            "brake_decision_agree_pct": float(np.mean([s["brake_decision_agree_pct"] for s in stats])),
            "comparisons": len(stats)}

    return {"agent": agent, "live_runs": len(live_rows),
            "frames_per_run": [int(n) for n in n_frames],
            "reached_goal": [bool(m.get("reached_goal")) for _, _, m in live_rows],
            "inputs_bit_identical": all(inputs_ok) if inputs_ok else None,
            "fidelity_live_vs_bridge": block(fid),
            "bridge_repeatability": block(rep),
            "fidelity_gps_plan_run00": block(gps00),
            "fidelity_exact_plan": block(exact),
            "fidelity_georef_plan": block(georef),
            "live_to_live_spread": block(spread),
            "notes": notes}


def fmt(b, k, field="mae"):
    if not b:
        return "—"
    v = b[k][field]
    return f"{v:.4f}" if field in ("mae", "max") else f"{v:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--agents", nargs="*")
    args = ap.parse_args()
    data = os.path.expanduser(args.data)
    dirs = [os.path.join(data, a) for a in args.agents] if args.agents else \
        sorted(d for d in glob.glob(os.path.join(data, "*")) if glob.glob(os.path.join(d, "live_*")))
    results = [summarise_agent(d) for d in dirs]
    json.dump(results, open(os.path.join(data, "fidelity_summary.json"), "w"), indent=1)

    def sci(b, k, field):
        return "—" if not b else f"{b[k][field]:.1e}"

    lines = ["| Agent | Live runs | Reached goal | Inputs identical | Steer MAE live↔bridge | Steer max | "
             "Throttle max | Brake max | Frames identical (steer) | Brake decision agree | "
             "Bridge repeat max (steer) | Live↔live MAE (steer) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        f, rp, sp = r["fidelity_live_vs_bridge"], r["bridge_repeatability"], r["live_to_live_spread"]
        lines.append(f"| {r['agent']} | {r['live_runs']} | {sum(r['reached_goal'])}/{r['live_runs']} | "
                     f"{r['inputs_bit_identical']} | {sci(f, 'steer', 'mae')} | {sci(f, 'steer', 'max')} | "
                     f"{sci(f, 'throttle', 'max')} | {sci(f, 'brake', 'max')} | {fmt(f, 'steer', 'identical_pct')} | "
                     f"{(f['brake_decision_agree_pct'] if f else 0):.1f}% | {sci(rp, 'steer', 'max')} | "
                     f"{fmt(sp, 'steer')} |")
    # Route-plan diagnostics (run 00): which part of the gap is the GPS route's origin.
    lines += ["", "Route-plan diagnostics, run 00: max |Δ| live↔bridge per plan (steer / throttle / brake)", "",
              "| Agent | GPS plan (set_route) | Exact live plan | GPS + CARLA geo-reference |", "|---|---|---|---|"]
    for r in results:
        cells = []
        for key in ("fidelity_gps_plan_run00", "fidelity_exact_plan", "fidelity_georef_plan"):
            b = r[key]
            cells.append("—" if not b else " / ".join(f"{b[k]['max']:.1e}" for k in CHANNELS))
        lines.append(f"| {r['agent']} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    open(os.path.join(data, "fidelity_summary.md"), "w").write(table + "\n")
    print(table)
    for r in results:
        for n in r["notes"]:
            print("NOTE", r["agent"], n)


if __name__ == "__main__":
    main()
