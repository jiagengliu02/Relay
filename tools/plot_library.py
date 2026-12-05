#!/usr/bin/env python3
"""Draw every primitive of a library version in a synthetic scene, coloured by step.

    python tools/plot_library.py [library/v0000] [-o artifacts/library_v0000.png]
"""
from __future__ import annotations

import argparse
import textwrap
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane  # noqa: E402
from relay.library.geometry import box_corners  # noqa: E402

L = Limits()
W = 3.0
SITE = [Obj("sign", "static", 0, 13.5, length_m=3, width_m=1.8)] + [
    Obj(f"cone{i}", "static", -0.6, 18 + 2 * i, length_m=0.4, width_m=0.4) for i in range(5)]
ONCOMING = [Obj("car", "vehicle", -W, 60, heading=math.pi, vy=-14)]


def scene(speed=0.0, objects=(), left="opposing", right="same"):
    return Scene(ego=Ego(speed, L), route_lane=straight_lane(0, W),
                 left=straight_lane(-W, W, flow=left), right=straight_lane(W, W, flow=right),
                 objects=tuple(objects))


CASES = [
    ("brake", scene(8.0), {}),
    ("wait", scene(2.0), {}),
    ("creep", scene(0.0, [Obj("c", "static", 0, 6.0, length_m=1, width_m=1)]), {}),
    ("creep_back", scene(0.0), {}),
    ("swerve", scene(7.0), dict(side="left", lateral_m=1.5)),
    ("back", scene(0.0), dict(side="left", lateral_m=1.0)),
    ("back_bypass", scene(0.0, [Obj("c", "static", 0.3, 5.0, length_m=1.5, width_m=1.5)]),
     dict(side="left", lateral_m=2.0)),
    ("three_point", scene(0.0), dict(side="left")),
    ("lane_change", scene(6.0, left="same"), dict(side="left")),
    ("lane_bypass", scene(0.0, SITE), dict(side="left")),
    ("lane_bypass", scene(0.0, SITE + ONCOMING), dict(side="left")),
    ("lane_bypass", scene(0.0, [Obj("sign", "static", 0, 6.5, length_m=3, width_m=1.8)]), dict(side="left")),
]


def draw(ax, lib, name, sc, values):
    plan = lib.plan(name, sc, values)
    for lane, style in ((sc.route_lane, "-"), (sc.left, "--"), (sc.right, "--")):
        if lane is None:
            continue
        for d in (-0.5 * lane.width_m, 0.5 * lane.width_m):
            pts = lane.center.offset(d).points
            ax.plot(pts[:, 0], pts[:, 1], color="0.75", lw=0.8, ls=style, zorder=0)
    for o in sc.objects:
        c = o.corners()
        ax.fill(c[:, 0], c[:, 1], color="0.35" if o.static else "tab:red", alpha=0.8, zorder=1)
    steps = plan.path()
    cmap = plt.get_cmap("tab10")
    for i, step in enumerate(steps):
        pts = np.array([[s.x, s.y] for s in plan.samples if s.step == step])
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=2.5, color=cmap(i % 10), label=step, zorder=3)
    for smp in ([plan.samples[0], plan.samples[-1]] if plan.samples else []):
        c = box_corners(smp.x, smp.y, smp.heading, L.length_m, L.width_m)
        ax.fill(c[:, 0], c[:, 1], fill=False, edgecolor="tab:blue", lw=1.0, zorder=2)
    arg_text = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in plan.args.items())
    title = "\n".join(textwrap.wrap(f"{name}({arg_text})", 46)) + f"\n{plan.status}" + (f": {plan.reason}" if plan.reason else f", {plan.duration:.1f} s")
    ax.set_title(title, fontsize=7)
    ys = [s.y for s in plan.samples] + [o.y for o in sc.objects if o.static] + [0.0]
    ax.set_ylim(min(ys) - 6, max(ys) + 6)
    ax.set_xlim(-8, 8)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
    if steps:
        ax.legend(fontsize=5, loc="upper right", markerscale=3, framealpha=0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("library", nargs="?", default=str(ROOT / "library" / "v0000"))
    ap.add_argument("-o", "--out", default=str(ROOT / "artifacts" / "library_v0000.png"))
    args = ap.parse_args()
    lib = load_library(args.library)
    fig, axes = plt.subplots(2, 6, figsize=(21, 12))
    for ax, (name, sc, values) in zip(axes.ravel(), CASES):
        draw(ax, lib, name, sc, values)
    fig.suptitle(f"{Path(args.library).name}  (digest {lib.digest})", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(args.out)


if __name__ == "__main__":
    main()
