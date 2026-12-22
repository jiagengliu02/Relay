"""python3 tools/occ_lane.py RUN_DIR: from the CARLA ground-truth ego track, each spell with the body reaching past the own lane's
left edge (by > 0.3 m): start, duration, distance travelled, peak intrusion.  Own lane from the forced_scene trace row."""
import json, glob, math, sys
import numpy as np
run = sys.argv[1]
rows = [json.loads(l) for l in open(run + '/relay_trace/primitives.jsonl')]
fs = next(r for r in rows if r.get('primitive', '').endswith('@forced_scene'))
rep = [json.loads(l) for l in open(glob.glob(run + '/episodes/*/scenarios/*/repro_log.jsonl')[0])]
t0 = fs['timestamp']
r0 = min(rep, key=lambda r: abs(r['timestamp'] - t0))
e0 = {a[0]: a for a in r0['actors']}[r0['ego_id']]
yaw = math.radians(e0[6]); fwd = np.array([math.cos(yaw), math.sin(yaw)]); right = np.array([-math.sin(yaw), math.cos(yaw)])
pts = np.array(fs['route_lane']['points'], dtype=float)           # ego frame: x right, y forward
world = np.array([e0[2], e0[3]]) + pts[:, :1] * right + pts[:, 1:2] * fwd
half = 0.5 * fs['route_lane']['width_m']
seg_a, seg_b = world[:-1], world[1:]
def offset(p):
    ab = seg_b - seg_a; u = np.clip(((p - seg_a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
    q = seg_a + ab * u[:, None]; k = int(np.argmin(((p - q) ** 2).sum(1)))
    t = ab[k] / np.linalg.norm(ab[k]); n_right = np.array([-t[1], t[0]])
    return float((p - q[k]) @ n_right)
spells, cur = [], None
L, W = 4.9, 2.1
for r in rep:
    if r['timestamp'] < t0: continue
    e = {a[0]: a for a in r['actors']}[r['ego_id']]
    h = math.radians(e[6]); f = np.array([math.cos(h), math.sin(h)]); rt = np.array([-math.sin(h), math.cos(h)])
    c = np.array([e[2], e[3]])
    corners = [c + sx * L / 2 * f + sy * W / 2 * rt for sx in (-1, 1) for sy in (-1, 1)]
    intr = max(-offset(p) for p in corners) - half            # toward the left
    v = math.hypot(e[8], e[9])
    if intr > 0.3:
        if cur is None: cur = [r['timestamp'], r['timestamp'], 0.0, intr, c]
        cur[1] = r['timestamp']; cur[3] = max(cur[3], intr)
        cur[2] += v * 0.05
    elif cur is not None:
        spells.append(cur); cur = None
if cur is not None: spells.append(cur)
for s_ in spells:
    print(f"  in oncoming lane t {s_[0] - t0:6.1f}+{s_[1] - s_[0]:4.1f} s, {s_[2]:5.1f} m, peak {s_[3]:.1f} m past the edge")
print(f"  total {sum(s_[1]-s_[0] for s_ in spells):.1f} s in {len(spells)} spell(s)")
