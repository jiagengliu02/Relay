"""Per-frame comparison of proxy_standoff outputs: give_back taken AND verifier-eligible, by frame kind."""
import json, sys, collections
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "artifacts" / "handover"
name = sys.argv[1]
files = sys.argv[2:]
res = {}
for f in files:
    rows = [json.loads(l) for l in open(root / name / f)]
    tab = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if "error" in r: continue
        k = (r["primitive"], r["what"])
        gb = r["eligible"] and "give_back" in str(r["path"]) and r["gain_m"] >= 0.3
        tab[k][0] += gb; tab[k][1] += 1; tab[k][2] += r["eligible"]
    res[f] = tab
keys = sorted({k for t in res.values() for k in t})
print("give_back & eligible (eligible) / frames")
print(f"{'':24s}" + "".join(f"{f[-14:]:>20s}" for f in files))
for k in keys:
    print(f"{k[0]+' '+k[1]:24s}" + "".join(f"{res[f][k][0]:>8d} ({res[f][k][2]:>2d})/{res[f][k][1]:<4d}    " for f in files))
