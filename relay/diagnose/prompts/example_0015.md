# Base_ConstructionPermutations_0015 — v0000 baseline (E0000)

Result: Failed, DS 44.9, RC 45.5, IS 0.987. Leaderboard infractions: min_speed ×1. CollisionTest: 0 contacts.

## 1. Scene
- Two-lane rural road (Town13), one lane each way. A yellow arrow-board trailer stands in the ego (right) lane at ~20 s;
  **a line of cones continues behind it along the right lane for tens of metres** (the work zone is much longer than the trailer).
- Oncoming traffic uses the left lane (a blue car arrives head-on at ~38 s).

## 2. What the system did (sim time)
- 8.2 s, 11.6 s — System 2 queried, correctly says the lane is not blocked (moving traffic, sign on shoulder). No action.
- 19.2 s — System 2: "static yellow message-sign trailer with cones occupies the ego lane" → picks `lane_bypass_left`. (correct perception)
- ~26 s — v0000 `lane_bypass_left` committed, profile `relay_grid` temporal_004: speed 9.0 m/s, accel 3.5, entry 1.5 s, return 1.25 s,
  total 6.0 s (log line 4937). The plan returns to the right lane right after the trailer.
- ~34 s (8.75 s into the hold, return leg) — `route-lane NC gate tripped on the return leg ... 5 route-lane actor(s); emergency braking`
  (log line 5466): the return point is inside the cone line. Ego stops **in the opposing lane**, ~23 km/h → 0.
- 38–45 s — oncoming blue car stops nose-to-nose (verifier TTC = 0.00). System 2 calls it "moving traffic in the ego lane"
  (it does not know ego is in the opposing lane) → `wait`, then `brake` ×3. Policy `recovery_wait:target_lane_static_blocked`.
- 45–180 s — deadlock, ego never moves again. Sim limit reached.

## 3. Failure
- Type: stranded in opposing lane, head-on standoff with oncoming vehicle → timeout. No physical contact (sensor 0), but a
  near head-on collision (TTC 0).
- Attribution (primary): **primitive plan** — `lane_bypass` does return "when the rear bumper is past the obstruction"
  (guard `passed`), but the obstruction extent is measured once, at commit time, on the perceived snapshot, only within
  `look_ahead_m = 40 m` and merging objects closer than `merge_gap_m = 12 m`. The cone line beyond the trailer was outside that
  measurement, so the unrolled plan (6.0 s) returned into it. (Corrected after reading library/v0000/lane_bypass.py: the return is
  not time-fixed; the extent measurement is too short.)
- Execution note: the harness executes the committed plan open-loop; primitive guards are not re-evaluated during the hold
  (bridge.py: "interrupt edges act only at planning time"), so nothing in the library could notice the cones while passing.
- Contributing: (a) no escape behaviour once stranded in the opposing lane (no primitive/menu entry for "reverse back behind the
  obstacle and yield"); (b) System 2 is not told ego is in the opposing lane, so it reads the oncoming car as lane traffic.

## 4. What should have been done
1. Before committing the bypass, measure the full blocked extent (trailer + cone taper) and the oncoming gap for that whole length;
   set the return point after the last cone (or make the return leg conditional: "stay in the left lane until the route lane ahead is clear").
2. If stranded in the opposing lane with an oncoming vehicle: reverse back behind the trailer into the own lane (yield), wait
   for the oncoming car to pass, then retry with a long enough bypass.
- Can v0000 express it? Partly. `lane_bypass` already returns by obstruction extent, but the extent measurement must reach the
  end of the work zone (PARAMS `look_ahead_m` / `merge_gap_m`, or measure the obstruction along the borrowed lane while passing),
  and the guard needs to run during execution (bridge/harness: the hold is open-loop today). The yield-reverse exists only as `back_bypass` /
  `creep_back`, which were not offered/chosen in the opposing-lane state.

## 5. Evidence
- Video: recordings/front_topdown.mp4 (4× speed; video t = sim t / 4), key: sim 22, 30, 34, 38, 42 s.
- Log: slots/slot0/logs/0015_shard0.log lines 4937 (bypass profile), 5466 (NC gate on return leg), 6035+ (static_blocked wait).
- System 2: episodes/.../recovery_select/recovery_reason.jsonl (7 queries).

## Cluster key (proposed)
primitive = `lane_bypass`; symptom = `return_blocked_by_obstacle_extent → stranded_in_opposing_lane`.
