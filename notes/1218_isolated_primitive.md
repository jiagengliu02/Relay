# 12/18 隔离测试原语，从 v0000 重新开始

## 用户的要求（12/17 夜）

- 测试时要把环境隔离好，只测和这个原语有关的部分，修复也只做局部修改。
- 把之前跑的结果全部删掉，从 v0000 重新开始，今晚一直按这个方式跑。
- 用户不同意为了看成功率去补全栈的 A 组基线。

## 做法

- bridge 新增 `RELAY_FORCE_PRIMITIVE`（默认关闭），相关环境变量还有 `RELAY_FORCE_AT_S`、`RELAY_FORCE_ARGS`、`RELAY_FORCE_MAX_S`。从 AT_S 开始：
  - orchestrator 不再运行 SparseDrive 和 System 1；
  - 指定的原语闭环执行到自己结束（完成或中止），不经过验证器筛选，也不受 harness 的 NC/DAC 门约束；
  - 原语结束后原地刹停到窗口结束；
  - 热身期间（控制量仍用回放）也不做恢复选择，所以完全不调用 System 1。
- `tools/primitive_eval.py`：
  - 用源运行（v0000 full200）自己的控制量回放到它提交那次恢复的那一步，即 handover_eval 的锚点：有失败的那次恢复就用它，否则用第一次；
  - 在这一步强制执行原语。`auto` 表示用源运行当时提交的原语；
  - 结果字段包括 end（exit / abort / not_applicable / timeout / running_at_end）、碰撞和严格判据。
- 冒烟测试（0020，lane_bypass_left，v0026）：15.7 s 强制开始，全程由 recovery_hold 控制。这次运行用的结果已经随旧结果一起删掉了。

## 清理（12/18 00:08）

- 已删除：12/15 以来所有接管评测的 carla 结果、artifacts/handover/*、artifacts/review/*，以及 custobs_r2 派生的 sources。
- 旧库版本（artifacts/runs/*，含 standoff 下的 v0002–v0026）已打包到 `artifacts/archive/libraries_before_reset_1217.tgz` 后删除。
- 保留：源运行 v0000_full200、v0000_hard10、12/14 的回放校准运行、sources 里 v0000 的索引、e0。
- 磁盘剩余空间从 6.8 G 变为 48 G。

## 基线 iso_v0000（library/v0000）

- 用源运行的 33 个失败场景（35 个里有恢复片段的），在锚点强制执行当时的原语，每个场景跑 2 次：
  - iso_v0000：非 brake 的 12 个（lane_bypass_left ×10，creep 0016，back_left 0019，wait 1028），时长上限 150 s；
  - iso_v0000_brake：brake 的 21 个，时长上限 20 s。

## 01:00–01:45 v0000 baseline observations and iso v0001

- Reroll (bridge, 12/17) removed from isolated defaults: v0000 back_off "reverse 2 m" restarted every 0.5 s
  and the car backed 30 m (1020). Non-brake baseline restarted without reroll; first (reroll) results archived
  at artifacts/handover/iso_v0000_reroll_discarded.
- Bridge now logs the scene given to a forced primitive (`<name>@forced_scene`: lanes with centre points,
  objects); scratchpad fromlog.py rebuilds it offline and reproduces the CARLA decision exactly (1021).
- 0016 creep `not_applicable / no room ahead`: correct, an oncoming car stands 4 m ahead; the source picked
  the wrong primitive.
- 0012: harness marks the oncoming left lane as `same` (adjacent_lane_flows); bd_4 drives at -8 m/s in it.
- 1021 lane_bypass `abort / no usable gap`: `_borrow` counted the whole merge-back curve (~20 m at 10 m/s,
  lateral-acceleration bound) as use of the borrowed lane, reaching a car parked in the oncoming lane at 38 m;
  after each back_off the gap never opened.
- **iso v0001** (artifacts/runs/iso/library/v0001 = v0000 + lane_bypass `_borrow` stretch ends once the body is
  back within own lane edge + 0.3 m). Offline on logged scenes: 1021 abort→exit; 0021/0023/1015/0012/0020/0015
  unchanged (exit). tests/test_lane_bypass_iso_v0001.py (4). CARLA: iso_v0001, 9 lane_bypass_left cases × 2.

## 02:00–02:30 lane_bypass collisions in the oncoming lane; iso v0002

- v0000 non-brake r0: 0021 (pass_), 1015 (pass_), 0023 (return_) collide with oncoming cars. Same pattern:
  the oncoming car is beyond sensing (~60–90 m; 0021 Mustang at 103 m) when `enter` is chosen, comes into
  view at ~60 m while the car is beside the obstruction, and pass_/return_ have no check. Oncoming speeds
  14 (0021) / 21–24 m/s (1015, 0023). The car also tracks the entry badly (yaw ±20°, ~5 m/s instead of 10),
  so a 4 s pass takes 5.5 s.
- Radar rig: four radars at ±45°/±135° yaw, 90° hfov, 0.1° vfov; dead ahead is the seam of two radars and
  far points are rare (`radar_far_debug.far_moving_points` = 0 while the car is 80–100 m out). A forward
  long-range radar (default-off hook) is a separate perception lever, not tried yet.
- **iso v0002** = v0001 + lane_bypass `meet` interrupt on enter/pass_: out of the own lane, if oncoming traffic
  reaches the rest of the borrowed stretch before need+0.5 s, `meet_stop` (6 m/s²) and stand until clear.
  tests/test_lane_bypass_iso_v0002.py (4). CARLA iso_v0002 queued (9 lane_bypass_left cases × 2) after brake.
- Bridge: forced holds now also log `@cl_scene` at each closed-loop replan.

## 02:50 iso v0003

- 0012 r1 (with lane points) reproduces the CARLA decline exactly: the car is handed over 3 m left of its own
  lane's centre, already in the left lane with the first barrier beside it (span rear 4 m behind its front);
  `entry_clears` plans a move out of the own lane, finds it too close, back_off, ABORT.
- **iso v0003** = v0002 + `Edge(START, pass_, guard=already_out)`: already standing in the borrowed lane
  (closer to its centre than the own lane's, within its half width) with an obstruction ahead → pass on
  (meet interrupt still guards pass_). Offline: 0012 abort→exit, 0015 starts in pass_ too; 1021/1015/1029
  unchanged. tests/test_lane_bypass_iso_v0003.py (2). iso_v0002 CARLA run dropped in favour of iso_v0003.
- Perception lever checked: leaderboard allows 4 radars (all used, also feed System 0); lidar 85 m, radar
  100 m. No cheap range extension.
- v0003 also (before its CARLA run started): `_room_behind` ignores moving objects travelling against the
  own lane. 0020 r1 (lane points) aborted as boxed_in after two back-offs because an oncoming car 72 m out on
  a bend, extrapolated straight, landed behind the car; it needs ~5 m of back-off. Offline all 8 logged
  lane_bypass scenes now plan to exit (v0000: 3 aborts). Test added (3 in v0003 file).

## 03:40 v0000 1020 r1; layout scrapes on entry

- 1020 r1: same class as 0021 (Lincoln 97 m out at decision, 11.5→13.9 m/s). The Lincoln braked itself in the
  last 30 m (13.9→2.4 m/s): a standing car (v0003 meet_stop) would likely have been avoided.
- Layout scrapes on entry: 1020 r1 clipped the gnome (the obstruction), 0021 r0 the trafficwarning. Planned
  entry heading peaks ~30° (sharp S from standstill), actual yaw ~18° → the car moves out too little beside the
  obstruction. Candidate fix if v0003 still scrapes: larger side_margin_m / longer minimum entry path.
- iso_v0003 0020 r0 invalid: TM bind error on 32700 at start (brake run's evaluator still held it); rerun later.

## 03:55 iso_v0003 first look; iso v0004

- iso_v0003 0021 r0: the Mustang came into view, meet_stop fired (during enter), the car stood and the
  Mustang stopped 9.7 m ahead — no collision. Then a stand-off for 2+ minutes (as foreseen). 0015 r0 also
  stands in meet_stop; 0012 r0 completed (EXIT at 52 s).
- Found: `pass_` produces one plan row, and execute.py evaluates interrupt edges only at rows k in
  range(n0+ROW_EVERY-1, len-1), i.e. never for a one-row step. So v0002/v0003's meet interrupt on pass_ was
  never checked while planning (enter's interrupt did fire). Fix in the library: plain `Edge(pass_, meet_stop,
  guard=meet)` before the pass_ loop.
- `Rollout.shift` mirrors the lateral when reversing (shift(+2, speed<0) moves 2 m left); retreat compensates.
- **iso v0004** = v0003 + pass_ meet edge + `stalemate` (stood ≥4 s in meet_stop, meet persists, a vehicle at
  ≤1 m/s in the borrowed lane within 30 m ahead, car's front still behind the obstruction, room behind) →
  `retreat` (reverse 5 s at 1.5 m/s shifting back to the own lane centre, aimed at the end station, corrected
  on a fork) → wait. Offline: synthetic stand-off ends 0.14 m from the own lane centre; 8 logged scenes still
  exit. tests/test_lane_bypass_iso_v0004.py (2); iso tests 13 pass. CARLA iso_v0004 queued on the 5 baseline
  slots; iso_v0003 keeps its 3.

## 04:25 iso_v0003 results so far; iso v0005 prepared

- iso_v0003 (3 valid): 0021 r0 and 0015 r0 no collision, stand-off until timeout (fixed in v0004); 0012 r0
  EXIT at 52 s, then hit at +82 s by a car from behind while standing (post-primitive brake) 10° off the lane.
- iso_report: contact time now from the other actor nearest the contact point (a car standing on it dated the
  contact to its arrival); new kind `coll_after` = hit more than 2 s after the primitive ended.
- **iso v0005** = v0004 + `Edge(settle, settle, guard=unsettled)`: settle until |offset| ≤ 0.3 m and heading
  within 3° of the own lane, at most 6 s. Tests (4); iso tests 17 pass. Not on CARLA yet.

## 04:50 iso_v0004 0020; v0005 extended; iso_v0003 stopped

- iso_v0004 0020 r0: meet_stop → retreat fired (78.6 s) and the car backed into its lane, but it ended 21° off
  the lane (shift ends parallel to its start heading; the car had stopped askew), nose in the oncoming lane.
  Standing there, it was hit by an oncoming Lincoln at ~100 s. Also many enter→give_way flips in dense traffic.
- v0005 additions: retreat ends with a reverse arc (20° wheel) that makes the car parallel to the own lane, the
  lateral target corrected on a fork with the arc included (askew starts −21°/−10°/0° end straight and inside the
  own lane); stalemate's room check uses the retreat's own length (~10 m) against static and same-way objects
  instead of back_off's 3 m. iso tests 20 pass; 8 logged scenes exit.
- iso_v0003 stopped (superseded); its 3 slots run iso_v0005 (9 cases × 1).

## (clock 03:55) iso_v0004 results; iso v0006

Note: the times in earlier headings of this file were my estimates and run ~1 h ahead of the system clock;
from here headings use `date`.

- iso_v0004 (valid): 0012 r0 **ok** (strict pass, 41.9 m on); 0020 r0 retreat then hit standing askew (fixed in
  v0005); 0023, 0015, 1015 r0 timeout in meet_stop, no collision. 3 invalid (CARLA 120/300 s timeouts; load avg
  ~120 on the machine).
- The three timeouts: oncoming cars stopped in a queue 0–5 m in front of the car in the borrowed lane. 0015, 0023:
  the car's front was already beside the obstruction, so v0004/v0005's stalemate (front behind the obstruction)
  never fired. 1015: the obstruction was already passed (no span), so nothing let it merge back.
- **iso v0006** = v0005 + `Edge(meet_stop, return_, guard=met_passed)` (obstruction passed, out of the own lane →
  merge back) + retreat from beside the obstruction: back straight along the lane until the front is 1.5 m
  behind the obstruction's rear, then the v0005 shift + straightening arc; stalemate no longer requires the front
  behind the obstruction (its room check covers the full retreat). On the three logged stand-off scenes:
  0015/0023 stalemate → retreat ends in the own lane (offset −0.13/−0.16 m, heading ≤0.3°, 13/12 m reversed);
  1015 met_passed. tests/test_lane_bypass_iso_v0006.py (2); iso tests 22 pass; 8 logged scenes exit.
- iso_v0004 stopped; iso_v0006 runs on its 5 slots (9 cases × 1); iso_v0005 continues on 3.

## (clock 04:25) iso_v0005 results; iso v0007

- iso_v0005 (valid): 0012 r0 **ok** again (52 m on); 0020 r0 exit but hit static.fence at +25.6 s. 2 invalid
  (CARLA on GPU 2 / port 33000 timed out twice; that slot moved to GPU 5).
- 0020 under v0005: enter cut short by give_way (37.45), then at 38.45 pass_ → `passed` → return_ while the
  obstruction (bd_stationary_1) was still 10–12 m ahead and the car 17° askew; the merge-back turned 45° right at
  10 m/s into the fence. Cause: v0000 `passed` = no obstruction within merge_gap_m (12 m) of rear bumper − 1 m,
  which also holds when the obstruction is still ahead just beyond that window.
- **iso v0007** = v0006 + `passed`: the nearest obstruction within look_ahead_m (from rear bumper − 1 m) is absent
  or its rear is more than regap_m = 12 m ahead of the front. (25 m broke 1021: a parked car 36 m out straddles
  both lanes on the bend, so the borrow would have to cover it.) tests/test_lane_bypass_iso_v0007.py (3); iso
  tests 25 pass; 8 logged scenes exit. iso_v0005 stopped; iso_v0007 on slots 1:32500, 5:33000, 3:33500.

## (clock 04:40) iso_v0006 results; iso v0008

- iso_v0006 (first 5): 0012 **ok** (60.8 m on). 0015, 0023, 0021, 0020: collisions, all during or right after the
  retreat that v0006 newly allowed beside the obstruction:
  - 0015, 0023: the reversing path swept the trafficwarning trailer standing at the head of the works in the own
    lane behind the car (the room check only looked straight back along the heading).
  - 0021: the retreat ended 0.7 m into the oncoming lane (own-lane offset −0.99 m in a 2.75 m lane); the Mustang
    it yielded to side-swiped it. Cause: AgenticDriving's controller clamps the rack to 0.22 when reversing in
    lane_bypass (`LANE_BYPASS_REVERSE_MAX_STEER`, sparsedrivev2_pid.py:63, ~14° of wheel) while the plan used
    30°: yaw rate came out at ~7°/s against ~17°/s planned. (Frozen; planned around.)
  - 0020: same under-steer from a 23° askew start: the nose stayed in the oncoming lane and the impala, moving
    off once the car backed, clipped it at 49.5 s.
- **iso v0008** = v0007 + `_plan_retreat`: (1) all reversing within reverse_max_steer_deg = 12°; the sideways part
  lasts as long as that takes (1.2·√(4·wb·|lat|/tan 12°)/v, longer when the shift saturates, ≤ 16 s); straightening
  arc at 12°. (2) the swept body (+0.3 m) is checked against every standing object, except those already touching
  the margin at the start pose (the met car, the obstruction alongside); a hit sends the car straight back past
  that object (front 1.5 m behind it) before it turns in; no plan if the straight path itself is blocked or
  > 25 m. stalemate uses the plan; its free_distance check now covers same-way moving traffic only.
  On the logged retreat scenes: 0015 22.7 m reversed, offset 0.01; 0023 21.0 m, 0.02; 0021 20.5 m, 0.02;
  0020 23.5 m, 0.42. tests/test_lane_bypass_iso_v0008.py (3); iso tests 28 pass; 8 logged scenes exit.
- iso_v0007 stopped before any result (its retreat is v0006's). iso_v0008: 0021/0015/0023/0020 on slots
  1:32500, 5:33000, 3:33500; 1015/1020/1021/1029/0012 queued on v0006's 5 slots once it finishes.

## (clock 05:00) iso_v0006 rest; iso v0009

- iso_v0006 final (9): 0012 ok; collisions 0015, 0023, 0021, 0020 (retreat, fixed in v0008), 1020 (premature
  merge-back → fence → controller swerving at 7–10 m/s into a Mercedes; the `passed` bug fixed in v0007),
  1029, 1015; 1021 coll_anchor (−14 s).
- 1029: at 38.85 s the rear bumper was 3.3 m short of clearing the obstruction at 6.9 m/s when an oncoming Charger
  (65 m, 23 m/s) set meet; meet_stop braked it to a stand in the oncoming lane, met_passed merged back at 40.6 s,
  the Charger hit it at 42 s. → **iso v0009** = v0008 + `_committed`: moving (≥ 2 m/s) and within commit_m = 6 m
  of clearing (span.front + front_margin − rear bumper), meet does not fire. tests/test_lane_bypass_iso_v0009.py
  (3); iso tests 31 pass; 8 logged scenes exit; the 4 logged retreat scenes still retreat.
- 1015: entered at 79.5 s with a Lincoln 106 m out at 22–26 m/s (beyond radar range); meet at 80.85 s with it
  ~49 m / 2 s away: nothing clears the lane in 2 s. Sensing limit, not fixed in the primitive.
- iso_v0009 queued on all 8 slots after iso_v0008 finishes.

## (clock 05:10) iso_v0008 first results; iso v0010, v0011

- iso_v0008 (3 so far): no retreat collisions. 0021: retreat fine, then no gap for 30 s → ABORT (no collision).
  0015: retreat, re-entry, pass, return, EXIT, no collision, but strict fail: it ended ~10 m off the carriageway.
  0020: retreat fine; re-entry from 20 m back, then trafficwarning + Mercedes collisions.
- 0020: on re-entry `passed` (v0007: obstruction rear > regap_m ahead of the front) held at once because the
  car had backed 20 m; return_ at 76.1 s drove into the trafficwarning. → **iso v0010** = v0009 + `passed` needs a
  just-passed static object (its occupancy front between rear bumper − merge_gap_m and the front) for the
  far-obstruction case. tests/test_lane_bypass_iso_v0010.py (3).
- 0015: re-entry from 20 m back; the move-out from a stand covers ~4 m (entry_s 1.5 s), merge stretches it to
  ~5–10 m and the heading swings 30–45°; meet_stop stopped it there (72.7 s) pointing off the bend; pass_ from that
  pose took it 5.85 m off the route lane (beyond the borrowed lane) and AgenticDriving then gave no
  adjacent_lane_flows, so the bridge fell back to a straight lane on the car's heading; return_/settle used it and
  the car left the road (outside_route_lanes 6 m). → **iso v0011** = v0010 + `_move_out` spreads the move out over
  min(entry_comfort_m 18 m, room to the obstruction − 2 m) when that is longer (swing 30.8° → 17.2° with 25 m of
  room; unchanged close to the obstruction). tests/test_lane_bypass_iso_v0011.py (2); iso tests 36 pass; 8 logged
  scenes exit.
- iso_v0009/v0010 never queued to CARLA; iso_v0011 queued on all 8 slots after iso_v0008.

## (clock 05:20) iso_v0008 rest
- 1029: Charger at +10.2 s, as under v0006 (the commit fix is v0009+). 1020: coll_anchor (−5.5 s, before hand-over).
- 1015: retreat fine; re-entry at 73.6 s with a Mercedes ~115 m out at 20–24 m/s (unseen); the move out swung
  25° and meet_stop stood it askew in the oncoming lane at 76.5 s; the Mercedes swerved into it at 78.5 s. The
  v0011 roomier entry (room ~20 m here) reduces the swing; sensing range is the root.

## (clock 05:40) iso_v0008 final; iso v0012
- iso_v0008 final (9): 0012 ok; 0021, 1021 abort (no collision); 0015 strict fail (off the road, no collision);
  collisions 0020, 0023 (re-entry `passed` bug, fixed v0010), 1029 (fixed v0009), 1015 (unseen fast car +
  askew stop); 1020 coll_anchor. No collision during any retreat (0015 ×1, 0021 ×1, 0020 ×1, 0023 ×2, 1015 ×1,
  1021 ×1).
- 1021: after the retreat it entered, give_way stopped it 23° askew with the nose 1.7 m into the oncoming lane; an
  oncoming car stopped 4.5 m from its nose and both stood until the 30 s wait limit. → **iso v0012** = v0011 +
  `poking_out` (in wait, standing ≥ 1 s, body corners > 0.4 m past the own lane edge, retreat feasible incl.
  same-way traffic behind) → retreat; and `_plan_retreat` tries both "shift then straighten" and "straighten then
  shift", keeping the shorter clean one (askew starts: 1021 28.4 → 13.1 m; 0020 23.5 → 15.9 m, end offset 0.42 →
  −0.01; 0021 20.5 → 15.0 m). tests/test_lane_bypass_iso_v0012.py (2); iso tests 38 pass; 8 logged scenes exit.
- iso_v0011 stopped before results; iso_v0012 on all 8 slots (9 cases × 1).

## (clock 05:55) iso v0013
- iso_v0012 1015: re-entered 73.9 s (Mercedes 107 m out, unseen, 25 m/s); at 75.65 s, 10.6 m short of the works
  and 34.5° askew, meet → meet_stop; the car stood in the oncoming lane, then (own off −4.03, span None) `passed`
  held and return_ took it across the Mercedes at 11 m/s.
- **iso v0013** = v0012 + `duck_back` (meet, ≥ duck_room_m = 8 m of room to the obstruction, the `duck` plan ends
  in the own lane (intrusion ≤ 0.4 m), ≥ 1 m short of the obstruction and touches nothing standing) → `duck`:
  merge to the own centreline braking at v²/2·room (1–4 m/s²) and stop; Edge(enter|pass_, duck) before the meet
  edges; Edge(duck, wait). 1015 at 75.65 s: back in lane (off −0.2, intrusion 0.15) 1.3 m short, in 3.0 s.
  tests/test_lane_bypass_iso_v0013.py (2); iso tests 40 pass; 8 logged scenes exit.
- v0012's invalid-row rerun dropped; iso_v0013 queued on 8 slots after iso_v0012.

## (clock 06:10) iso_v0012 final; iso v0014
- iso_v0012 (9): **0012 ok, 1029 ok** (the v0009 commit rule held at the obstruction's end); 0023 fail (four
  retreats, no collision, time ran out); collisions: 0021 and 1020 during the retreat (the met car moved off and
  squeezed past at ~7 m/s while the car was still ~0.5 m into its lane), 0020 (after a return_ from 29° askew it
  stood 2.3 m into the oncoming lane facing an Audi), 0015 (settle at 10 m/s on a made-up straight lane, into the
  verge), 1015 (unseen Mercedes, see v0013); 1021 invalid (CARLA time-out).
- Retreat exposure (planned, metres into the oncoming lane × s): v0012's order choice is already lower than
  v0008's (0021 26.0 → 2.7, 1020 14.9 → 3.5, 0020 22.6 → 12.3), so the squeeze is the met car moving early.
- **iso v0014** = v0013 + retreat_speed 1.5 → 2.5 m/s (sideways progress is per metre: out of the oncoming lane
  ~40 % sooner; 12° wheel at 2.5 m/s is 0.47 m/s² lateral); settle at the speed from which a settle_s step still
  stops 3 m short of the next obstruction (1020: a gnome 20 m on hit at 10 m/s); `_lane_lost` (no side lanes and
  exactly zero offset/heading to the route lane = the bridge's straight fallback) → return_/settle stop instead.
  tests/test_lane_bypass_iso_v0014.py (3); iso tests 43 pass; 8 logged scenes exit; retreat probes end ≤ 0.03 m off.
- iso_v0013 running on 8 slots; iso_v0014 queued after it.

## (clock 06:20) iso v0015
- 0020 under v0012: at 68.85 s, standing 29° askew 1.4 m into the oncoming lane, `passed` held because no
  obstruction was found ahead (span None: the obstruction 20 m on fell outside the lane-occupancy test from that
  pose) → return_ at 7.6 m/s into a standing Audi. Same pattern 1015 at 77.8 s (span None, own off −4.03).
- Asking for "something was just passed behind" broke 1029 (perception keeps nothing behind the car: at 39.15 s
  under v0012 no static object within 20 m). **iso v0015** = v0014 + `passed` with span None only when the heading
  is within passed_max_rel_deg = 12° of the lane. 0020 68.85 → False, 1015 77.8 → False, 1029 38.65/39.15 → True.
  tests/test_lane_bypass_iso_v0015.py (2); iso tests 45 pass; 8 logged scenes exit. Queued after iso_v0013
  (replacing the v0014 queue; v0014 never ran).

## (clock 06:35) iso_v0013 results; iso v0016
- iso_v0013 (6 so far): 0012 ok; 0020 timeout, no collision (13 entries given up within 0.2–2 s, retreats, ducks);
  collisions: 0023 (return_ at 108 s, Charger), 0015 (meet_stop beside an oncoming Mercedes at 75 s; a Lincoln
  during a retreat), 1015 (Lincoln and Mini during two retreats at 1.5 m/s, a Nissan during settle); 1020
  invalid. Oncoming traffic is dense in these Base/Generalization CustomObstacles routes; contacts are mostly
  low-speed side contacts while the car is partly in the oncoming lane.
- 0020: the gap reading flips between replans (free time inf → 0 → inf → 1.5 s within 1.4 s: an oncoming car
  inside the borrowed stretch dropped and found again by perception).
- **iso v0016** = v0015 + `ready` step: wait → ready on gap_open; ready stands; → wait when the gap closes;
  → enter only when gap_confirmed (time_in_step ≥ gap_confirm_s = 1.0 s and still open).
  tests/test_lane_bypass_iso_v0016.py (2); iso tests 47 pass; 8 logged scenes exit (wait > ready ×2–3 > enter).
- iso_v0016 queued after iso_v0013 (replacing the v0015 queue; v0015 never ran).

## (clock 07:10) iso_v0016 partial; iso v0017
- iso_v0016 (6 valid of 9 so far): 0012 ok, 1029 ok; 0020, 0023 safe fail (no collision; 0023 collided under
  v0013); collisions 0015 (Mini during a retreat at 111 s, Nissan at meet_stop), 1015 (Audi TT at meet_stop, 54 s).
  1020 invalid again: TM port 33200 still held by the previous run's evaluator 20 s after "done" (queued rerun of
  invalid rows now waits 60 s).
- Ratio across versions (valid / ok / safe / coll): v0000 8/1/3/4, v0006 9/1/0/8, v0008 9/1/3/5, v0012 8/2/1/5,
  v0013 8/2/2/4, v0016 6/2/2/2.
- 0020 ground truth vs perception (v0016, 50–82 s): oncoming cars every ~6.5 s at 14 m/s (~95 m apart); each is
  first seen 50–63 m out, never at 75–100 m. A bypass from standstill there needs 6.7 + 1 s over a 39 m stretch,
  i.e. ~150 m of clear lane: no gap in that stream ever suffices, and "nothing seen" read as free forever.
- **iso v0017** = v0016 + phantom oncoming car in gap_open (opposing lanes only): free time ≤ (front + phantom_range_m
  80 − stretch end) / max(phantom_min_mps 8, fastest moving vehicle seen). Offline: 1029 still enters; 0020, 0021,
  0023, 1021, 1015 wait and abort ("no usable gap") on the frozen logged scene; 0012/0015 start already out.
  tests/test_lane_bypass_iso_v0017.py (2); iso tests 49 pass. Queued after the iso_v0016 rerun.

## (clock 08:10) iso_v0016 final; iso_v0017; iso v0018
- iso_v0016 final (9 valid): ok 0012, 1029; safe fail 0020, 0023, 1021; collisions 0021 (two retreats), 0015
  (retreat, meet_stop), 1015 (meet_stop), 1020 (27 s meet_stop in the oncoming lane, Mustang at 4.6 m/s).
- iso_v0017 (7 of 9): no collisions. 0012 ok; 0020, 0021, 0023, 1015, 1020, 1021 declined at hand-over (the
  applicability rollout predicts "no usable gap" under the phantom car); 0015 retreated out of the oncoming lane
  (own offset +1.6 m) and aborted after 30 s. 1029 regressed: moving out, the stretch end grew 23.8 → 31.5 m,
  the phantom closed the gap, give_way ×5.
- Ground truth 0020/1020: an oncoming car every ~7 s; after one leaves the stretch the next reaches it in 3–4 s,
  the bypass needs ~7.7 s. No gap in the window is enough to pass from standstill with full clearance.
- **iso v0018** = v0017 with the phantom only for moving out (gap_open from wait/ready); gap_lost uses seen
  traffic only. tests/test_lane_bypass_iso_v0018.py (3); iso tests 52 pass. Queued after iso_v0017.

## (clock 08:35) ground-truth gap feasibility; long-range radar hook; iso v0019
- iso_v0017 final (9 valid): ok 0012, 1029; 7 safe fails; **0 collisions** (first version without any).
- Ground truth (repro_log, opposing-heading cars not yet past the ego, 40 m stretch, need 7.7 s), share of time a
  bypass from standstill fits: 0020 0%, 1020 0%, 0021/1021 one ~1 s window, 0023 13% (2–3 s window every
  7–8 s), 1015 46%, 1029 a few windows. 0023 and 1015 are feasible but need ~150 m of verified clear lane;
  perception confirms oncoming cars only 50–60 m out (two 90° radars at CARLA's default 100 m range).
- Perception hook (AgenticDriving, default off) **RELAY_PERCEPTION_RADAR_LONG=1**: one extra forward radar
  `radar_long` (yaw 0, 20°×2°, range 200 m, 6000 pts/s, x 2.6 z 1.0) registered next to the BridgeDrive rig in
  perception_helper; its payload is kept apart from the worker feed (obs["relay_radar_long"]) and merged only into
  the radar_far tracker's input, which then keeps returns out to 200 m. Offline: a car 150 m out at 14 m/s is
  confirmed within 1 s (at 135 m).
- **iso v0019** = v0018 + phantom_range_m 150 + phantom speed only from cars coming down the borrowed lane
  (velocity against the lane tangent). tests/test_lane_bypass_iso_v0019.py (4); iso tests 56 pass.
  Queued after iso_v0018 with --env RELAY_PERCEPTION_RADAR_LONG=1.

## (clock 09:20) iso_v0018 final; radar hook reworked; iso_v0019 rerun
- iso_v0018 final: 0012 ok; 1029 primitive clean (enter 37.9 → EXIT 49.6, no give_way) but `coll_after`: a
  standing Charger 4.7 m ahead, facing the ego, drove into the standing ego at 63 s; 7 declined/aborted; no
  collision while the primitive ran.
- iso_v0019 first attempt: every run refused by the leaderboard ("Too many sensor.other.radar … maximum 4, 5
  requested"). Hook reworked: RELAY_PERCEPTION_RADAR_LONG=1 now sets radar1/radar2 `range` to 200 m (no extra
  sensor); the helper strips returns beyond 100 m from the worker feed (bd_input_data) and passes the full returns
  as obs["relay_radar_full"], merged into the radar_far tracker's input only (far_max 200 m). Offline: a car
  150 m out at 14 m/s seen by radar2 is confirmed within 1 s at 135 m. Failed v0019 outputs removed; rerun 09:16.

## (clock 09:35) radar range is fixed by the leaderboard; hook reverted; iso_v0018 repeats
- iso_v0019 rerun: perception still never placed a car beyond ~80 m in a useful way (0023 moved out at 61 s and
  met a car at 64 s). Cause: fail2drive leaderboard `agent_wrapper.py:194-197` overwrites every radar's
  `points_per_second` = 1500 and `range` = 100 m (lidar range 85 m at line 171), whatever the agent asks. Longer
  sensing would mean changing the benchmark's sensor rules: not done. The RELAY_PERCEPTION_RADAR_LONG hook was
  removed from AgenticDriving again (perception_helper.py, agenticdriving_carla_helper.py; no trace left);
  iso_v0019 stopped (it was phantom 150 m without the sensing to back it).
- Bound: with radar capped at 100 m and oncoming traffic at 14 m/s, at most (100 − 40)/14 ≈ 4.3 s of clear stretch
  can ever be verified; a bypass from standstill needs ~7.7 s. 0023/1015 have real gaps but none can be confirmed
  with the benchmark's sensors; 0020/1020/0021/1021 have none at all.
- Candidate: iso v0018 (phantom 80 m on entry only). Repeats r1–r2 of all 9 cases started 09:35 under iso_v0018.

## (clock 10:35) iso_v0018 repeats; 1029 is a real conflict; iso v0020
- iso_v0018 ×3 (valid so far; 3 r2 rows lost to CARLA 120 s start time-outs, rerunning): 0012 ok ×3; 1029
  coll_after ×3; every other case declined/aborted, no collision while the primitive ran.
- 1029 coll_after is not a harness artefact. r2 ground truth: the Charger was 139 m out at 36 s in the oncoming
  lane at 18–25 m/s; the car moved out at 37.9 s (Charger ~120 m, beyond the 100 m radar; the phantom assumed
  8 m/s), returned at 41.3 s with the Charger 18 m ahead at 20 m/s; it braked and swerved, stopping 4.6 m off the
  ego's nose at −145°, and the boxes touched. Earlier "ok" 1029 runs were lucky.
- Bound with 100 m sensing and oncoming cars up to 25 m/s: (100 − 24)/25 ≈ 3 s verifiable vs 6.6 s needed even
  for 1029's short stretch. No scene carries a speed limit.
- **iso v0020** = v0018 with phantom_min_mps 25. Offline: 1029, 0023 wait and abort; 0012, 0015 (start already
  out) unchanged. tests/test_lane_bypass_iso_v0020.py; iso tests 59 pass. Running on 5 slots alongside the
  v0018 invalid-row rerun.

## (clock 11:25) where lane_bypass stands
- iso_v0018 ×3 (27 valid): 0012 ok ×3; 1029 coll_after ×3 (real conflict, see 10:35); 21 declined/aborted;
  no collision while the primitive ran.
- iso_v0020 (phantom 25 m/s): 0012 ok; 0015 retreats out of the oncoming lane and aborts; every other case
  declines at hand-over (wait → not applicable). 1029 included. Expect 1/9 strict, 0 collisions incl. after exit.
- Summary of the night (strict ok / collisions over the 9 cases): v0000 1/4, v0006 1/8, v0012 2/5, v0016 2/4,
  v0017 2/0 (1029 lucky), v0018 1/0 + 1029 coll_after, v0020 1/0.
- Limit: leaderboard radar 100 m (agent_wrapper.py overrides range/points), oncoming traffic up to 25 m/s, no
  speed limit in the scene → a stretch can be confirmed clear for ≤ (100 − stretch)/25 ≈ 3 s, a bypass from
  standstill takes 5.6–7.7 s. Against an oncoming lane with live traffic, lane_bypass cannot move out on
  verified grounds in any of these scenes; it now declines instead of gambling.
- Not tried: nudging out so oncoming TM cars stop for the ego (they do: the Charger in 1029 stopped 4.6 m off);
  it relies on traffic yielding and risks contact under the strict judge.

## 12/19 00:45 雷达 200 m + 助跑超车（v0021）

- 用户要求：雷达可见范围提到 200 m；试"倒车后高速超车"。
- 雷达（默认关，环境变量 `LEADERBOARD_RADAR_RANGE_M=200` 打开）：
  - `/data/jiageng/fail2drive/leaderboard/leaderboard/autoagents/agent_wrapper.py`：雷达 range 读这个变量（点频仍 1500）。
  - AgenticDriving `agenticdriving_carla_helper.py`（bd_input 组装处）：送给 worker 的 4 个雷达只留 ≤100 m 的点；
    每帧前雷达全量点交给 `perception_helper.relay_radar_buffer`。
  - `perception_helper.py`：`_radar_far_agents` 逐帧更新远距跟踪（原来每 0.25 s 只读一帧），量程上限跟随该变量。
  - 改前备份：scratchpad `perception_helper.before_range.py`、`agenticdriving_carla_helper.before_range.py`。
  - bridge 轨迹记录半径 80 → 250 m（只影响日志）。
  - CARLA 实测：1029 来车 184 m 确认（189 m 进入视野）；0020 来车 113 m 确认（118 m 处才生成）。
- 关键发现（按真值）：0020/0021/1020/1021/0023 的对向车在前方 100–130 m 处才生成，1015 是弯道（58 m 内才出现）；
  只有 1029（190 m）、0015（178 m）能从 200 m 雷达受益。这些场景的来车速度：0020/0021/1020/1021 为 11–14 m/s，
  0015/0023/1015/1029 为 23–25 m/s。100 m 雷达下原有确认距离其实是 58–98 m。
- 离线：加速度上限 3.5→5、车速 10→15 只省 0–0.7 s；助跑起步从拐出时刻算省约 1 s（1029/1021 约 4.5 s），
  所需可见距离 163–188 m（来车 25 m/s，余量 1 s），0020 一类仍要 ~240 m。
- v0021 = v0020 +
  - 每辆来车按时间窗判断：拐出前已开过去（车尾在拐出点后 3 m）或回到本车道时还没到借道段末端（余量 1 s）；
  - 幻影车 80 → 170 m；助跑时幻影车放在"拐出时刻车头前方 170 m"（拐出前会再检查一次）；
  - 助跑：wait → back_up（在 12/16/20/25 m 里挑所需可见距离最短的倒车位置，后方有车不倒）→ launch（本车道加速，
    每行检查）→ 到最晚拐出点：空当在则 enter，否则 launch_abort 刹停（最大 6 m/s²）；give_way 刹车也按剩余距离加力。
  - 单测 tests/test_lane_bypass_iso_v0021.py 7 个通过。离线推演 1029 走通 back_up → launch → enter → … → EXIT。

## 12/19 00:50 目标改为"确认安全前提下尽量缩短超车时间/距离"（v0022）

- 用户：凭空生成的车不管；没有超车条件就不超；在确认安全的前提下尽量缩短超车时间或距离。
- 指标：占用对向车道的时间和距离（车身越过本车道边线 0.3 m 起算），以及拍板时需要看清的距离
  （= 借道段末端到车头 + 25 m/s ×（剩余占道时间 + 1 s））。CARLA 实测用 scratchpad `occlane.py RUN`（真值轨迹）。
- 离线扫参（scratchpad `sweep.py`，9 个场景）：规划横向加速度 4 → 7 m/s² 最有效（需看清距离 −25~35 m，
  占道 −0.7~1.2 s）；12 m/s 多数比 10 好；"只偏到够用"只对窄障碍有效（1029：占道 3.6 s/25 m → 2.2 s/17 m）。
- v0022 = v0021 +
  - `_line`：沿"障碍外缘 + 0.4 m + 半车宽"的线超车，不超过对向车道中心线；沿线检查静止物；
  - `plan_lat_accel_mps2=7.0`（拐出/并回规划；Limits 里 7.0 是紧急避让值）；默认过车速度 12 m/s；
  - 车速快时拐出时长压到剩余空间放得下（≥0.5 s）；最晚拐出点改为从远到近逐 2 m 试（不再二分）。
  - 离线需看清：1029 117 m、1020 151 m、1021 163 m、1015 179 m，其余约 195–200 m。

## 12/19 02:10 v0021/v0022 CARLA 与 v0023

- v0021（9）：0012 ok；0020/0021/0023/1015/1021 交接时判定不超；0015 等待超时；1029 倒车 20 m 后等 30 s 超时；
  1020 无效（CARLA 超时）；0 碰撞。
- 1029 诊断（scratchpad `recon.py RUN LIB T...`：用感知 telemetry 在交接时车体坐标系重建场景，逐帧评估判据）：
  看得见的来车经常放行，拦住的是幻影车；CARLA 感知的障碍段更长，助跑后需看清 175–211 m > 170。
  同场景换 v0022：需看清 126–146 m，T=36/47/48 s 会在前一辆车还在 72 m 外时起跑。
- v0022 1020 被拒：交接推演在"助跑→拐出点空当不够→刹停→倒车"中循环。原因是 pass_ 每 0.5 s 一行才检查 passed，
  12 m/s 时差 6 m，借道估计随拐出点跳变（起跑判断和拐出点复核对不上）。
- v0023 = v0022 + max_wait 30→100 s；幻影车 170→180 m（实测进 200 m 视野后 0.3–0.5 s 确认）；
  pass_/借道估计改为每 0.1 s 检查 passed。离线：1029/1020/1021/1015/0015 都能走完，0021 仍等不到。
- iso_v0022b（v0022 额外样本）开跑 15 分钟后停掉，槽给 v0023。
- 02:15 v0022 1029 撞上障碍（蹦床）：感知框宽 1.45 m，实际约 4 m；"min" 线只左移 0.9 m，车身右侧擦上。
  v0024 = v0023 改回对向车道中心线（pass_offset_mode="center"），其余不变。离线 1029/1020/1021/1015 都能走完。
- 03:05 v0023 1015：第二次飞行起步时车开出路面左缘（停在对向车道中心再往左 3.3 m）。
  原因 1：弯道。感知远距离跟踪只保留车头方向左右 15 m 内的雷达点（RADAR_FAR_LATERAL_M），弯道 50 m 外的对向车道
  已偏出这个带，一辆 24 m/s 的车 183 m 处就进了雷达量程，却直到 62 m 才被相机看到；车按"180 m 可见"判定空当开出去。
  原因 2：倒车后车头偏 33°、偏右 1.5 m，仍做了 10 m/s 的飞行起步，冲过头。
  0015（v0023/v0024）：对向每 5–6 s 一辆 25 m/s，退回本车道后不再超，正确。
- v0025 = v0024 + 幻影车放在"对向车道仍在雷达带内（|横向| ≤ 15−1.5 m，直线 ≤ 180 m，从前保险杠量）"的最远处；
  飞行起步要求车头与车道夹角 ≤ 6°、横偏 ≤ 0.6 m；车道在倒车段内弯曲 > 5° 时不助跑。
  离线：1015 一直等（正确），1029/1020/1021/0012 仍能走完。v0023 停掉，5 个槽给 v0025。
- 03:40 v0024 1015 碰撞：同一弯道问题（拐出后在对向车道遇车停下，后车绕弯过来撞上）。v0024 停掉。
- 感知开关 RELAY_RADAR_FAR_LATERAL_M（默认关）：放宽远距跟踪横向带。1015 放到 40 m 可见 114–134 m，仍不够 180 m，暂不用。
- 交通车最高速度恰为限速：13.9 m/s（0020/0021/1020/1021，50 km/h）、27.8（0023/1029/1015/0015，100 km/h）、16.7（0012）。
- 感知开关 RELAY_SPEED_LIMIT_INFO=1（默认关，agenticdriving_carla_helper）：info["relay_speed_limit_mps"] =
  max(本车当前限速, 路线前方 250 m 内限速牌)；Scene 加可选字段 speed_limit_mps（默认 None），bridge 读入并写进 trace。
- v0027 = v0025 + 幻影车速度 = max(看到的最快来车, 1.15 × 限速)，无限速时仍 25 m/s。
  离线（限速手填）：0020/0021/1020/1021 由"等不到"变为能完成（需看清 103–144 m）；1029 仍能（幻影 32 m/s）；0023 仍不超。
- 1021 在 v0022/v0023/v0024 都是 coll_anchor（交接前回放段被撞），结果无效，待查。
- 03:35 限速不可用：轨迹里读到 0015/0020 为 30 km/h（8.33 m/s），但交通车按场景设定 27.8 / 13.9 m/s 行驶。
  限速不是来车速度上限，v0027 不安全，已停；感知开关保留（默认关），不再使用。
- 离线扫参（v0025，幻影 25 m/s）：超车速度 10→16 m/s 只少 5–8 m 视距，加速度 3.5→4.5 只少 2–4 m。
  0020/0021 需看清 185–200 m，可见 164–178 m（障碍长 11–15 m 是主因）——不超是对的。1020/1021 需 143–145 m，可超。
- iso_v0025r：v0025 在 1029/1020/1021 各 2 次重复（槽 5/7/4）。
- 03:55 v0025 完成（9）：ok 0012（4.0 s / 29 m 对向占用）、1020（10.0 s / 20 m，含一次对 128 m 处静止起步生成车的让行）、
  1029（2.6 s / 26 m）；不超 0020/0021/0023/1015/0015/1021；0 碰撞。
  1021 不超是因为轻微弯道：15 m 横向带内只看见 114 m，需 166 m。
- iso_v0026 = v0025 + view_lateral_m 40，配 RELAY_RADAR_FAR_LATERAL_M=40（槽 0/6/2/1/3）。要核对 farconf：
  放宽横向带后确认距离是否真的接近 180 m（遮挡）。
- 04:10 v0025r 1020 碰撞（gnome）：拐出一半遇车 meet_stop，车头离障碍 ~0.5 m；障碍在右前方近处看不见，
  感知静止记忆 2 s 后过期，passed（前方无障碍 + 车头摆正）成立，return_ 并回时扫上障碍。
  感知开关 RELAY_STATIC_MEMORY_AGE_S（默认关）：已确认静止物体保留该秒数（移动车辆失效规则不变）。
- 重开：iso_v0026（9 例，槽 0/6/2/1/3）、iso_v0026r（1020/1021/1029 ×2，槽 5/7/4），
  env：雷达 200 m + 横向带 40 m + 静止记忆 20 s。旧的 v0026（无记忆）改名 iso_v0026_nomem_stopped。
- 04:45 遮挡：1020 远距跟踪在 70–124 m 漏车（相机 44–64 m 才见），0020/0021/0023 在 110–129 m 正常确认。
  纯几何遮挡（所有静止物都挡）与实测矛盾（锥桶/滑梯不挡雷达），道具高度决定，只能用实测回波。
  感知开关 RELAY_RADAR_OCCLUDERS（默认关）：前雷达 40 m 内静止回波，世界坐标 0.25 m 格，1 s 内 ≥2 次 → 遮挡点；
  经 perception_helper.RELAY_LAST_OCCLUDERS（同进程）给 bridge，Scene.occluders（可选，reframe 同步变换），trace 记录。
- v0028 = v0026 + _visible 中视线被更近遮挡点（±0.2 m）挡住即止。iso_v0028（1020/0020/1021/1029/0021/0012，槽 5/7/4）
  env：雷达 200 + 横向 40 + 静止记忆 20 + 遮挡点。iso_v0026r 停（已出 1020 ok、1029 ok）。
- 05:00 v0028 加 near_cover_m=40（40 m 内相机/激光覆盖，只截断 40 m 外被雷达阴影挡住的车道）；0020 可见 172、0021 178，与实测吻合。重开 iso_v0028（旧的改名 _pre_nearcover）。
- 05:15 v0026 1020 碰撞（iso_report 的 "+5.9 s" 是按类型误配，真实在交接后 ~47 s，对象 4745）：
  4745 在 128 m 静止生成、被 gnome 挡住雷达未见；本车出去后与其僵持 → retreat 倒车中车头左摆 16°，
  4745 起步驶过擦上左前角；之后倒车又撞护栏。起步决策由 v0028 遮挡处理；retreat 外摆是次要缺陷，待处理。
- 05:25 v0026 完成（9）：ok 0012、1029；1020 碰撞（见上）；1021 coll_anchor；其余不超。
  v0028 1020：遮挡点 18，可见 38 m（gnome 挡住），交接即不超 —— 与实测吻合。0012 ok、0020 不超。
  1020 碰撞复查：46.7 s 速度 2.4→5.7、航向 8°/0.2 s 跳变是被撞冲击，不是控制器；倒车时左前角仍入侵 ~0.5 m，
  被起步的 4745 擦上。retreat 受倒车方向盘 ~14° 限制，横移慢（~5 s），已知缺陷，未改。
- iso_v0028b：v0028 全 9 例（槽 0/6/2/1/3），env 同 v0028。
- 05:55 v0028 完成（6）：ok 1029（对向 2.4 s / 28 m）、0012（8.5 s / 26 m，含让行）；不超 0020/0021/1020/1021；0 碰撞。
  v0028b 已出：0012 ok（4.0 s / 29 m），0020/0023/0015 不超。iso_v0028r：1029/1021/1020 ×2（槽 5/7/4）。

## 12/19 06:25 一晚小结（lane_bypass，iso 强制测试，9 个场景）

当前版本：artifacts/runs/iso/library/v0028。运行时 env：
`LEADERBOARD_RADAR_RANGE_M=200 RELAY_RADAR_FAR_LATERAL_M=40 RELAY_STATIC_MEMORY_AGE_S=20 RELAY_RADAR_OCCLUDERS=1`
（都是默认关的开关；primitive_eval 的默认 env 另含 RADAR_FAR=2、NEAR_PROP_M=4 等）。

"确认安全"的含义（v0028）：
1. 看得见的每辆来车：要么在本车拐出前已经过去，要么本车回到本车道时它仍在借道段之外，另留 1 s。
2. 看不见的车：假设一辆 25 m/s 的车停在"对向车道真正被看着的最远处"。这个距离取以下几项的最小值：
   直线 180 m（200 m 雷达，确认需 0.3–0.5 s）；对向车道仍在雷达横向 40 m 带内的距离；
   40 m 以外被雷达实测近处静止回波挡住视线的位置。
3. 飞行起步：车头与车道夹角 ≤ 6°、横偏 ≤ 0.6 m 时才助跑；车道在倒车段内弯曲 > 5° 时不倒车助跑。
4. 静止障碍：已确认的障碍在看不见后保留 20 s（停在障碍旁边时近处看不到）。

v0028 结果（v0028 + v0028b + v0028r，共 18 次，0 碰撞）：
- 成功：1029 3/3（对向车道 2.4 s / 28 m）、0012 2/2（4.0 s / 29 m；遇来车让行时 8.5 s）。
- 不超（判为没有确认安全的条件）：0020/0021（障碍长 11–15 m，需看清 185–200 m）、0023/1015/0015
  （100 km/h 车流或弯道）、1020（gnome 挡住雷达，只看得见 38 m）、1021（每 8 s 一辆，没有足够空当）。
- 对比 v0021：0012 是 11.2 s / 32 m。

今晚试过但放弃的：
- "只偏到够用"的超车线（v0022–v0023）：感知低估蹦床宽度，1029 擦碰 → 改回对向车道中心线。
- 地图限速当来车上限（v0027）：场景交通车不守地图限速（读到 30 km/h，实际 50/100 km/h）→ 不安全，停用。
- 提高超车车速 / 加速度：只省 2–8 m 视距。

已知未解决：
- retreat 倒车退回时左前角仍入侵 ~0.5 m 持续数秒（倒车方向盘 ~14° 限制），对向车起步会擦上（v0026 1020）。
- 遮挡模型对有缝隙的道具（滑梯）偏保守。
- 1021 常见 coll_anchor（交接前回放段被撞），这类结果无效。
- 06:55 v0028r 完成：1029 2/2 ok，1020/1021 各 2 次不超。v0028 累计 1029 4/4、0012 3/3、0 碰撞。iso_v0028g：未用过的 CustomObstacles 0022/1022/0024/1023/0025/1024（槽 5/7/4），看泛化与碰撞。
- 07:25 v0028c 完成：ok 0012、1029，其余不超，0 碰撞。v0028 累计 33 次：1029 5/5、0012 4/4、0 碰撞。iso_v0028g2：10 个未用过的场景（槽 0/6/2/1/3）。
- 08:05 泛化（iso_v0028g/g2）阶段结果：0022/0016 不超；0024/0025/0026/0019 不适用（左侧无可绕障碍或无车道）；
  1023 coll_anchor（交接前回放撞吉他箱，无效）；0017 abort（倒退 7 m 后放弃，未入对向）。
  0018 collision（iso_report 的 "+92 s" 仍是误配）：真实在交接后 1.9 s。primitive 交接即判 boxed_in → ABORT，
  本车 0.5 s 内刹停在本车道（横偏 -0.03 m），福特 4952 从左后方以 14 m/s、相对航向 +14° 并入本车道，撞上静止的本车。
  与超车逻辑无关（未离开本车道）；属于静止被撞。
- 08:30 遮挡过保守：0022/1022/0016/0017 都判可见 38 m，但 0022 雷达在 110–115 m 确认过来车。
  感知新开关 RELAY_RADAR_SEE_THROUGH（默认关，perception_helper._relay_occluder_update）：遮挡格子同方位
  （±0.2 m 张角）更远处出现运动回波 → 该格子视线已证实可穿透，不发布；保留 30 s 且本车移动 ≤ 3 m。
  单元检查：同方位格子被清、异方位不清。iso_v0028st（槽 5/7/4）：1021/1020/0022/1029/0021/0012。
  预期：1020 仍 38 m；0022 ~110 m（仍需 225 m，不超）；1021 原地可见上升，可能改为直接起步。
- 09:10 see-through 结果：1020 仍 38 m（安全）；1021 原地 38 → 70 m（仍需 162 m；1021 车距 ~111 m，本就不可行）；
  0022 交接时来车尚未出现，无证据。0012 ok、0021/0022 不超。
  0015（交接时已在对向车道，100 km/h 车流）：来车停在前方 5 m，本车先站 4 s 再倒退，共 12.3 s 在对向车道。
  v0029 = v0028 + retreat_after_s 4→2、retreat_speed 2.5→3.5、retreat_s 5→3.5（tests 13 passed）。
  iso_v0029：0015/0012/1029/1021 ×2（槽 0/6/2/3，env 含 SEE_THROUGH）。
- 09:28 v0029 0015 r0：对向车道 12.3 → 8.3 s（2.6 s 起倒、3.4 m/s），无碰撞；end running_at_end（倒回本车道后 40 s 内没有可超空当）。

## 12/19 10:00 早上小结（接 06:25 小结）
- 当前推荐：library v0029（= v0028 + 更快退回：对方停下后 2 s 起倒、3.5 m/s）。
  env：`LEADERBOARD_RADAR_RANGE_M=200 RELAY_RADAR_FAR_LATERAL_M=40 RELAY_STATIC_MEMORY_AGE_S=20 RELAY_RADAR_OCCLUDERS=1 RELAY_RADAR_SEE_THROUGH=1`
- v0028 系列共 ~50 次（9 个原场景 ×多轮 + 16 个未用过场景）：凡进入对向车道的都无碰撞。
  唯一碰撞 0018：primitive 交接即放弃、本车停在本车道内被并线车撞（与超车逻辑无关）。
- v0029：0015（交接时已在对向车道）对向暴露 12.3 → 8.3 s ×2；1029 2.6 s、0012 4.0 s ×2 不变；0 碰撞。
- 新场景里大多数不适用（交接时无需绕行）或因障碍过长（需看清 200–280 m）不超；没有新的成功超车样本。
- see-through 开关：1020 仍判遮挡（安全）；1021 原地 38 → 70 m，但车距 ~111 m 本就不可行。
- 10:05 iso_v0029 完成 8 次：0012 2/2、1029 2/2（2.6 s）、0015 ×2 退回 8.3 s、1021 不超；0 碰撞。
- 10:15 v0029 1029 r1 险情：t=19 s 起跑时对向车在 132 m、19 m/s，随后加速到 24–27 m/s；本车出去 10.7 m 后
  meet_stop，对方刹停在 5 m 处 → 倒退 → 34 s 再次起跑成功。对向共 11.7 s（两段）。根因：看得见的车按当前车速外推。
  v0030 = v0029 + 看得见的来车在"回到本车道前是否仍在借道段外"一项按 max(实测, 幻影车速) 计（tests 14 passed）。
  iso_v0030a：1029/0012 ×3（槽 0/6/2/1）；iso_v0030b：0015/1021/1020/0020/0021/0023/1015（槽 3/5/7/4）。
- 10:55 v0030 1029 两次都仍在对向停车（9.5 s / 12.2 s）。telemetry final_agents：4741 在 t=20.1 s、100 m 才首次出现，
  155→120 m 期间（t 17.7–19.5）无检测。今晚 20 辆从 ≥150 m 驶来的快车：首次确认距离中位 114 m，25% < 69 m。
  => 雷达对快车的有效距离 ~110 m，不是 180 m（1500 点/秒 → 75 点/帧，150 m 处一辆车只占 ~0.7°）。
  新开关 LEADERBOARD_RADAR_PPS（默认关，fail2drive agent_wrapper）。iso_pps6k（槽 0/2）、iso_pps15k（槽 1/3）：
  1029/0012，库 v0030，看首次确认距离能否到 ~180 m。若不能，phantom_range 必须降到实测可靠距离。
- 11:10 雷达点数是根因：1029 来车首次确认距离 1500 点/秒 → 109–123 m（4741 漏到 36 m）；
  6000 → 186–201 m（GT 出现后 ~2 s 即确认）；15000 → 188–201 m。采用 LEADERBOARD_RADAR_PPS=6000。
  可视化：claude.ai artifact cdd85f2d-cace-426a-957b-8cfc2d520b8b（页面在 artifacts/review/iso_overnight/）。
- 11:20 v0031 = v0030 + phantom_range_m 180 → 230。env 加 LEADERBOARD_RADAR_RANGE_M=250、LEADERBOARD_RADAR_PPS=8000。
  目标：0020/0021（需看清 185–200 m）能否在确认安全下超；0023/1015 看需要多少；1029/0012 回归；1020/1021 安全。
  iso_v0031：8 场景 ×1（槽 0/6/2/3/5/7/4）。
- 11:30 pps6k/15k 下 1029 timeout（150 s 内一次没出去）：雷达能在 ~200 m 看到每辆刚生成的车（多数 3–8 m/s），
  v0030 规则把它们按全速计 → 永远没有空当。之前 1029 的"成功"部分依赖下一辆车没被看到。0012 仍 ok（4.0 s）。
  1029 车流加速度：p95 4.4、p99 6.0 m/s2。v0032 = v0031 + 看得见的来车按 6 m/s2 加速到 max(25, 最快) 计（tests 15 passed）。
  v0031 停掉（未出结果，移到 *_stopped）。iso_v0032：8 场景 ×1，8 槽，env：250 m / 8000 点。
- 11:58 iso_v0032（8000 点）：0012 ok 4.0 s；0020/0023/1015/1020 不超。0020/0023 visible 38 m：8000 点下锥桶 1 s 内轻易 ≥2 次命中
  → 变成遮挡格子；但雷达在车辆生成处（0020 116 m、0023 118–129 m）即确认，说明锥桶不挡。1020 在 8000 点下仍挡（车到 62 m 才由相机看到）。
  感知：遮挡格子门槛 2 次/s 按 LEADERBOARD_RADAR_PPS/1500 放大（8000 → 11），恢复 1500 点下已验证的判定。
  另：0020/0023 的车在 116–129 m 处"凭空生成"（用户说的生成车），交接时即 plan>40 s → 直接放弃，之后不再重判。
  iso_v0032o：0020/0021/0023/1020/1015（槽 0/6/1/3/5）。
- 12:15 v0032 1029 timeout 分析：车头时距 ~7.6 s；飞行起步 need 6.8 s + 1 s 余量 = 7.8 s。下一辆车刚生成（~200 m、~6 m/s）时
  按 6 m/s2 推算 7.8 s 可走 ~178 m，实走 114 m。在"确认安全"标准下 1029 很可能本就没有可确认的空当。
  车流加速度包络（1 s 窗口、8 次运行、按速度分档最大值）：<8 m/s 6.4，8–12 4.9，12–16 3.9，16–20 2.7，20–24 2.3，24–28 1.9。
  v0033 = v0032 + 按速度的加速度上限 min(6.8, 8.4-0.24v)、≥2.2（每档都覆盖实测最大），tests 15 passed。
  1029 刚生成车 7.8 s 走 168 m（仍挡）；0021 巡航 13.9 → 25 计 6 s 走 135 m。
- 12:20 新门槛下（v0032o）：0020 可见 206 m（原地需 204）、0021 196（需 200）、1020 仍 38（安全）、0023 仍 38。iso_v0033：0020/0021/1029（槽 2/7/4）。
- 12:25 v0032o：0020 visible 206 ≥ 204 但仍不超。GT 核算：0020/0021 车头时距 ~7 s、13.9 m/s，相邻车相距 ~97 m；前车过起步点时
  后车距借道段末端（38 m）59 m → 4.2 s 到达；本车原地起步在对向车道 ~4.2 s + 1 s 余量 = 5.2 s。即使完全知情也没有空当 → 不超是对的。
  1029：时距 7.6 s，后车按 v0033 包络 ~6.0 s 到借道段末端；本车飞行起步在对向 ~4.6 s + 1 s = 5.6 s → 时机准则可行，看 iso_v0033。
- 12:45 v0033 1029 ok：对向 3.6 s 一段，无 meet_stop/launch_abort，出去期间最近来车 82.7 m —— 第一次"确认安全"下的 1029 超车。
  0020 不超（符合核算）。iso_v0033a：1029/0012 ×3（槽 0/6/1/3）；iso_v0033b：0015/1021/1020/0023/1015（槽 5/7/4）。
- 12:50 iso_v0033b 首发误用 32000（与 v0033 的 0021 冲突），已停并移到 *_portclash，改槽 2/5/4 重跑；v0033 0021 若无效需补跑。
- 13:05 0023：27.8 m/s 车流、每 ~7 s 在 118–129 m 生成；前车过后 ~2 s 下一辆就生成。即使视距 230 m，按生成车实际轨迹只富余 ~0.6 s，不算确认安全；交接时 see-through 证据不足仍 38 m。暂不处理。v0033b 0015 running_at_end（退回后无空当）。
- 13:25 v0033a：1029 r0 ok 2.6 s（无 meet_stop，出去时最近来车 72.4 m）、r1 timeout（150 s 内没确认到空当，未出去）；0012 r0/r1 ok 4.0 s。v0033b：0015 退回、0023/1015/1020 不超。0 碰撞。
- 13:45 v0033 汇总（v0033/a/b，14 次）：1029 2/4 ok（3.6 s、2.6 s，出去时最近来车 82.7/72.4 m，无 meet_stop），2 次 150 s 内未确认空当未出；
  0012 3/3 ok 4.0 s；0015 退回；0020/0021/0023/1015/1020/1021 不超。0 碰撞、0 险情。
  iso_v0033c：1029 ×4（槽 0/6/1/3）；iso_v0033g：未用过的 0022/1022/0016/0017/1025/1016/0018（槽 2/5/7/4）。
- 14:15 iso_v0033c：1029 1/4 ok（2.6 s），3 次 150 s 内未确认空当（未出去）。v0033 累计 1029 3/8 ok、0 险情。
  实验 v0034 = v0033 + gap_margin_s 1.0 → 0.5（在包络最坏预测之上再留 0.5 s）。iso_v0034：1029 ×4（槽 0/6/1/3），看成功率与出去时最近来车距离。
- 14:25 iso_v0033g（新场景）：0016 coll_anchor（交接前 -14.2 s 已撞，无效）、0017 abort（倒退 7.5 m 后放弃）、0018 不超。0 由超车引起的碰撞。
- 14:45 iso_v0034（margin 0.5）：1029 2/4 ok（2.8/2.6 s，出去时最近来车 62/108 m），2 timeout。
- 15:00 1029 timeout 根因（v0034 r0 逐帧）：150 s 里起跑 9 次、全部在 run-up 中 launch_lost/swing_stop。每次起跑约 1 s 后下一辆车在 ~205 m
  以 ~4 m/s 生成，按 1 s 加速度上限持续 7 s 推算 ~150 m（实际 123 m）→ 判丢；且车刚动（1 m/s）时 _borrow_w 的 need/s_hi 跳变
  6.7→7.2 s、51→60 m（_swing_distance 2 m 量化）。
  实测可达距离表（375 份 GT、去掉脚本移动/碰撞）：4–6 m/s 起 7 s 最远 125 m。v0035 = 表 + 速度 +1.5 m/s + 10% → 与 v0033 几乎一样，无收益（未跑）。
  v0036 = v0033 + launch_lost 按来车当前速度判（run-up 在本车道、可随时刹停；真正切出仍由 swing_go 按包络 + 幻影车判）。tests 16 passed。
  iso_v0036：1029/0012 ×2（槽 0/6/1/3）。
- 15:25 iso_v0036：1029 2/2 ok（3.0/2.8 s，最近来车 59/92 m），0012 2/2 ok 4.0 s。0 碰撞。但 1029 等了 77 s / 141 s 才出去。
  r1 逐帧：run-up 在 1 m/s 时又因前车"刚好过去"判定翻转而放弃（t_in 随 _swing_distance 2 m 量化跳 0.6 s；另一次是同一辆车 rf_48→bd_1 换源）。
  v0037 = v0036 + _swing_distance 0.25 m 细化 + run-up 中前车"已过"留 0.6 s 宽限（swing_go 仍无宽限）。同一时刻重放：launch_lost 不再翻转。tests 16 passed。
  iso_v0037：1029 ×4（槽 0/6/1/3）；iso_v0037s：0012/0020/0021 安全复查（槽 2/7/4）。
- 16:00 iso_v0037：1029 3/4 ok（2.5 s ×3，出去时最近来车 77–81 m），1 timeout；但都在 +128–134 s 才出去。0012 ok 4.0 s；0020 不超。
  r1 30 s 无起跑：room 28.5 m，下一辆车刚生成 ~188 m、8 m/s，包络 7.8 s 走 166 m（实际 ~128）→ 堵。1029 常两车成对来。
  本车侧已近物理极限：accel 由 Limits/System 0 固定 3.5；speed 12→15 只省 0.15 s；entry_s 无影响。
  结论：1029 剩下的等待来自"最坏加速度"假设，进一步缩短需放松安全标准（例如按每辆车实测加速度预测），未做。

## 12/21 版本清理
- 保留 library/v0000（基线）与 iso/library 的 v0020（原地起步 + 幻影车，无助跑）、v0021（加助跑）、v0028（12/19 夜间小结版，视线遮挡）、v0033（按速度的加速度包络）、v0037（当前）。
- 其余 32 个 iso 版本（v0001–v0019、v0022–v0027、v0029–v0032、v0034–v0036）及对应 tests 已删除，备份在 artifacts/runs/iso/deleted_versions_1221.tar.gz。评测结果目录 artifacts/handover/iso_v*、artifacts/carla/iso_v* 未动。
- 12/21 同时删除了上述 32 个版本的评测结果目录（handover/carla 下 iso_v0003…iso_v0036 共 76 项，约 14 GB），以及作废运行 iso_v0033b_portclash、iso_v0000_reroll_discarded、iso_v0028_pre_nearcover。保留 iso_v0000*、v0020、v0021、v0028*、v0033*、v0037* 的结果。可视化页面的视频已拷在 review/iso_overnight/clips，不受影响。
