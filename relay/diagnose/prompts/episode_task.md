Diagnose episode {episode} ({eid}) of evaluation {eval_id}: library {library} in CARLA.

Run directory: {run}
Library source: library/{library}/   (bridge: relay/library/bridge.py)
Write your images to: {frames_dir}

Evidence commands (run them exactly with this prefix; other shell commands are not available):
  {python} -m relay.diagnose.evidence summary --run {run} --episode {eid} --out {frames_dir}/summary.md
     (then Read {frames_dir}/summary.md, in parts if it is long)
  {python} -m relay.diagnose.evidence frames --run {run} --episode {eid} --start <sim_s> --end <sim_s> --step <s> --cols <2|3> --out {frames_dir}

{example}

JSON schema for the final ```json block:
{{
  "episode": "{episode}",
  "outcome": {{"status": str, "DS": float, "RC": float, "completed": bool}},
  "scene": str,                         // 1-3 sentences: road, blockage, traffic, anything special
  "events": [{{
    "id": "e1",
    "t_start": float, "t_end": float,   // sim seconds
    "type": "collision" | "near_miss" | "stranded" | "never_committed" | "stall" | "offroad" | "cost",
    "contact": true | false | null,     // physical contact (null = uncertain)
    "contact_with": str | null,         // e.g. "oncoming vehicle (lincoln)", "arrow-board trailer"
    "recorded_by_leaderboard": true | false,
    "mode": str,                        // "normal" (System 1) | "recovery:<primitive>" | "waiting" | "harness override"
    "primitive": str | null,            // library primitive involved, without side (e.g. "lane_bypass")
    "commit_t": float | null,           // sim time of the commit this event belongs to
    "relay_args": object | null,
    "what_happened": str,               // mechanism, 1-3 sentences
    "attribution_primary": str,         // e.g. "primitive plan", "bridge: open-loop hold", "harness gate", "System 1"
    "attribution_contributing": [str],
    "layer": ["L" | "B" | "H", ...],    // primary first
    "should_do": str,                   // the concrete right behaviour
    "library_can_express": "yes" | "partly" | "no",
    "library_change": "set_constant" | "rewrite_guard" | "rewrite_step" | "add_primitive" | "adjust_ranges" | "none",
    "symptom": str,                     // short snake_case label of the mechanism, e.g. "return_inside_obstruction_extent"
    "evidence": [str],                  // "sim 24.45 s", "log 2686", "frames/xxx.png", "library/v0000/lane_bypass.py:88"
    "confidence": "high" | "medium" | "low"
  }}],
  "regression_notes": str | null        // for completed episodes: what must not break
}}
