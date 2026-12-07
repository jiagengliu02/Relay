# Relay

[中文](README.md)

Evolution-time code for DriveRSI. It repairs the recovery-primitive library used by the driving executor (AgenticDriving). The inference-time code lives in `/data/jiageng/AgenticDriving-main`; this repo reads it and never modifies it.

## What it does

At inference time, System 2 picks a recovery maneuver (creep, lane_bypass, …) from a **primitive library**, and System 0 executes it. Between runs, Relay improves that library:

1. **Evaluate and find failures.** Evaluate the current library in CARLA (`relay.paths.EVAL_RUN`, default E0000: v0000 on the hard-10 batch), then diagnose each episode: scene → what should have been done → failure events (attributed to library / bridge / harness) → clusters.
2. **Investigate.** For each failure, the coding model proposes changes. Each change comes with a testable prediction. A ranker orders the candidates, and at most B are tried per failure.
3. **Rehearse.** The change is applied to a scratch copy of the library and its argument ranges are re-fitted. The current and changed libraries are then compared on the same seeds.
4. **Install.** The scratch copy becomes the next library version only if the prediction holds, the target improves, other scenes do not get worse and cost does not rise.
5. **Log and refit.** Every trial goes into the ledger. After each round, the repairer is refit from the ledger: the ranker, the range policy and the diagnostic plays.

Two things evolve: the **library** gets fewer failures, and the **repairer** gets better at fixing them.

## Key ideas

- **A primitive is a graph.** Each primitive is one `.py` file. Its steps are Python functions, joined by edges that carry guard conditions. `PARAMS` are internal constants. `ARGS` are chosen by System 2 at run time, each within an allowed range. Side (left/right) is an argument, not a separate primitive.
- **Possible changes.** A change can set a constant, rewrite a guard, rewrite a step, add a primitive, or adjust argument ranges only.
- **Proxy simulator.** All evolution-time decisions use a CARLA-calibrated vehicle model plus a port of System 0. Primitives read only the **perceived scene**. The **true scene** is used only to decide whether the car hit something.
- **CARLA** is used only for confirmation and for the paper's numbers. The `bridge` makes AgenticDriving use this library's primitives.
- **Ledger.** Each trial is recorded as (failure, evidence at the time, chosen change, outcome). The choice is written before the trial runs, so it cannot be rewritten afterwards.

## Code layout

```
Relay/
├── library/v0000/          initial library, one file per primitive
│   ├── creep.py  creep_back.py  lane_bypass.py  lane_change.py  swerve.py
│   └── back.py   back_bypass.py three_point.py  brake.py        wait.py
├── relay/
│   ├── library/            the primitives themselves
│   │   ├── spec.py           primitive, argument and edge definitions
│   │   ├── execute.py        unroll a primitive's graph into a planned trajectory
│   │   ├── rollout.py        motion operations (drive / stop / follow / merge / shift)
│   │   ├── scene.py          scene and queries (free distance, lane obstruction, side room)
│   │   ├── store.py          library versions: scratch, install, revert
│   │   └── bridge.py         inference side: replaces AgenticDriving's plan-generation function
│   ├── sim/                "what would this library do in this scene"
│   │   ├── layout.py  outcomes.py         run directory layout (legacy / v2); route outcomes
│   │   ├── trace.py  segments.py         read evaluation logs; was the plan wrong or did tracking fail
│   │   ├── vehicle.py  calibrate.py      vehicle model, fitted to the evaluation's CARLA logs (completed routes fit, failed routes test)
│   │   ├── system0.py                    port of the System 0 controller
│   │   ├── scenes.py  cases.py  synthetic.py       rebuild scenes; a case = one replayable maneuver
│   │   ├── proxy_env.py                  one closed-loop rollout (plan → control → vehicle → guards)
│   │   ├── runner.py                     parallel batches, paired seeds, scoring
│   │   └── carla_runner.py               CARLA confirmation (prepare / launch / judge)
│   ├── structure/          structure evolution
│   │   ├── cluster.py        collect and group failures
│   │   ├── tools_q.py  probe.py   diagnostic tools
│   │   ├── candidate.py  edits.py candidate changes; applying them with safety checks
│   │   ├── proposer.py  claude.py propose changes: fixed menu (no model) / coding model
│   │   └── ranker.py         candidate ranker
│   ├── range/              range evolution: environment, policy network, PPO
│   ├── rehearsal/          paired rehearsal, install rule, partial-repair check
│   ├── ledger/             the ledger
│   ├── repairer/           repairer = plays + ranker + range policy; refit
│   ├── loop/               round.py one round; investigate.py one failure
│   ├── eval/               restored comparison, child experiment, baselines
├── tools/                  command-line entry points
│   ├── evolve.py  evaluate.py  confirm_carla.py
│   └── plot_library.py  replay_failures.py
├── tests/                  pytest
└── artifacts/              run outputs (not in git)
```

## Running

```bash
# tests
/data/jiageng/envs/fail2drive/bin/python -m pytest -q tests -p no:cacheprovider

# data source: one CARLA evaluation run (relay/paths.py: EVAL_RUN / EVAL_ID / HARNESS_CONFIG; override with
# RELAY_EVAL_RUN / RELAY_EVAL_ID). One-time setup: calibrate the proxy vehicle on its logs
python -m relay.sim.calibrate

# diagnose the evaluation (step 2: failures and clusters)
python tools/diagnose.py --run artifacts/carla/<run> --eval-id E0000 --library v0000

# evolve (outputs in artifacts/runs/<name>/: library versions, ledger, repairers)
python tools/evolve.py --name demo --rounds 2 --proposer grid

# evaluate
python tools/evaluate.py restored --name demo
python tools/evaluate.py child    --name demo

# CARLA confirmation: prepare only writes files; launch requires --yes
python tools/confirm_carla.py prepare --name demo
```

`--proposer claude` needs the `anthropic` SDK and an API key. CARLA confirmation needs GPUs, CARLA and an API key.

## Status

- **Working:** CARLA evaluation E0000 of v0000 (10 hard episodes, SparseDriveV2 + Opus 5.5 medium); Opus diagnosis and clustering of E0000; proxy calibration on E0000; all tests pass (one known xfail: proxy TTC differs from the harness at 0024 frame 225).
- **Not yet run:** evolution rounds on the E0000 cases; CARLA confirmation of v0001.
- **Known issue:** the harness executes library plans open-loop, so primitive guards and interrupt edges are never re-evaluated in CARLA while the proxy does re-evaluate them; proxy rehearsal is optimistic.
- **Not yet run:** real coding-model calls and any CARLA run. The bridge has only been checked on hand-built inputs.
- **Known issues:**
  - Most installed repairs only narrow argument ranges.
  - The range policy has collapsed to stopping almost immediately.
  - Steps and edges cannot yet be added to or removed from an existing primitive's graph.
