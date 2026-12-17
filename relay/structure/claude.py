"""The proposer M as a Claude model working through the tools Q.

One investigation step is a tool-use conversation.  The model is given the
failure trace, the source of the primitive, the plays that matched and what
their queries found; it may call any tool of Q and read any primitive; it ends
by calling ``propose`` with candidates.  Each candidate is checked against the
library before it is accepted, and what does not apply is sent back with the
reason so the model can correct it.

Every response is cached on disk under a key made of the complete request, so a
re-run of the same investigation replays the same model output: M stays fixed
in the sense the experiments need, and a comparison of two repairers can be
repeated without paying for the model again.  Server-side fallback to another
model is off by default for the same reason (a response served by a different
model would no longer be M); the model that served each response is stored
with it.

Uses the official ``anthropic`` SDK (``pip install anthropic``); credentials are
resolved by the SDK (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from relay.ledger.record import Record, digest
from relay.library import rollout as rollout_mod
from relay.library import scene as scene_mod
from relay.library import spec as spec_mod
from relay.paths import ARTIFACTS
from relay.repairer.plays import Play, PlayBook, PlayError, confirmed
from relay.structure import edits, tools_q
from relay.structure.candidate import OPERATIONS, Candidate, Prediction
from relay.structure.probe import Probe
from relay.structure.proposer import Proposal, ProposerError, Request


@dataclass(frozen=True)
class ClaudeConfig:
    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000
    max_turns: int = 24                      # model turns per investigation step
    fallbacks: Optional[str] = None          # e.g. "default"; off keeps M one fixed model
    cache: Optional[Path] = None             # default: artifacts/cache/proposer


# --------------------------------------------------------------------------- the fixed part of the prompt
def _api(cls, skip: Sequence[str] = ()) -> str:
    lines = []
    for name, member in inspect.getmembers(cls):
        if name.startswith("_") or name in skip:
            continue
        if inspect.isfunction(member):
            doc = (inspect.getdoc(member) or "").split("\n\n")[0].replace("\n", " ")
            lines.append(f"  {name}{inspect.signature(member)}\n      {doc}")
        elif isinstance(member, property):
            lines.append(f"  {name}  (property)")
    return "\n".join(lines)


def system_prompt() -> str:
    """Stable across requests (it is the cached prefix): the task, the primitive format, the edit formats."""
    return "\n\n".join([
        "You repair the recovery primitives of an autonomous vehicle. The vehicle's driving policy, its "
        "language-model planner and its controller are frozen; the only thing that can change is the library of "
        "primitives the planner invokes. A primitive failed in simulation. Your job is to find out why, using "
        "the diagnostic tools, and to write candidate changes to the library. Each candidate will be rehearsed "
        "in simulation against the current library on the failed scene and on scenes the library already "
        "handles, and installed only if it fixes the failure without breaking those.",

        "Two kinds of failure reach you. A COLLISION (or leaving the road): the primitive drove into something, "
        "and the repair must make it stop doing so. A STUCK failure (symptom `declined/...`): the CARLA route "
        "ended with the vehicle standing behind a blockage, and this scene is a moment where, by the ground "
        "truth, the primitive could have got it past; here declining (abort, not applicable, every profile "
        "rejected by the onboard verifier) is the failure, and the repair must make the primitive go when it "
        "safely can, without making it go where there is nothing to pass or no gap. The brief says which kind "
        "you have and what the CARLA log showed at that moment.",

        "The tools return ground-truth simulator state (objects the vehicle had not perceived, exact "
        "clearances, the driven pose at every tick). You may use it to understand the failure. The code you "
        "write may not: a guard or a step sees only the rollout state `ro`, the onboard scene `scene`, the "
        "arguments `a` and the constants `p`.",

        "# How a primitive is written\n" + (spec_mod.__doc__ or "").strip(),
        "# Motion verbs and measurements of `ro` (relay.library.rollout.Rollout)\n"
        "Frame: x to the right, y forward, heading from +y toward +x. Plans are sampled every 0.05 s.\n"
        + _api(rollout_mod.Rollout, skip=("restore", "fork")) + "\n  fork()\n      A copy to look ahead with, "
        "without adding motion to the plan.",
        "# The onboard scene (relay.library.scene.Scene; lanes are Lane, objects are Obj)\n"
        + _api(scene_mod.Scene) + "\n  fields: ego (speed_mps, limits), route_lane, left, right, objects, t\n"
        "  Lane: center (a path with project(xy) -> (station, offset right), point(s), heading(s), length), "
        "width_m, flow (same | opposing | unknown), drivable\n"
        "  Obj: id, kind, x, y, heading, length_m, width_m, vx, vy, speed, static, corners()",

        "# Candidates\n" + (edits.__doc__ or "").split("Model-written code is checked")[0].strip() + "\n\n"
        "Every candidate except a range-only one carries a prediction: one quantity, read on the rehearsal "
        "traces of the failed scene, that will move in a stated direction if your diagnosis is right. A "
        "candidate whose prediction fails is not installed even if the failure goes away, so predict the "
        "mechanism, not the outcome. Different candidates should commit to different causes or different "
        "remedies; do not submit variations of one idea.\n\n"
        "A candidate is one small change: one parameter set, one guard, one step, or one new primitive. "
        "Prefer the smallest change that removes the cause you found. Do not weaken a primitive into "
        "refusing scenes it handles today: the regression scenes will show it.",

        "# Quantities a prediction (and the `measure` tool) can name\n"
        + (tools_q.__doc__ or "").split("Quantities")[1].strip(),

        "# Working method\n"
        "Read the trace summary and the source first. Follow the plays you are given when they apply: they "
        "record what earlier investigations learned about when a query is worth asking and what its answer "
        "means. Ask the tools only for what would change your mind. When you know the cause, call `propose` "
        "once with all candidates, ordered by how likely you think each is to be installed. If `propose` "
        "returns errors for some candidates, fix those and call it again with the corrected ones only.",
    ])


def _tool(name: str, description: str, properties: Mapping[str, Any], required: Sequence[str] = ()) -> Dict[str, Any]:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": dict(properties), "required": list(required),
                             "additionalProperties": False}}


_CANDIDATE = {
    "type": "object",
    "properties": {
        "primitive": {"type": "string", "description": "primitive the change applies to (a new name for 'new')"},
        "operation": {"type": "string", "enum": list(OPERATIONS)},
        "step": {"type": "string", "description": "the guard or step function rewritten ('' otherwise)"},
        "change": {"type": "object", "description": "operation-specific payload, as described under Candidates"},
        "prediction": {
            "type": "object",
            "description": "omit for a range-only candidate",
            "properties": {
                "quantity": {"type": "string", "enum": list(tools_q.QUANTITIES)},
                "direction": {"type": "string", "enum": ["decrease", "increase"]},
                "where": {"type": "string", "description": "'' for the whole maneuver, or a step name"},
                "by": {"type": "number", "description": "least size of the change (0 = any change in that direction)"},
                "statement": {"type": "string"},
            },
            "required": ["quantity", "direction"],
        },
        "rationale": {"type": "string", "description": "the cause this candidate commits to, in one sentence"},
    },
    "required": ["primitive", "operation", "change", "rationale"],
}


def tool_list() -> List[Dict[str, Any]]:
    """Q, plus reading library source, plus the final ``propose``.  Deterministic order (it is cached)."""
    out = []
    for name in sorted(tools_q.SCHEMAS):
        description, args = tools_q.SCHEMAS[name]
        out.append(_tool(name, description, {k: {"type": t, "description": d} for k, (t, d) in args.items()},
                         [k for k in args if k in ("quantity",)]))
    out.append(_tool("read_primitive", "Source file of a primitive in the library under repair.",
                     {"name": {"type": "string"}}, ["name"]))
    out.append(_tool("list_primitives", "Names and one-line descriptions of the primitives in the library.", {}))
    out.append(_tool("propose", "Submit the candidates. Call this once, when the diagnosis is done.",
                     {"diagnosis": {"type": "string", "description": "what went wrong and how you know"},
                      "candidates": {"type": "array", "items": _CANDIDATE}}, ["diagnosis", "candidates"]))
    return out


def _candidate(data: Mapping[str, Any], parent: str) -> Candidate:
    pred = data.get("prediction")
    prediction = None
    if pred:
        prediction = Prediction(str(pred["quantity"]), str(pred["direction"]), str(pred.get("where", "")),
                                float(pred.get("by", 0.0) or 0.0), str(pred.get("statement", "")))
    return Candidate(str(data["primitive"]), str(data["operation"]), parent, str(data.get("step", "") or ""),
                     dict(data.get("change") or {}), prediction, str(data.get("rationale", "")))


# --------------------------------------------------------------------------- the proposer
class ClaudeProposer:
    name = "claude"

    def __init__(self, config: ClaudeConfig = ClaudeConfig(), client: Any = None) -> None:
        self.cfg = config
        self._client = client
        self.cache = Path(config.cache or ARTIFACTS / "cache" / "proposer")
        self.usage: Dict[str, int] = {"requests": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0,
                                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.name = f"claude:{config.model}"

    # -- one model call, cached --------------------------------------------------------
    def _create(self, system: str, tools: List[Dict[str, Any]], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        cfg = self.cfg
        key = digest({"model": cfg.model, "effort": cfg.effort, "max_tokens": cfg.max_tokens,
                      "fallbacks": cfg.fallbacks, "system": system, "tools": tools, "messages": messages})
        file = self.cache / f"{key}.json"
        if file.exists():
            self.usage["cached"] += 1
            return json.loads(file.read_text())
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ProposerError("the Claude proposer needs the anthropic SDK: pip install anthropic") from exc
            self._client = anthropic.Anthropic()
        kwargs: Dict[str, Any] = dict(
            model=cfg.model, max_tokens=cfg.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=tools, messages=messages, thinking={"type": "adaptive"},
            output_config={"effort": cfg.effort})
        try:
            if cfg.fallbacks:
                response = self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks=cfg.fallbacks, **kwargs)
            else:
                response = self._client.messages.create(**kwargs)
        except Exception as exc:                    # the SDK has already retried what can be retried
            name = type(exc).__name__
            status = getattr(exc, "status_code", None)
            raise ProposerError(f"model request failed: {name}" + (f" (HTTP {status})" if status else "")) from exc
        data = response.to_dict()
        usage = data.get("usage") or {}
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.usage[k] += int(usage.get(k) or 0)
        self.cache.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))
        return data

    def _loop(self, system: str, tools: List[Dict[str, Any]], first: str,
              handle: Callable[[str, Mapping[str, Any]], Tuple[str, bool, bool]], final_tool: str) -> None:
        """Run the conversation until ``handle`` reports the final tool was accepted.

        ``handle(name, input) -> (result text, is_error, done)``.
        """
        messages: List[Dict[str, Any]] = [{"role": "user", "content": first}]
        nudged = False
        for _ in range(self.cfg.max_turns):
            response = self._create(system, tools, messages)
            reason = response.get("stop_reason")
            if reason == "refusal":
                raise ProposerError("the model declined the request")
            content = response.get("content") or []
            messages.append({"role": "assistant", "content": content})      # thinking blocks go back unchanged
            calls = [b for b in content if b.get("type") == "tool_use"]
            if reason == "max_tokens" and not calls:
                raise ProposerError("the model ran out of output tokens before proposing")
            if not calls:
                if nudged:
                    raise ProposerError(f"the model ended without calling {final_tool}")
                nudged = True
                messages.append({"role": "user", "content": f"Finish by calling the {final_tool} tool."})
                continue
            results, done = [], False
            for call in calls:                       # all results of one turn go back in one message
                try:
                    text, is_error, finished = handle(call["name"], call.get("input") or {})
                except Exception as exc:
                    text, is_error, finished = f"{type(exc).__name__}: {exc}", True, False
                done = done or finished
                block = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            if done:
                return
            messages.append({"role": "user", "content": results})
        raise ProposerError(f"no accepted {final_tool} within {self.cfg.max_turns} turns")

    # -- propose -----------------------------------------------------------------------
    def propose(self, request: Request) -> Proposal:
        from relay.library.store import load_library

        probe, proposal = request.probe, Proposal()
        library = load_library(request.library)

        def handle(name: str, args: Mapping[str, Any]) -> Tuple[str, bool, bool]:
            if name == "propose":
                proposal.diagnosis = str(args.get("diagnosis", ""))
                errors = []
                for i, raw in enumerate(args.get("candidates") or []):
                    try:
                        cand = _candidate(raw, request.parent)
                    except (KeyError, TypeError, ValueError) as exc:
                        errors.append(f"candidate {i}: {exc}")
                        continue
                    why = edits.check(cand, request.library)
                    if why is not None:
                        errors.append(f"candidate {i} ({edits.describe(cand)}): {why}")
                        proposal.dropped.append((edits.describe(cand), why))
                    elif edits.to_json(cand) not in {edits.to_json(c) for c in proposal.candidates}:
                        proposal.candidates.append(cand)
                if errors:
                    return ("These candidates were not accepted:\n" + "\n".join(errors)
                            + "\nCorrect them and call propose again with the corrected ones only."), True, False
                if not proposal.candidates:
                    return "No candidate was given. Call propose with at least one.", True, False
                return "accepted", False, True
            if name == "read_primitive":
                return probe.source(str(args["name"])), False, False
            if name == "list_primitives":
                return "\n".join(f"{n}: {p.doc}" for n, p in sorted(library.primitives.items())), False, False
            return json.dumps(probe.call(name, **dict(args))), False, False

        try:
            self._loop(system_prompt(), tool_list(), self._brief(request), handle, "propose")
        except ProposerError:
            if not proposal.candidates:
                raise
        proposal.candidates = proposal.candidates[:max(request.n, 1)]
        return proposal

    def _brief(self, request: Request) -> str:
        f, probe = request.failure, request.probe
        item = probe.trace_item().data
        parts = [f"# Failure\nprimitive: {f.primitive}\nsymptom: {f.symptom}\ncase: {f.id}"]
        if request.situation:
            parts.append(request.situation)
        parts += [
                 f"# Trace ({item['label']})\n" + json.dumps(item["summary"], indent=1)
                 + "\nsteps:\n" + json.dumps(item["steps"]["passes"])]
        if f.primitive:
            parts.append(f"# Source of {f.primitive} (library {request.parent})\n```python\n"
                         + probe.source(f.primitive) + "```")
        if request.findings:
            lines = []
            for finding in request.findings:
                verdict = {True: "SUPPORTED on this trace", False: "contradicted on this trace",
                           None: "could not be evaluated on this trace"}[finding.supported]
                lines.append(finding.play.text() + f"\n  -> {verdict}")
            parts.append("# Plays that match this failure\n" + "\n".join(lines))
        earlier = [i for i in request.evidence.items if i.kind == "trial"]
        if earlier:
            rows = [f"- {i.data.get('describe', i.ref)} -> {i.data.get('kind')}"
                    + (f" (prediction {'held' if i.data.get('prediction_held') else 'failed'})"
                       if i.data.get("prediction_held") is not None else "")
                    + (f"; kept on the working copy (partial repair)" if i.data.get("partial") else "")
                    + (f"; {i.data.get('metrics')}" if i.data.get("metrics") else "") for i in earlier]
            parts.append("# Trials already run in this investigation\n" + "\n".join(rows))
        if request.excluded:
            parts.append("# Causes already refuted (do not propose them again)\n"
                         + "\n".join(f"- {c}" for c in request.excluded))
        if request.context:
            parts.append(request.context)
        parts.append(f"Write up to {request.n} candidates against library version {request.parent}.")
        return "\n\n".join(parts)

    # -- plays -------------------------------------------------------------------------
    def draft_plays(self, records: Sequence[Record], plays: PlayBook,
                    probe_of: Callable[[Record], Optional[Probe]]) -> List[Play]:
        if not records:
            return []
        rows = []
        for r in records:
            c = r.trial.candidate
            rows.append({"trial": r.trial_id, "primitive": r.failure.primitive, "symptom": r.failure.symptom,
                         "candidate": edits.describe(c), "operation": c.operation, "step": c.step,
                         "rationale": c.rationale, "outcome": r.outcome.kind if r.outcome else None,
                         "diagnosis_confirmed": confirmed(r)})
        play_schema = {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "short identifier; reuse an existing id to revise that play"},
                "when": {"type": "object", "properties": {"primitive": {"type": "string"},
                                                          "symptom": {"type": "string"}}},
                "query": {"type": "object", "properties": {"tool": {"type": "string",
                                                                    "enum": sorted(tools_q.TOOLS)},
                                                           "args": {"type": "object"}}, "required": ["tool"]},
                "observe": {"type": "object", "description": "field: dotted path into the tool's answer",
                            "properties": {"field": {"type": "string"},
                                           "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "==", "!="]},
                                           "value": {}}},
                "cause": {"type": "string"},
                "then": {"type": "object", "properties": {"operation": {"type": "string", "enum": list(OPERATIONS)},
                                                          "step": {"type": "string"}, "hint": {"type": "string"}},
                         "required": ["operation"]},
                "otherwise": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"},
                             "description": "ids of the ledger trials that show the play is right"},
            },
            "required": ["id", "when", "query", "cause", "then", "evidence"],
        }
        tools = [_tool("submit_plays", "Submit drafted or revised plays.",
                       {"plays": {"type": "array", "items": play_schema}}, ["plays"])]
        system = ("You maintain the diagnostic plays of a system that repairs driving primitives. A play tells "
                  "a future investigation when to call which diagnostic tool, what in the answer supports a "
                  "cause, and what kind of change to try then. Draft plays only for regularities the ledger "
                  "shows: each play must cite trials whose diagnosis was confirmed, and it will be replayed "
                  "against those trials and against refuted ones before it is kept.\n\n# Tools a play may call\n"
                  + "\n".join(f"- {n}: {tools_q.SCHEMAS[n][0]} args {list(tools_q.SCHEMAS[n][1])}"
                              for n in sorted(tools_q.SCHEMAS)) + "\n\n" + (tools_q.__doc__ or ""))
        first = ("# Ledger\n" + json.dumps(rows, indent=1) + "\n\n# Current plays\n"
                 + ("\n".join(p.text() for p in plays) or "(none)")
                 + "\n\nCall submit_plays with new plays or revisions (an empty list if the ledger supports none).")
        drafted: List[Play] = []

        def handle(name: str, args: Mapping[str, Any]) -> Tuple[str, bool, bool]:
            errors = []
            for raw in args.get("plays") or []:
                try:
                    drafted.append(Play(id=str(raw["id"]), when=dict(raw.get("when") or {}),
                                        query={"tool": raw["query"]["tool"], "args": dict(raw["query"].get("args") or {})},
                                        observe=dict(raw.get("observe") or {}), cause=str(raw.get("cause", "")),
                                        then=dict(raw["then"]), otherwise=str(raw.get("otherwise", "")),
                                        evidence=tuple(str(t) for t in raw.get("evidence") or ())))
                except (PlayError, KeyError, TypeError) as exc:
                    errors.append(f"{raw.get('id', '?')}: {exc}")
            if errors:
                return "Not accepted:\n" + "\n".join(errors) + "\nResubmit the corrected plays only.", True, False
            return "accepted", False, True

        try:
            self._loop(system, tools, first, handle, "submit_plays")
        except ProposerError:
            if not drafted:
                raise
        return drafted

    # -- ranges (the "range written by the model" baseline) ---------------------------------
    def propose_range(self, primitive: str, source: str, box: Mapping[str, Sequence[float]],
                      envelope: Mapping[str, Sequence[float]], stats: Mapping[str, Any]) -> Dict[str, List[float]]:
        tools = [_tool("set_range", "Set the range of every argument.",
                       {"ranges": {"type": "object", "description": "argument name -> [lo, hi]"}}, ["ranges"])]
        system = ("You set the ranges from which a planner may choose the arguments of a driving primitive. A "
                  "range that is too wide admits arguments the primitive cannot execute safely; one that is too "
                  "narrow keeps the planner from adapting. Stay inside the physical envelope.")
        first = (f"# Primitive {primitive}\n```python\n{source}```\n\n# Envelope\n{json.dumps(dict(envelope))}\n\n"
                 f"# Current range\n{json.dumps({k: list(v) for k, v in box.items()})}\n\n"
                 f"# Rollouts under the current range\n{json.dumps(dict(stats))}\n\nCall set_range.")
        out: Dict[str, List[float]] = {}

        def handle(name: str, args: Mapping[str, Any]) -> Tuple[str, bool, bool]:
            for k, v in dict(args.get("ranges") or {}).items():
                out[str(k)] = [float(v[0]), float(v[1])]
            return ("accepted", False, True) if out else ("Give a range for every argument.", True, False)

        self._loop(system, tools, first, handle, "set_range")
        return out
