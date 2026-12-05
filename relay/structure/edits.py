"""Apply a candidate to a scratch copy of the library.

Each operation of :mod:`relay.structure.candidate` has one payload format
(``candidate.change``):

``param``   ``{"set": {name: value, ...}}`` -- new values for entries of ``PARAMS``.
            The entries must exist and keep their type (number / bool).
``guard``   ``{"source": "def <name>(ro, scene, a, p): ..."}`` -- replaces the guard
``step``    function / step function named by ``candidate.step``.  Optional
            ``"helpers"``: source of new private functions (names starting with
            ``_``) the new body calls; ``"params"``: new ``PARAMS`` entries it reads.
``new``     ``{"source": "<a whole primitive file>"}`` for a primitive named
            ``candidate.primitive`` that does not exist yet.  Its entry must be
            guarded: no unguarded edge from ``START`` to a step.
``range``   ``{}`` or ``{"ranges": {arg: [lo, hi]}}`` -- the graph is untouched; an
            optional starting range for range evolution, clipped to the envelope.

The edit is spliced into the file's text, so comments and layout survive and
the library diff shows exactly what the proposer changed.

Model-written code is checked before it is written: it may not import
anything (a new file may import ``relay.library``, ``math`` and ``numpy``), may
not touch dunder attributes or call ``open`` / ``exec`` / ``eval`` and the
like, and a rewritten function must keep its name and its ``(ro, scene, a, p)``
signature.  This keeps honest mistakes out of the library; it is not a sandbox.
After the edit the scratch copy must load.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from relay.library.spec import ABORT, START, Arg
from relay.library.store import Library, load_library, write_ranges
from relay.structure.candidate import Candidate

SIGNATURE = ("ro", "scene", "a", "p")
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "memoryview", "os", "sys", "subprocess", "importlib",
    "builtins", "shutil", "socket", "pathlib",
}
NEW_FILE_IMPORTS = {"relay.library", "math", "numpy"}


class EditError(ValueError):
    """The candidate cannot be applied (the proposer gets this message back)."""


# --------------------------------------------------------------------------- checks
def _check_code(tree: ast.AST, *, allow_imports: bool) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not allow_imports:
                raise EditError("a function body may not import anything")
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            for name in names:
                if name not in NEW_FILE_IMPORTS:
                    raise EditError(f"import of {name!r} is not allowed (allowed: {sorted(NEW_FILE_IMPORTS)})")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise EditError("global / nonlocal statements are not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise EditError(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise EditError(f"access to {node.attr!r} is not allowed")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)) and not allow_imports:
            raise EditError("classes and async functions are not allowed in a function body")


def _parse(source: str, what: str) -> ast.Module:
    try:
        return ast.parse(source)
    except SyntaxError as exc:
        raise EditError(f"{what}: syntax error at line {exc.lineno}: {exc.msg}") from None


def _functions(source: str, what: str) -> List[ast.FunctionDef]:
    tree = _parse(source, what)
    if not tree.body or not all(isinstance(n, ast.FunctionDef) for n in tree.body):
        raise EditError(f"{what}: expected only top-level function definitions")
    _check_code(tree, allow_imports=False)
    return list(tree.body)


def _has_signature(fn: ast.FunctionDef) -> bool:
    a = fn.args
    return ([x.arg for x in a.args] == list(SIGNATURE) and not a.posonlyargs and not a.kwonlyargs
            and a.vararg is None and a.kwarg is None and not a.defaults)


# --------------------------------------------------------------------------- text splicing
def _span(text: str, node: ast.AST) -> Tuple[int, int]:
    """Character offsets of ``node`` in ``text`` (decorators included)."""
    starts = [0]
    for line in text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    lines = text.splitlines(keepends=True)

    def at(lineno: int, col: int) -> int:        # ast columns are utf-8 byte offsets
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    begin = starts[first - 1] if isinstance(node, ast.FunctionDef) else at(node.lineno, node.col_offset)
    return begin, at(node.end_lineno, node.end_col_offset)


def _top_function(tree: ast.Module, name: str) -> Optional[ast.FunctionDef]:
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)


def _params_call(tree: ast.Module) -> ast.Call:
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "PARAMS"):
            v = node.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "dict" and not v.args:
                return v
            raise EditError("PARAMS must be written as dict(name=value, ...) to be edited")
    raise EditError("the file defines no PARAMS")


def _literal(value: Any) -> str:
    if isinstance(value, bool) or isinstance(value, (int, float)):
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            raise EditError("a parameter must be a finite number")
        return repr(value)
    raise EditError(f"a parameter must be a number or a bool, got {type(value).__name__}")


def _set_params(text: str, values: Mapping[str, Any], *, add: bool) -> str:
    """Rewrite (or, with ``add``, append) entries of ``PARAMS``."""
    for name, value in values.items():
        tree = ast.parse(text)
        call = _params_call(tree)
        kw = next((k for k in call.keywords if k.arg == name), None)
        if add:
            if kw is not None:
                raise EditError(f"PARAMS already has {name!r}; use a 'param' candidate to change it")
            if not str(name).isidentifier():
                raise EditError(f"{name!r} is not a valid parameter name")
            lit = _literal(value)
            if call.keywords:
                _b, at = _span(text, call.keywords[-1].value)
                text = f"{text[:at]},\n    {name}={lit}{text[at:]}"
            else:
                _b, at = _span(text, call)
                text = f"{text[:at - 1]}{name}={lit}{text[at - 1:]}"
            continue
        if kw is None:
            known = sorted(k.arg for k in call.keywords if k.arg)
            raise EditError(f"PARAMS has no {name!r} (it has {known})")
        try:
            old = ast.literal_eval(kw.value)
        except ValueError:
            raise EditError(f"PARAMS[{name!r}] is not a literal and cannot be edited") from None
        if isinstance(old, bool) != isinstance(value, bool):
            raise EditError(f"PARAMS[{name!r}] is {'a bool' if isinstance(old, bool) else 'a number'}")
        begin, end = _span(text, kw.value)
        text = text[:begin] + _literal(value) + text[end:]
    return text


# --------------------------------------------------------------------------- operations
def _file(directory: Path, primitive: str) -> Path:
    file = Path(directory) / f"{primitive}.py"
    if not file.exists():
        raise EditError(f"the library has no primitive {primitive!r}")
    return file


def _apply_param(c: Candidate, directory: Path) -> None:
    values = c.change.get("set")
    if not isinstance(values, Mapping) or not values:
        raise EditError("a 'param' candidate needs change = {'set': {name: value}}")
    file = _file(directory, c.primitive)
    file.write_text(_set_params(file.read_text(), values, add=False))


def _apply_function(c: Candidate, directory: Path) -> None:
    source = c.change.get("source")
    if not isinstance(source, str) or not source.strip():
        raise EditError(f"a {c.operation!r} candidate needs change = {{'source': 'def {c.step}(ro, scene, a, p): ...'}}")
    fns = _functions(source, "source")
    if len(fns) != 1 or fns[0].name != c.step:
        raise EditError(f"'source' must define exactly one function, named {c.step!r}")
    if not _has_signature(fns[0]):
        raise EditError(f"{c.step} must keep the signature ({', '.join(SIGNATURE)})")
    file = _file(directory, c.primitive)
    text = file.read_text()
    tree = ast.parse(text)
    target = _top_function(tree, c.step)
    if target is None:
        raise EditError(f"{c.primitive} has no function {c.step!r}")
    lib = load_library(directory)
    prim = lib[c.primitive]
    is_step = c.step in prim.steps
    is_guard = any(e.guard is not None and e.guard.__name__ == c.step for e in prim.edges)
    if c.operation == "step" and not is_step:
        raise EditError(f"{c.step!r} is not a step of {c.primitive} (steps: {sorted(prim.steps)})")
    if c.operation == "guard" and not is_guard:
        guards = sorted({e.guard.__name__ for e in prim.edges if e.guard is not None})
        raise EditError(f"{c.step!r} is not a guard of {c.primitive} (guards: {guards})")

    block = source.strip() + "\n"
    helpers = c.change.get("helpers")
    if helpers:
        for fn in _functions(helpers, "helpers"):
            if not fn.name.startswith("_"):
                raise EditError(f"helper {fn.name!r} must have a name starting with '_'")
            if _top_function(tree, fn.name) is not None:
                raise EditError(f"{c.primitive} already has a function {fn.name!r}; a helper must be new")
        block = helpers.strip() + "\n\n\n" + block
    begin, end = _span(text, target)
    tail = text[end:].lstrip("\n")
    text = text[:begin] + block + ("\n\n" + tail if tail.strip() else "")
    extra = c.change.get("params")
    if extra:
        if not isinstance(extra, Mapping):
            raise EditError("'params' must map new parameter names to values")
        text = _set_params(text, extra, add=True)
    file.write_text(text)


def _apply_new(c: Candidate, directory: Path) -> None:
    source = c.change.get("source")
    if not isinstance(source, str) or not source.strip():
        raise EditError("a 'new' candidate needs change = {'source': '<a whole primitive file>'}")
    if not c.primitive.isidentifier() or c.primitive.startswith("_"):
        raise EditError(f"{c.primitive!r} is not a valid primitive name")
    file = Path(directory) / f"{c.primitive}.py"
    if file.exists():
        raise EditError(f"the library already has a primitive {c.primitive!r}")
    _check_code(_parse(source, "source"), allow_imports=True)
    file.write_text(source.rstrip() + "\n")
    try:
        prim = load_library(directory)[c.primitive]
    except EditError:
        raise
    except Exception as exc:
        file.unlink()
        raise EditError(f"the new file does not load: {type(exc).__name__}: {exc}") from None
    entries = prim.out(START)
    if any(e.guard is None and e.dst != ABORT for e in entries) or not any(e.guard is not None for e in entries):
        file.unlink()
        raise EditError("a new primitive needs an explicit applicability guard: every edge from START to a "
                        "step must carry a guard")
    for arg in prim.args:
        if isinstance(arg, Arg) and not (arg.envelope[0] < arg.envelope[1]):
            file.unlink()
            raise EditError(f"argument {arg.name!r} needs an envelope with lo < hi")


def _apply_range(c: Candidate, directory: Path) -> None:
    start = c.change.get("ranges")
    if not start:
        return
    lib = load_library(directory)
    if c.primitive not in lib.primitives:
        raise EditError(f"the library has no primitive {c.primitive!r}")
    specs = {a.name: a for a in lib[c.primitive].args if isinstance(a, Arg)}
    ranges = {k: dict(v) for k, v in lib.ranges.items()}
    mine = ranges.setdefault(c.primitive, {})
    for name, value in start.items():
        if name not in specs:
            raise EditError(f"{c.primitive} has no continuous argument {name!r} (it has {sorted(specs)})")
        try:
            lo, hi = float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError):
            raise EditError(f"range of {name!r} must be [lo, hi]") from None
        elo, ehi = specs[name].envelope
        lo, hi = max(elo, min(lo, ehi)), max(elo, min(hi, ehi))
        if hi < lo:
            raise EditError(f"range of {name!r} has hi < lo")
        mine[name] = [lo, hi]
    write_ranges(directory, ranges)


_APPLY = {"param": _apply_param, "guard": _apply_function, "step": _apply_function, "new": _apply_new,
          "range": _apply_range}


def apply(candidate: Candidate, directory: Path) -> Library:
    """Apply ``candidate`` to the scratch copy in ``directory`` and return the library it now holds.

    Raises :class:`EditError` and leaves the copy as it was if the candidate is
    malformed or the result does not load.
    """
    directory = Path(directory)
    before = {f.name: f.read_bytes() for f in directory.iterdir() if f.is_file()}
    try:
        try:
            _APPLY[candidate.operation](candidate, directory)
            return load_library(directory)
        except EditError:
            raise
        except Exception as exc:
            raise EditError(f"the edited library does not load: {type(exc).__name__}: {exc}") from None
    except EditError:
        for f in directory.iterdir():
            if f.is_file() and f.name not in before:
                f.unlink()
        for name, data in before.items():
            (directory / name).write_bytes(data)
        raise


def check(candidate: Candidate, directory: Path) -> Optional[str]:
    """Why ``candidate`` cannot be applied to the library in ``directory``, or ``None`` if it can.

    The library in ``directory`` is left untouched.
    """
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(prefix="relay-check-") as tmp:
        work = Path(tmp) / "lib"
        work.mkdir()
        for file in Path(directory).iterdir():
            if file.is_file() and (file.suffix == ".py" or file.name == "ranges.json"):
                shutil.copy2(file, work / file.name)
        try:
            before = load_library(work).digest
            after = apply(candidate, work).digest
        except EditError as exc:
            return str(exc)
        if candidate.operation != "range" and after == before:
            return "the candidate changes nothing"
    return None


def describe(candidate: Candidate) -> str:
    """One line for logs and prompts."""
    c = candidate
    if c.operation == "param":
        what = ", ".join(f"{k}={v}" for k, v in dict(c.change.get("set", {})).items())
    elif c.operation in ("guard", "step"):
        what = f"rewrite {c.step}"
    elif c.operation == "new":
        what = "new primitive"
    else:
        what = "range only"
    pred = ""
    if c.prediction is not None:
        p = c.prediction
        pred = f" | predicts {p.quantity}@{p.where or 'maneuver'} {p.direction}s" + (f" by >= {p.by:g}" if p.by else "")
    return f"{c.primitive}: {c.operation} ({what}){pred}"


def source_of(directory: Path, primitive: str) -> str:
    return _file(Path(directory), primitive).read_text()


def to_json(candidate: Candidate) -> str:
    return json.dumps(candidate.to_json(), sort_keys=True)
