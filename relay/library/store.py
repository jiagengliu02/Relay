"""Library versions on disk: load one, copy one to edit, install the result.

    library/
        HEAD                                the installed version (one line)
        v0000/
            lane_bypass.py   brake.py  ...  one primitive per file, each defines ``PRIMITIVE``
            ranges.json                     optional: installed ranges that override the files
            version.json                    parent version, the trial that produced it, a note
        v0001/ ...

``ranges.json`` maps primitive name -> argument name -> ``[lo, hi]`` (or a list
of allowed options for a categorical argument).  Range evolution writes it;
structure evolution edits the Python files.

A version is never edited once it exists.  A candidate is applied to a
*scratch copy* (:meth:`LibraryStore.scratch`), rehearsed there, and becomes the
next version only through :meth:`LibraryStore.install`.  Reverting moves
``HEAD`` back; nothing is deleted.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from relay.library.spec import Arg, Choice, Primitive
from relay.paths import ARTIFACTS, LIBRARY_ROOT
from relay.library.execute import Plan, applicable, unroll
from relay.library.scene import Scene


SCENE_OPTIONS = {
    # vehicles perceived at the same place as some time ago are standing, whatever velocity
    # perception reports: {"radius_m": .., "min_age_s": .., "max_age_s": .., "max_mps": ..}
    "stationary_vehicles",
}


@dataclass
class Library:
    path: Path
    primitives: Dict[str, Primitive]
    ranges: Dict[str, Dict[str, Any]]
    digest: str
    # how the bridge prepares the scene it hands the primitives (``scene.json``; empty: as perceived)
    scene: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Primitive:
        return self.primitives[name]

    def range_of(self, name: str) -> Dict[str, Any]:
        return self.ranges.get(name, {})

    def plan(self, name: str, scene: Scene, values: Optional[Mapping[str, Any]] = None) -> Plan:
        return unroll(self.primitives[name], scene, values, ranges=self.range_of(name))

    def menu(self, scene: Optional[Scene] = None) -> Dict[str, str]:
        """Signatures of the primitives (only the applicable ones when a scene is given)."""
        out = {}
        for name, prim in self.primitives.items():
            if scene is not None and not _any_applicable(prim, scene, self.range_of(name)):
                continue
            out[name] = prim.signature(self.range_of(name))
        return out


def _any_applicable(prim: Primitive, scene: Scene, ranges: Mapping[str, Any]) -> bool:
    """Applicable for at least one value of each categorical argument."""
    choices = [a for a in prim.args if isinstance(a, Choice)]
    if not choices:
        return applicable(prim, scene, ranges=ranges)
    combos = [{}]
    for c in choices:
        opts = ranges.get(c.name) or c.allowed or c.options
        combos = [{**d, c.name: o} for d in combos for o in opts]
    return any(applicable(prim, scene, v, ranges=ranges) for v in combos)


def _validate_ranges(prim: Primitive, ranges: Mapping[str, Any]) -> None:
    specs = {a.name: a for a in prim.args}
    for name, value in ranges.items():
        if name not in specs:
            raise ValueError(f"{prim.name}: range for unknown argument {name!r}")
        spec = specs[name]
        if isinstance(spec, Arg):
            lo, hi = float(value[0]), float(value[1])
            if not (spec.envelope[0] <= lo <= hi <= spec.envelope[1]):
                raise ValueError(f"{prim.name}.{name}: range {value} leaves envelope {spec.envelope}")
        elif not set(value) <= set(spec.options):
            raise ValueError(f"{prim.name}.{name}: options {value} not in {spec.options}")


def load_library(path: Path) -> Library:
    path = Path(path).resolve()
    digest = hashlib.sha256()
    prims: Dict[str, Primitive] = {}
    for file in sorted(path.glob("*.py")):
        source = file.read_bytes()
        digest.update(file.name.encode() + b"\0" + source)
        mod_name = f"relay_library_{hashlib.sha256(str(file).encode() + source).hexdigest()[:16]}"
        spec = importlib.util.spec_from_file_location(mod_name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        prim = getattr(module, "PRIMITIVE", None)
        if not isinstance(prim, Primitive):
            raise ValueError(f"{file}: must define PRIMITIVE")
        if prim.name != file.stem:
            raise ValueError(f"{file}: primitive is named {prim.name!r}, expected {file.stem!r}")
        prims[prim.name] = prim
    ranges: Dict[str, Dict[str, Any]] = {}
    rfile = path / "ranges.json"
    if rfile.exists():
        digest.update(rfile.read_bytes())
        ranges = json.loads(rfile.read_text())
        for name, r in ranges.items():
            if name not in prims:
                raise ValueError(f"ranges.json: unknown primitive {name!r}")
            _validate_ranges(prims[name], r)
    scene: Dict[str, Any] = {}
    sfile = path / "scene.json"
    if sfile.exists():
        digest.update(b"scene.json\0" + sfile.read_bytes())
        scene = json.loads(sfile.read_text())
        unknown = set(scene) - set(SCENE_OPTIONS)
        if unknown:
            raise ValueError(f"scene.json: unknown options {sorted(unknown)}")
    return Library(path=path, primitives=prims, ranges=ranges, digest=digest.hexdigest()[:16], scene=scene)


_VERSION = re.compile(r"^v(\d{4})$")
_CONTENT = ("*.py", "ranges.json", "scene.json")   # what a version consists of (and what its digest covers)


def write_ranges(directory: Path, ranges: Mapping[str, Mapping[str, Any]]) -> None:
    """Replace ``ranges.json`` of a scratch copy (validated when the copy is loaded)."""
    (Path(directory) / "ranges.json").write_text(json.dumps(ranges, indent=2, sort_keys=True) + "\n")


class LibraryStore:
    def __init__(self, root: Path = LIBRARY_ROOT, scratch_root: Optional[Path] = None) -> None:
        self.root = Path(root)
        if scratch_root is None:
            scratch_root = ARTIFACTS / "scratch" if self.root == LIBRARY_ROOT else self.root / ".scratch"
        self.scratch_root = Path(scratch_root)

    # -- versions ----------------------------------------------------------------
    def versions(self) -> List[str]:
        return sorted(d.name for d in self.root.iterdir() if d.is_dir() and _VERSION.match(d.name))

    @property
    def head(self) -> str:
        """The installed version (the oldest one until something is installed)."""
        file = self.root / "HEAD"
        if file.exists():
            return file.read_text().strip()
        return self.versions()[0]

    def path(self, version: Optional[str] = None) -> Path:
        version = version or self.head
        if not _VERSION.match(version) or not (self.root / version).is_dir():
            raise KeyError(f"no library version {version!r} in {self.root}")
        return self.root / version

    def load(self, version: Optional[str] = None) -> Library:
        return load_library(self.path(version))

    def info(self, version: str) -> Dict[str, Any]:
        file = self.path(version) / "version.json"
        return json.loads(file.read_text()) if file.exists() else {"version": version, "parent": None}

    def lineage(self, version: Optional[str] = None) -> List[str]:
        """``version`` and its ancestors, newest first."""
        out, cur = [], version or self.head
        while cur:
            out.append(cur)
            cur = self.info(cur).get("parent")
        return out

    # -- editing -------------------------------------------------------------------
    def scratch(self, parent: Optional[str] = None) -> Path:
        """A private copy of ``parent`` (default: the installed version) to edit and rehearse."""
        parent = parent or self.head
        dst = self.scratch_root / f"{parent}-{uuid.uuid4().hex[:8]}"
        dst.mkdir(parents=True)
        for pattern in _CONTENT:
            for file in self.path(parent).glob(pattern):
                shutil.copy2(file, dst / file.name)
        (dst / "scratch.json").write_text(json.dumps({"parent": parent}))
        return dst

    def install(self, scratch: Path, *, trial: Optional[str] = None, note: str = "") -> str:
        """Make a scratch copy the next version and point ``HEAD`` at it.

        The copy must load, and its parent must still be the installed version:
        a candidate rehearsed against an older library has to be rehearsed again.
        """
        scratch = Path(scratch)
        parent = json.loads((scratch / "scratch.json").read_text())["parent"]
        if parent != self.head:
            raise RuntimeError(f"scratch copy was taken from {parent}, but {self.head} is installed")
        lib = load_library(scratch)
        if lib.digest == self.load(parent).digest:
            raise RuntimeError("scratch copy is identical to its parent; nothing to install")
        version = f"v{int(_VERSION.match(self.versions()[-1]).group(1)) + 1:04d}"
        dst = self.root / version
        dst.mkdir()
        for pattern in _CONTENT:
            for file in scratch.glob(pattern):
                shutil.copy2(file, dst / file.name)
        (dst / "version.json").write_text(json.dumps({
            "version": version, "parent": parent, "digest": lib.digest, "trial": trial, "note": note,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, indent=2) + "\n")
        self._set_head(version)
        return version

    def revert(self, version: str) -> None:
        """Make an earlier version the installed one again (later versions stay on disk)."""
        self.path(version)
        self._set_head(version)

    def discard(self, scratch: Path) -> None:
        scratch = Path(scratch).resolve()
        if self.scratch_root.resolve() not in scratch.parents:
            raise ValueError(f"{scratch} is not a scratch copy of this store")
        shutil.rmtree(scratch)

    def _set_head(self, version: str) -> None:
        (self.root / "HEAD").write_text(version + "\n")

    # -- comparing -----------------------------------------------------------------
    def diff(self, a: Union[str, Path], b: Union[str, Path]) -> str:
        """Unified diff of two versions or scratch copies (primitive files and ranges)."""
        da, db = self._dir(a), self._dir(b)
        names = sorted({f.name for d in (da, db) for pattern in _CONTENT for f in d.glob(pattern)})
        out: List[str] = []
        for name in names:
            ta = (da / name).read_text().splitlines(keepends=True) if (da / name).exists() else []
            tb = (db / name).read_text().splitlines(keepends=True) if (db / name).exists() else []
            out.extend(difflib.unified_diff(ta, tb, f"{da.name}/{name}", f"{db.name}/{name}"))
        return "".join(out)

    def _dir(self, ref: Union[str, Path]) -> Path:
        if isinstance(ref, str) and _VERSION.match(ref):
            return self.path(ref)
        return Path(ref)
