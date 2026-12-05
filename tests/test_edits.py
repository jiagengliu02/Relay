"""Applying candidates to a scratch copy of the library."""
import pytest

from relay.library import LibraryStore, load_library, straight_lane, Scene, Ego, Obj, unroll
from relay.structure import Candidate, Prediction
from relay.structure.edits import EditError, apply, check

PRED = Prediction("clearance_m", "increase")


@pytest.fixture()
def scratch(tmp_path):
    import shutil
    from relay.paths import LIBRARY_ROOT

    shutil.copytree(LIBRARY_ROOT / "v0000", tmp_path / "lib" / "v0000")
    store = LibraryStore(tmp_path / "lib")
    return store, store.scratch()


def test_param_edit_keeps_the_rest_of_the_file(scratch):
    store, work = scratch
    before = (work / "creep.py").read_text()
    lib = apply(Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": 2.5}}, prediction=PRED), work)
    assert lib["creep"].params["stop_gap_m"] == 2.5
    after = (work / "creep.py").read_text()
    assert after.replace("stop_gap_m=2.5", "stop_gap_m=1.0") == before      # comments and layout untouched
    assert "stop_gap_m" in store.diff("v0000", work)


def test_param_edit_rejects_unknown_names_and_type_changes(scratch):
    _, work = scratch
    with pytest.raises(EditError, match="no 'nope'"):
        apply(Candidate("creep", "param", "v0000", change={"set": {"nope": 1.0}}, prediction=PRED), work)
    with pytest.raises(EditError, match="number"):
        apply(Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": True}}, prediction=PRED), work)


def test_guard_rewrite_with_helper_and_new_param(scratch):
    _, work = scratch
    cand = Candidate("creep", "guard", "v0000", step="room_ahead", prediction=PRED, change={
        "source": "def room_ahead(ro, scene, a, p):\n    return _gap2(ro, scene) > p.stop_gap_m + p.extra_m\n",
        "helpers": "def _gap2(ro, scene):\n    return scene.free_distance(ro.x, ro.y, ro.heading) - 0.5 * ro.limits.length_m\n",
        "params": {"extra_m": 3.0}})
    lib = apply(cand, work)
    assert lib["creep"].params["extra_m"] == 3.0
    lane = straight_lane()
    near = Scene(Ego(0.0), lane, objects=(Obj("o", "static", 0.0, 2.45 + 3.0, length_m=1.0, width_m=1.0),))
    assert unroll(load_library(work.parent.parent / "v0000")["creep"], near).status == "exit"
    assert unroll(lib["creep"], near).status == "not_applicable"       # 2.5 m of room is no longer enough


def test_function_rewrite_is_checked(scratch):
    _, work = scratch
    snapshot = (work / "creep.py").read_text()
    bad = [
        ("def room_ahead(ro, scene):\n    return True\n", "signature"),
        ("def other(ro, scene, a, p):\n    return True\n", "exactly one function"),
        ("def room_ahead(ro, scene, a, p):\n    import os\n    return True\n", "import"),
        ("def room_ahead(ro, scene, a, p):\n    return open('/etc/passwd')\n", "not allowed"),
        ("def room_ahead(ro, scene, a, p):\n    return ro.__class__\n", "not allowed"),
        ("def room_ahead(ro, scene, a, p)\n    return True\n", "syntax"),
    ]
    for source, message in bad:
        with pytest.raises(EditError, match=message):
            apply(Candidate("creep", "guard", "v0000", step="room_ahead", change={"source": source},
                            prediction=PRED), work)
        assert (work / "creep.py").read_text() == snapshot
    with pytest.raises(EditError, match="not a guard"):
        apply(Candidate("creep", "guard", "v0000", step="crawl", prediction=PRED,
                        change={"source": "def crawl(ro, scene, a, p):\n    return True\n"}), work)


NEW = '''"""nudge: roll forward a little when the lane ahead is empty."""
from relay.library import ABORT, EXIT, START, Arg, Edge, Primitive

ARGS = [Arg("distance_m", "m", range=(0.5, 1.0), envelope=(0.2, 2.0), default=0.8)]
PARAMS = dict(speed_mps=1.0, clear_m=6.0)


def clear(ro, scene, a, p):
    return scene.free_distance(ro.x, ro.y, ro.heading) > p.clear_m


def roll(ro, scene, a, p):
    ro.drive(p.speed_mps, distance=a.distance_m)
    ro.stop()


PRIMITIVE = Primitive(name="nudge", doc="roll forward a little", args=ARGS, params=PARAMS,
                      edges=[Edge(START, roll, guard=clear), Edge(START, ABORT), Edge(roll, EXIT)])
'''


def test_new_primitive_needs_a_guarded_entry(scratch):
    _, work = scratch
    lib = apply(Candidate("nudge", "new", "v0000", change={"source": NEW}, prediction=PRED), work)
    assert "nudge" in lib.primitives
    (work / "nudge.py").unlink()
    unguarded = NEW.replace("Edge(START, roll, guard=clear), Edge(START, ABORT)", "Edge(START, roll)")
    with pytest.raises(EditError, match="applicability"):
        apply(Candidate("nudge", "new", "v0000", change={"source": unguarded}, prediction=PRED), work)
    assert not (work / "nudge.py").exists()
    with pytest.raises(EditError, match="import"):
        apply(Candidate("nudge", "new", "v0000", change={"source": "import os\n" + NEW}, prediction=PRED), work)


def test_range_candidate_and_check(scratch):
    _, work = scratch
    lib = apply(Candidate("creep", "range", "v0000", change={"ranges": {"speed_mps": [0.1, 1.0]}}), work)
    assert lib.range_of("creep")["speed_mps"] == [0.2, 1.0]             # clipped to the envelope
    assert check(Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": 1.0}}, prediction=PRED),
                 work) == "the candidate changes nothing"
    assert check(Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": 2.0}}, prediction=PRED),
                 work) is None
    assert load_library(work)["creep"].params["stop_gap_m"] == 1.0      # check leaves the copy alone
