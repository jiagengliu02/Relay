"""Planar geometry in the ego-local frame: x = right, y = forward.

Headings are measured from +y (forward) toward +x (right), in radians, so a
positive steer / heading change turns the vehicle to the right.
"""
from __future__ import annotations

import bisect
import math
from typing import Tuple

import numpy as np


def side_sign(side: str) -> float:
    """-1 for left, +1 for right (x grows to the right)."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return -1.0 if side == "left" else 1.0


def smootherstep(u):
    """Quintic ease with zero slope and zero curvature at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


# peak |second derivative| of smootherstep: a lateral move of d over a length l
# has peak curvature of about SMOOTHERSTEP_PEAK * d / l**2
SMOOTHERSTEP_PEAK = 5.78


class Polyline:
    """A path with arc-length parametrization (station ``s`` in metres)."""

    def __init__(self, points) -> None:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("a polyline needs at least two distinct points")
        self.points = pts
        self.seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg)])
        d = np.diff(pts, axis=0)
        self._seg_heading = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        self._seg_mid = 0.5 * (self.s[:-1] + self.s[1:])
        # projection: extrapolation is allowed on the first and last segment only
        self._ab = d
        self._seg2 = self.seg ** 2
        self._u_lo = np.zeros(len(d))
        self._u_hi = np.ones(len(d))
        self._u_lo[0], self._u_hi[-1] = -np.inf, np.inf
        self._right = np.stack([d[:, 1], -d[:, 0]], axis=1) / self.seg[:, None]
        # plain lists for the scalar queries a rollout makes at every sample
        self._mid_l, self._head_l = self._seg_mid.tolist(), self._seg_heading.tolist()
        self._s_l, self._pts_l = self.s.tolist(), pts.tolist()

    def __reduce__(self):
        return (Polyline, (self.points,))        # everything else is derived

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def point(self, s) -> np.ndarray:
        """Position at station ``s``; extrapolates straight beyond both ends."""
        s = np.asarray(s, dtype=np.float64)
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg) - 1)
        u = (s - self.s[i]) / self.seg[i]
        return self.points[i] + (self.points[i + 1] - self.points[i]) * u[..., None]

    def tangent(self, s) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg) - 1)
        return (self.points[i + 1] - self.points[i]) / self.seg[i][..., None]

    def point_at(self, s: float) -> Tuple[float, float]:
        """:meth:`point` for one station, as plain floats."""
        st, pts = self._s_l, self._pts_l
        i = min(max(bisect.bisect_right(st, s) - 1, 0), len(st) - 2)
        u = (s - st[i]) / (st[i + 1] - st[i])
        (ax, ay), (bx, by) = pts[i], pts[i + 1]
        return ax + (bx - ax) * u, ay + (by - ay) * u

    def heading(self, s) -> float:
        """Direction of travel at station ``s``, varying smoothly between segments."""
        s = float(s)
        mid, head = self._mid_l, self._head_l
        if s <= mid[0]:
            return head[0]
        if s >= mid[-1]:
            return head[-1]
        i = bisect.bisect_right(mid, s)
        u = (s - mid[i - 1]) / (mid[i] - mid[i - 1])
        return head[i - 1] + u * (head[i] - head[i - 1])

    def curvature(self, s, window: float = 1.0) -> float:
        """Signed curvature (1/m, + = turning right) averaged over ``window`` metres."""
        s = float(s)
        return (self.heading(s + 0.5 * window) - self.heading(s - 0.5 * window)) / window

    def project(self, xy) -> Tuple[float, float]:
        """Return ``(s, d)``: station of the closest point and signed offset (+ = right)."""
        p = np.asarray(xy, dtype=np.float64)
        a, ab = self.points[:-1], self._ab
        rel = p - a
        u = np.clip((rel[:, 0] * ab[:, 0] + rel[:, 1] * ab[:, 1]) / self._seg2, self._u_lo, self._u_hi)
        off = rel - ab * u[:, None]
        k = int(np.argmin(off[:, 0] ** 2 + off[:, 1] ** 2))
        return float(self.s[k] + u[k] * self.seg[k]), float(off[k] @ self._right[k])

    def project_many(self, points) -> Tuple[np.ndarray, np.ndarray]:
        """:meth:`project` for ``[N, 2]`` points at once: stations ``[N]`` and offsets ``[N]``."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rel = p[:, None, :] - self.points[None, :-1, :]                      # [N, M, 2]
        u = np.clip((rel * self._ab[None]).sum(axis=2) / self._seg2[None], self._u_lo[None], self._u_hi[None])
        off = rel - self._ab[None] * u[..., None]
        k = np.argmin((off ** 2).sum(axis=2), axis=1)
        rows = np.arange(len(p))
        return self.s[k] + u[rows, k] * self.seg[k], (off[rows, k] * self._right[k]).sum(axis=1)

    def offset(self, d: float) -> "Polyline":
        """Parallel path shifted ``d`` metres to the right of travel."""
        t = np.vstack([self.tangent(self.s[:-1]), self.tangent(self.s[-1:])])
        right = np.stack([t[:, 1], -t[:, 0]], axis=1)
        return Polyline(self.points + d * right)


def transition(dst: Polyline, start_xy, length: float, step: float = 0.5) -> Tuple[Polyline, float]:
    """Path from ``start_xy`` that merges onto ``dst`` within ``length`` metres of ``dst``.

    The lateral offset of ``start_xy`` from ``dst`` is removed with a
    curvature-continuous ease; afterwards the path is ``dst``.  Returns the path
    and the arc length of its merging part.
    """
    s0, d0 = dst.project(start_xy)
    length = max(float(length), 1e-3)
    n = max(2, int(math.ceil(length / step)) + 1)
    stations = s0 + np.linspace(0.0, length, n)
    pts = dst.point(stations)
    t = dst.tangent(stations)
    right = np.stack([t[:, 1], -t[:, 0]], axis=1)
    remaining = d0 * (1.0 - smootherstep((stations - s0) / length))
    pts = pts + remaining[:, None] * right
    arc = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    tail_s = np.arange(stations[-1] + step, max(dst.length, stations[-1] + 60.0) + step, step)
    return Polyline(np.vstack([pts, dst.point(tail_s)])), arc


def box_corners(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    """Corners of an oriented box (heading from +y toward +x)."""
    fwd = np.array([math.sin(heading), math.cos(heading)])
    right = np.array([math.cos(heading), -math.sin(heading)])
    c = np.array([x, y])
    hl, hw = 0.5 * length, 0.5 * width
    return np.array([c + hl * fwd + hw * right, c + hl * fwd - hw * right,
                     c - hl * fwd - hw * right, c - hl * fwd + hw * right])


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex quads given as [4, 2] corners."""
    for quad in (a, b):
        for i in range(4):
            edge = quad[(i + 1) % 4] - quad[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True
