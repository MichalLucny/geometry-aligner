"""Reproducible nearest-neighbor and PointSSIM statistics for a viewer preview."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from .model import ComparisonPreview


MAX_STATS_POINTS = 50_000
POINTSSIM_NEIGHBORS = 12


@dataclass(frozen=True)
class MetricROI:
    """Axis-aligned bounds as (xmin, xmax, ymin, ymax, zmin, zmax) in meters."""

    bounds_m: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        if (len(self.bounds_m) != 6 or not np.isfinite(self.bounds_m).all()
                or any(lo >= hi for lo, hi in zip(self.bounds_m[::2], self.bounds_m[1::2]))):
            raise ValueError("Enter a finite minimum below the maximum on each axis.")

    def rows(self, xyz_m: np.ndarray) -> np.ndarray:
        lower, upper = self.bounds_m[::2], self.bounds_m[1::2]
        return np.flatnonzero(((xyz_m >= lower) & (xyz_m <= upper)).all(axis=1))


@dataclass(frozen=True)
class PoseStatistics:
    c2c_mean_m: float
    c2c_rmse_m: float
    hausdorff_m: float
    hausdorff_96_m: float
    pointssim_geometry: float | None
    _source_distances: np.ndarray
    _target_distances: np.ndarray

    def fscore(self, cutoff_m: float) -> tuple[float, float, float]:
        """Return precision, recall and F-score for a strict distance cutoff."""
        precision = self._source_distances.searchsorted(cutoff_m) / len(self._source_distances)
        recall = self._target_distances.searchsorted(cutoff_m) / len(self._target_distances)
        total = precision + recall
        return precision, recall, 2 * precision * recall / total if total else 0.


@dataclass(frozen=True)
class ComparisonStatistics:
    source_count: int
    target_count: int
    neighbors: int
    before: PoseStatistics | None
    after: PoseStatistics | None
    after_source_count: int | None
    after_neighbors: int | None


def _sample_rows(count: int, limit: int) -> slice | np.ndarray:
    if count <= limit:
        return slice(None)
    return np.linspace(0, count - 1, num=limit, dtype=np.intp)


def _sample(xyz_m: np.ndarray, limit: int, roi: MetricROI | None) -> cKDTree:
    if roi is None:
        rows = _sample_rows(len(xyz_m), limit)
    else:
        inside = roi.rows(xyz_m)
        rows = inside[_sample_rows(len(inside), limit)]
    return cKDTree(xyz_m[rows])


def _pointssim_geometry(tree: cKDTree, k: int) -> np.ndarray | None:
    if k < 3:
        return None
    distances, _ = tree.query(tree.data, k=k)
    if not np.isfinite(distances).all():
        raise ValueError("PointSSIM neighborhood distances exceed the supported range.")
    return distances[:, 1:].var(axis=1, ddof=1)


def _pointssim(
    source: np.ndarray | None, target: np.ndarray | None,
    source_to_target: np.ndarray, target_to_source: np.ndarray,
) -> float | None:
    if source is None or target is None:
        return None

    def directed(first, matched):
        relative_error = np.abs(first - matched) / (np.maximum(first, matched) + np.finfo(float).eps)
        return 1. - relative_error.mean()

    return float(min(directed(source, target[source_to_target]),
                     directed(target, source[target_to_source])))


def _compare_pose(
    source: cKDTree, target: cKDTree,
    source_features: np.ndarray | None, target_features: np.ndarray | None,
) -> PoseStatistics:
    forward, source_to_target = target.query(source.data)
    reverse, target_to_source = source.query(target.data)
    if not (np.isfinite(forward).all() and np.isfinite(reverse).all()):
        raise ValueError("Cloud-to-cloud distances exceed the supported range.")
    forward.sort()
    reverse.sort()
    return PoseStatistics(
        c2c_mean_m=float(forward.mean()),
        c2c_rmse_m=float(np.sqrt(np.mean(forward ** 2))),
        hausdorff_m=float(max(forward[-1], reverse[-1])),
        hausdorff_96_m=float(max(forward[ceil(.96 * len(forward)) - 1],
                                 reverse[ceil(.96 * len(reverse)) - 1])),
        pointssim_geometry=_pointssim(source_features, target_features,
                                       source_to_target, target_to_source),
        _source_distances=forward,
        _target_distances=reverse,
    )


def compare_preview(
    preview: ComparisonPreview, *, max_points: int = MAX_STATS_POINTS, roi: MetricROI | None = None,
) -> ComparisonStatistics:
    """Compare bounded samples, selecting points in the fixed scene box for each pose."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    source = _sample(preview.source.xyz_m, max_points, roi)
    target = _sample(preview.target.xyz_m, max_points, roi)
    k = min(POINTSSIM_NEIGHBORS, source.n, target.n)
    after_count = after_k = None
    before = after = None
    with np.errstate(over="raise", invalid="raise"):
        source_features = _pointssim_geometry(source, k)
        target_features = _pointssim_geometry(target, k)
        if k:
            before = _compare_pose(source, target, source_features, target_features)
        if preview.aligned_source is not None:
            aligned = _sample(preview.aligned_source.xyz_m, max_points, roi)
            after_count = aligned.n
            after_k = min(POINTSSIM_NEIGHBORS, after_count, target.n)
            if after_k:
                # Cropping can change which source vertices contribute to the neighborhoods.
                if roi is not None:
                    source_features = _pointssim_geometry(aligned, after_k)
                if after_k != k:
                    target_features = _pointssim_geometry(target, after_k)
                after = _compare_pose(aligned, target, source_features, target_features)
    return ComparisonStatistics(source.n, target.n, k, before, after, after_count, after_k)
