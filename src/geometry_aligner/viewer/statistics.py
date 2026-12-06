"""Reproducible nearest-neighbor and PointSSIM statistics for a viewer preview."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from .model import ComparisonPreview


MAX_STATS_POINTS = 50_000
POINTSSIM_NEIGHBORS = 12
PointSSIMFeatures = tuple[np.ndarray | None, np.ndarray | None]


@dataclass(frozen=True)
class PoseStatistics:
    c2c_mean_m: float
    c2c_rmse_m: float
    hausdorff_m: float
    hausdorff_96_m: float
    pointssim_geometry: float | None
    pointssim_luminance: float | None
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


def _sample_rows(count: int, limit: int) -> slice | np.ndarray:
    if count <= limit:
        return slice(None)
    return np.linspace(0, count - 1, num=limit, dtype=np.intp)


def _pointssim_features(tree: cKDTree, rgb: np.ndarray, k: int) -> PointSSIMFeatures:
    if k < 2:
        return None, None
    distances, neighbors = tree.query(tree.data, k=k)
    if not np.isfinite(distances).all():
        raise ValueError("PointSSIM neighborhood distances exceed the supported range.")
    geometry = distances[:, 1:].var(axis=1, ddof=1) if k >= 3 else None
    # Keep the query point in its own luminance neighborhood even with duplicate XYZ.
    rows = np.arange(len(rgb))
    own = neighbors == rows[:, None]
    own_column = np.where(own.any(axis=1), own.argmax(axis=1), k - 1)
    neighbors[rows, own_column] = neighbors[:, -1]
    neighbors[:, -1] = rows
    luminance = np.floor(rgb @ np.array([.2126, .7152, .0722]) + .5)
    return geometry, luminance[neighbors].var(axis=1, ddof=1)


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
    source_features: PointSSIMFeatures, target_features: PointSSIMFeatures,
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
        pointssim_geometry=_pointssim(source_features[0], target_features[0],
                                       source_to_target, target_to_source),
        pointssim_luminance=_pointssim(source_features[1], target_features[1],
                                        source_to_target, target_to_source),
        _source_distances=forward,
        _target_distances=reverse,
    )


def compare_preview(
    preview: ComparisonPreview, *, max_points: int = MAX_STATS_POINTS,
) -> ComparisonStatistics:
    """Compare the same bounded source and target sample in both poses."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    source_rows = _sample_rows(len(preview.source.xyz_m), max_points)
    target_rows = _sample_rows(len(preview.target.xyz_m), max_points)
    source_xyz = preview.source.xyz_m[source_rows]
    target_xyz = preview.target.xyz_m[target_rows]
    k = min(POINTSSIM_NEIGHBORS, len(source_xyz), len(target_xyz))
    if not k:
        return ComparisonStatistics(len(source_xyz), len(target_xyz), k, None, None)

    source = cKDTree(source_xyz)
    target = cKDTree(target_xyz)
    with np.errstate(over="raise", invalid="raise"):
        source_features = _pointssim_features(source, preview.source.rgb[source_rows], k)
        target_features = _pointssim_features(target, preview.target.rgb[target_rows], k)
        before = _compare_pose(source, target, source_features, target_features)
        after = None
        if preview.aligned_source is not None:
            # Rigid alignment preserves local neighborhood features.
            aligned = cKDTree(preview.aligned_source.xyz_m[source_rows])
            after = _compare_pose(aligned, target, source_features, target_features)
    return ComparisonStatistics(len(source_xyz), len(target_xyz), k, before, after)
