"""Reproducible nearest-neighbor and PointSSIM statistics for a viewer preview."""

from dataclasses import dataclass, field
from math import ceil, remainder
from operator import index
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .model import ComparisonPreview


MAX_STATS_POINTS = 50_000
POINTSSIM_NEIGHBORS = 12


@dataclass(frozen=True)
class MetricROI:
    """Unrotated XYZ bounds in meters and fixed-axis XYZ angles about the box center."""

    bounds_m: tuple[float, float, float, float, float, float]
    rotation_deg: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self) -> None:
        if (len(self.bounds_m) != 6 or not np.isfinite(self.bounds_m).all()
                or any(lo >= hi for lo, hi in zip(self.bounds_m[::2], self.bounds_m[1::2]))):
            raise ValueError("Enter a finite minimum below the maximum on each axis.")
        if len(self.rotation_deg) != 3 or not np.isfinite(self.rotation_deg).all():
            raise ValueError("Enter three finite rotation angles.")

    @classmethod
    def from_face_centers(cls, faces: np.ndarray) -> "MetricROI":
        """Recover the box from consecutive pairs of negative and positive face centers."""
        negative, positive = faces[::2], faces[1::2]
        edges = positive - negative
        widths = np.linalg.norm(edges, axis=1)
        if not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("ROI faces must enclose a volume.")
        center = (negative / 2 + positive / 2).mean(axis=0)
        half = widths / 2
        bounds = tuple(np.column_stack((center - half, center + half)).ravel())
        rotation = Rotation.from_matrix((edges / widths[:, None]).T)
        with catch_warnings():
            # At gimbal lock SciPy chooses one of the equivalent angle triples.
            filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
            angles = tuple(rotation.as_euler("xyz", degrees=True))
        return cls(bounds, angles)

    def _basis(self) -> np.ndarray:
        angles = [remainder(angle, 360.) for angle in self.rotation_deg]
        return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()

    @property
    def matrix(self) -> np.ndarray:
        """Transform the original bounds to the rotated box without moving its center."""
        bounds = np.asarray(self.bounds_m).reshape(3, 2)
        center = (bounds[:, 0] / 2 + bounds[:, 1] / 2)
        matrix = np.eye(4)
        matrix[:3, :3] = self._basis()
        matrix[:3, 3] = center - matrix[:3, :3] @ center
        return matrix

    def rows(self, xyz_m: np.ndarray) -> np.ndarray:
        lower, upper = self.bounds_m[::2], self.bounds_m[1::2]
        if self.rotation_deg == (0., 0., 0.):
            inside = ((xyz_m >= lower) & (xyz_m <= upper)).all(axis=1)
        else:
            lower, upper = np.asarray(lower) / 2, np.asarray(upper) / 2
            centered = xyz_m - (upper + lower)
            local = centered @ self._basis()
            # Include points on a face despite roundoff in the inverse rotation.
            tolerance = 16 * np.finfo(float).eps * np.abs(self.bounds_m).max()
            inside = (np.abs(local) <= upper - lower + tolerance).all(axis=1)
        return np.flatnonzero(inside)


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
class SharedVoxelCoverage:
    voxel_size_m: float
    neighbor_cells: int
    source_fraction: float | None
    target_fraction: float | None
    before_source_rows: np.ndarray = field(compare=False, repr=False)
    target_rows: np.ndarray = field(compare=False, repr=False)
    after_source_rows: np.ndarray | None = field(compare=False, repr=False)


@dataclass(frozen=True)
class ComparisonStatistics:
    source_count: int
    target_count: int
    neighbors: int
    before: PoseStatistics | None
    after: PoseStatistics | None
    after_source_count: int | None
    after_neighbors: int | None
    shared_coverage: SharedVoxelCoverage | None = None


def _sample_rows(count: int, limit: int) -> slice | np.ndarray:
    if count <= limit:
        return slice(None)
    return np.linspace(0, count - 1, num=limit, dtype=np.intp)


def _shared_voxel_masks(
    source: np.ndarray, target: np.ndarray, voxel_size_m: float, neighbor_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("Shared voxel size must be positive and finite.")
    if index(neighbor_cells) < 0:
        raise ValueError("Shared voxel neighborhood must be nonnegative.")
    with np.errstate(over="raise", invalid="raise"):
        source_cells, source_inverse = np.unique(np.floor(source / voxel_size_m), axis=0, return_inverse=True)
        target_cells, target_inverse = np.unique(np.floor(target / voxel_size_m), axis=0, return_inverse=True)

    def supported(cells, other_cells, inverse):
        # Chebyshev distance gives the neighborhood radius in each grid axis.
        distance, _ = cKDTree(other_cells).query(cells, p=np.inf, distance_upper_bound=neighbor_cells + .5)
        return np.isfinite(distance[inverse])

    return (supported(source_cells, target_cells, source_inverse),
            supported(target_cells, source_cells, target_inverse))


def _comparison_points(
    preview: ComparisonPreview, roi: MetricROI | None, shared_voxel_m: float | None, neighbor_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, SharedVoxelCoverage | None]:
    source, target = preview.source.xyz_m, preview.target.xyz_m
    aligned = preview.aligned_source.xyz_m if preview.aligned_source is not None else None
    if shared_voxel_m is None:
        if roi is not None:
            source, target = source[roi.rows(source)], target[roi.rows(target)]
            if aligned is not None:
                aligned = aligned[roi.rows(aligned)]
        return source, target, aligned, None

    # Anchor overlap in the aligned pose and carry the selected source identities back.
    anchor = aligned if aligned is not None else source
    source_scope = roi.rows(anchor) if roi is not None else np.arange(len(anchor))
    target_scope = roi.rows(target) if roi is not None else np.arange(len(target))
    source_mask, target_mask = _shared_voxel_masks(
        anchor[source_scope], target[target_scope], shared_voxel_m, neighbor_cells,
    )
    source_rows, target_rows = source_scope[source_mask], target_scope[target_mask]
    after_rows = None
    if aligned is not None:
        after_rows = source_rows
        aligned = aligned[after_rows]
        if roi is not None:
            source_rows = source_rows[roi.rows(source[source_rows])]
    coverage = SharedVoxelCoverage(
        shared_voxel_m, neighbor_cells,
        float(source_mask.mean()) if source_mask.size else None,
        float(target_mask.mean()) if target_mask.size else None,
        source_rows, target_rows, after_rows,
    )
    return source[source_rows], target[target_rows], aligned, coverage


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
    shared_voxel_m: float | None = None, neighbor_cells: int = 1,
) -> ComparisonStatistics:
    """Compare bounded samples, selecting points in the fixed scene box for each pose."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    source_xyz, target_xyz, aligned_xyz, coverage = _comparison_points(preview, roi, shared_voxel_m, neighbor_cells)
    source = cKDTree(source_xyz[_sample_rows(len(source_xyz), max_points)])
    target = cKDTree(target_xyz[_sample_rows(len(target_xyz), max_points)])
    k = min(POINTSSIM_NEIGHBORS, source.n, target.n)
    after_count = after_k = None
    before = after = None
    with np.errstate(over="raise", invalid="raise"):
        source_features = _pointssim_geometry(source, k)
        target_features = _pointssim_geometry(target, k)
        if k:
            before = _compare_pose(source, target, source_features, target_features)
        if aligned_xyz is not None:
            aligned = cKDTree(aligned_xyz[_sample_rows(len(aligned_xyz), max_points)])
            after_count = aligned.n
            after_k = min(POINTSSIM_NEIGHBORS, after_count, target.n)
            if after_k:
                # Cropping can change which source vertices contribute to the neighborhoods.
                if roi is not None:
                    source_features = _pointssim_geometry(aligned, after_k)
                if after_k != k:
                    target_features = _pointssim_geometry(target, after_k)
                after = _compare_pose(aligned, target, source_features, target_features)
    return ComparisonStatistics(source.n, target.n, k, before, after, after_count, after_k, coverage)
