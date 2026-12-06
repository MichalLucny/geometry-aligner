"""Bidirectional geometric scoring and the calibrated acceptance policy."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .solver import Points, Pose


class UnverifiedAlignment(ValueError):
    """Correspondences cannot establish a nondegenerate rigid alignment."""


@dataclass(frozen=True)
class PoseMetrics:
    source_overlap: float
    target_overlap: float
    rmse_m: float | None
    median_m: float | None
    cutoff_m: float
    source_support_voxels: int
    target_support_voxels: int


@dataclass(frozen=True)
class QualityPolicy:
    """Minimum bidirectional geometry and matched-feature support."""
    min_overlap: float = 0.20
    min_support_voxels: int = 3
    min_match_inliers: int = 8


def _points(points: Points) -> Points:
    import numpy as np

    result = np.asarray(points, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError('points must be a finite Nx3 array')
    return result


def _pose(pose: Pose) -> Pose:
    import numpy as np

    result = np.asarray(pose, dtype=np.float64)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
        or not np.allclose(result[3], [0, 0, 0, 1], rtol=0, atol=1e-6)
        or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), rtol=0, atol=1e-6)
        or not np.isclose(np.linalg.det(result[:3, :3]), 1, rtol=0, atol=1e-6)):
        raise ValueError('pose must be a finite rigid 4x4 transform')
    return result


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')


def validate_correspondences(source: Points, target: Points) -> None:
    import numpy as np

    src, dst = _points(source), _points(target)
    if src.shape != dst.shape:
        raise ValueError('correspondence arrays must have matching shapes')
    if len(src) < 3 or any(np.linalg.matrix_rank(p - p.mean(axis=0)) < 2 for p in (src, dst)):
        raise UnverifiedAlignment('at least three non-collinear pairs are required')


def score_pose(source: Points, target: Points, pose: Pose, *, cutoff_m: float, support_voxel_m: float) -> PoseMetrics:
    import numpy as np
    from scipy.spatial import cKDTree

    from .transform import apply_pose

    src, dst, transform = _points(source), _points(target), _pose(pose)
    _positive(cutoff_m, 'cutoff_m')
    _positive(support_voxel_m, 'support_voxel_m')
    src = apply_pose(src, transform)
    if len(src) and len(dst):
        src_d = cKDTree(dst).query(src)[0]
        dst_d = cKDTree(src).query(dst)[0]
    else:
        src_d, dst_d = np.full(len(src), np.inf), np.full(len(dst), np.inf)
    src_in, dst_in = src_d <= cutoff_m, dst_d <= cutoff_m
    residuals = np.concatenate((src_d[src_in], dst_d[dst_in]))
    def support(points: Points) -> int:
        return len(np.unique(np.floor(points / support_voxel_m), axis=0))
    return PoseMetrics(
        float(src_in.mean()) if len(src) else 0., float(dst_in.mean()) if len(dst) else 0.,
        float(np.sqrt(np.mean(residuals**2))) if len(residuals) else None,
        float(np.median(residuals)) if len(residuals) else None, float(cutoff_m),
        support(src[src_in]), support(dst[dst_in]))


def accept_pose(metrics: PoseMetrics, policy: QualityPolicy) -> bool:
    return (metrics.rmse_m is not None and metrics.median_m is not None
            and metrics.source_overlap >= policy.min_overlap and metrics.target_overlap >= policy.min_overlap
            and metrics.source_support_voxels >= policy.min_support_voxels
            and metrics.target_support_voxels >= policy.min_support_voxels)


def prefer_refined(solver: PoseMetrics, refined: PoseMetrics, policy: QualityPolicy) -> bool:
    if solver.cutoff_m != refined.cutoff_m:
        raise ValueError('scores must use the same cutoff')
    if not accept_pose(refined, policy):
        return False
    if solver.rmse_m is None:
        return True
    return (refined.source_overlap >= solver.source_overlap
            and refined.target_overlap >= solver.target_overlap
            and refined.rmse_m < solver.rmse_m)
