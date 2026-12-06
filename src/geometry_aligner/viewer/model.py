"""Read-only, bounded sampling and pose application for saved-run previews."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..ply import PlyIdentity, iter_vertex_blocks, read_header
from ..results import SavedRun
from ..transform import apply_pose


class ScanPreviewError(ValueError):
    def __init__(self, scan: str, path: Path, detail: str):
        self.scan = scan
        self.path = path
        super().__init__(detail)


class MissingScanError(ScanPreviewError):
    def __init__(self, scan: str, path: Path):
        super().__init__(scan, path, f"Missing {scan} scan: {path}")


@dataclass(frozen=True)
class CloudSample:
    path: Path
    indices: np.ndarray
    xyz_m: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class ComparisonPreview:
    run: SavedRun
    source: CloudSample
    target: CloudSample
    aligned_source: CloudSample | None
    warnings: tuple[str, ...] = ()


def _finite_blocks(path: Path):
    for block in iter_vertex_blocks(path):
        keep = np.flatnonzero(np.isfinite(block.xyz).all(axis=1))
        if keep.size:
            yield keep + block.first_index, block.xyz[keep], block.rgb[keep]


def _grid_shape(span: np.ndarray, limit: int) -> np.ndarray:
    shape = np.ones(3, dtype=np.int64)
    if span.any():
        # Split the widest current cell dimension first, including on flat scans.
        while shape.prod() <= limit // 2:
            shape[np.argmax(span / shape)] *= 2
    return shape


def _spatial_sample(path: Path, limit: int):
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    finite_count = 0
    for _, xyz, _ in _finite_blocks(path):
        finite_count += len(xyz)
        # Halving before subtraction avoids overflow for finite double inputs.
        lower = np.minimum(lower, xyz.min(axis=0) / 2)
        upper = np.maximum(upper, xyz.max(axis=0) / 2)
    if finite_count <= limit:
        return _all_finite(path), finite_count

    span = upper - lower
    shape = _grid_shape(span, limit)
    cell_count = shape.prod()
    indices = np.full(cell_count + limit, -1, dtype=np.int64)
    points = np.empty((len(indices), 3), dtype=np.float64)
    colors = np.empty((len(indices), 3), dtype=np.uint8)
    # Keep one vertex per occupied cell and fill the remaining budget with an
    # even sample of file-order ranks. Thin surfaces occupy few 3D cells.
    ranks = np.linspace(0, finite_count, limit, endpoint=False, dtype=np.int64)
    span_safe = np.where(span > 0, span, 1)
    offset = 0
    for block_indices, xyz, rgb in _finite_blocks(path):
        fraction = (xyz / 2 - lower) / span_safe
        cells = np.minimum((fraction * shape).astype(np.int64), shape - 1)
        cell_ids = np.ravel_multi_index(cells.T, shape)
        available = np.flatnonzero(indices[cell_ids] < 0)
        slots, first = np.unique(cell_ids[available], return_index=True)
        rows = available[first]
        indices[slots], points[slots], colors[slots] = block_indices[rows], xyz[rows], rgb[rows]

        lo, hi = np.searchsorted(ranks, [offset, offset + len(xyz)])
        rows = ranks[lo:hi] - offset
        fill = slice(cell_count + lo, cell_count + hi)
        indices[fill], points[fill], colors[fill] = block_indices[rows], xyz[rows], rgb[rows]
        offset += len(xyz)

    spatial = np.flatnonzero(indices[:cell_count] >= 0)
    candidates = np.flatnonzero(~np.isin(indices[cell_count:], indices[spatial])) + cell_count
    fill_ranks = np.linspace(0, len(candidates), limit - len(spatial), endpoint=False, dtype=np.int64)
    keep = np.concatenate((spatial, candidates[fill_ranks]))
    keep = keep[np.argsort(indices[keep])]
    return (indices[keep], points[keep], colors[keep]), finite_count


def _all_finite(path: Path):
    blocks = list(_finite_blocks(path))
    if blocks:
        return tuple(np.concatenate(parts) for parts in zip(*blocks))
    return np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)


def _sample_cloud(run: SavedRun, scan: str, override: Path | None, limit: int) -> CloudSample:
    path = override if override is not None else getattr(run, f"{scan}_path")
    factor = getattr(run, f"{scan}_m_per_unit")
    counts = run.report.get("counts", {})
    expected_hash = run.report.get("scan_sha256", {}).get(scan)
    try:
        identity = None
        if expected_hash is not None:
            identity = PlyIdentity.capture(path)
            if identity.sha256 != expected_hash:
                raise ValueError("scan content does not match the saved SHA-256")
        count = read_header(path).vertex_count
        if count != counts.get(f"{scan}_input", count):
            raise ValueError("vertex count does not match the saved report")
        if count > limit:
            (indices, xyz, rgb), finite_count = _spatial_sample(path, limit)
        else:
            indices, xyz, rgb = _all_finite(path)
            finite_count = len(indices)
        if finite_count != counts.get(f"{scan}_finite", finite_count):
            raise ValueError("finite vertex count does not match the saved report")
        if identity is not None:
            identity.assert_unchanged(path)
        with np.errstate(over="raise"):
            return CloudSample(path, indices, xyz * factor, rgb)
    except FileNotFoundError as exc:
        raise MissingScanError(scan, path) from exc
    except (OSError, ValueError, FloatingPointError) as exc:
        raise ScanPreviewError(scan, path, f"Cannot preview {scan} scan {path}: {exc}") from exc


def load_preview(
    run: SavedRun,
    *,
    max_points_per_cloud: int = 500_000,
    source_override: Path | None = None,
    target_override: Path | None = None,
) -> ComparisonPreview:
    """Sample each original PLY and reuse its identities for the aligned view."""
    if max_points_per_cloud < 1:
        raise ValueError("max_points_per_cloud must be positive")
    source = _sample_cloud(run, "source", source_override, max_points_per_cloud)
    target = _sample_cloud(run, "target", target_override, max_points_per_cloud)
    warnings = ()
    if "scan_sha256" not in run.report:
        warnings = tuple(
            f"Relinked {scan} scan identity could not be verified using this older report."
            for scan, override in (("source", source_override), ("target", target_override))
            if override is not None
        )
    aligned_source = None
    if run.status == "accepted" and run.pose_m is not None:
        with np.errstate(over="raise", invalid="raise"):
            aligned_source = replace(source, xyz_m=apply_pose(source.xyz_m, run.pose_m))
    return ComparisonPreview(run, source, target, aligned_source, warnings)
