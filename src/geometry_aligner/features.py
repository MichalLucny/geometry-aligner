"""Prepare metric point clouds and find mutual GeDi descriptor matches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .gedi import canonicalize_patches
from .ply import iter_vertex_blocks

if TYPE_CHECKING:
    import torch

    from .gedi import GeDiModel


LRF_SAMPLE_COUNT = 4000
PATCH_SAMPLE_COUNT = 512
DESCRIPTOR_SIZE = 32


@dataclass(frozen=True)
class WorkingCloud:
    points_m: NDArray[np.float64]
    input_count: int
    finite_count: int
    ply_read_seconds: float = 0.


@dataclass(frozen=True)
class DescribedCloud:
    points_m: NDArray[np.float64]
    descriptors: NDArray[np.float32]


def prepare_cloud(
    path: Path, *, unit_factor: float, voxel_size_m: float,
    select: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> WorkingCloud:
    """Stream points into metric voxels and return their centroids in voxel order."""
    if not np.isfinite(unit_factor) or unit_factor <= 0:
        raise ValueError("unit_factor must be positive and finite")
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be positive and finite")

    voxels: dict[tuple[float, float, float], tuple[NDArray[np.float64], int]] = {}
    input_count = finite_count = 0
    ply_read_seconds = 0.
    blocks = iter_vertex_blocks(path)
    while True:
        start = perf_counter()
        block = next(blocks, None)
        ply_read_seconds += perf_counter() - start
        if block is None:
            break
        input_count += len(block.xyz)
        finite = block.xyz[np.isfinite(block.xyz).all(axis=1)]
        finite_count += len(finite)
        if not len(finite):
            continue

        with np.errstate(over="ignore"):
            xyz = finite * unit_factor
            if select is not None:
                xyz = select(xyz)
            if not len(xyz):
                continue
            keys = np.floor(xyz / voxel_size_m)
        if not np.isfinite(keys).all():
            raise ValueError("coordinates exceed the metric voxel range")

        order = np.lexsort(keys.T[::-1])
        keys = keys[order]
        starts = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1]
        totals = np.add.reduceat(xyz[order], starts, axis=0)
        counts = np.diff(starts, append=len(xyz))
        for key, total, count in zip(keys[starts], totals, counts, strict=True):
            index = tuple(key)
            previous = voxels.get(index)
            if previous is not None:
                total = total + previous[0]
                count = count + previous[1]
            voxels[index] = (total.copy(), count)

    points_m = np.empty((len(voxels), 3), dtype=np.float64)
    for row, index in enumerate(sorted(voxels)):
        total, count = voxels[index]
        points_m[row] = total / count
    if not np.isfinite(points_m).all():
        raise ValueError("coordinates exceed the metric centroid range")
    return WorkingCloud(points_m, input_count, finite_count, ply_read_seconds)


def _sample_neighborhood(
    offsets: NDArray[np.float64], rng: np.random.Generator
) -> NDArray[np.float32] | None:
    if len(offsets) < 4 or not np.isfinite(offsets).all():
        return None
    if len(offsets) >= LRF_SAMPLE_COUNT:
        offsets = offsets[rng.choice(len(offsets), LRF_SAMPLE_COUNT, replace=False)]
    if np.linalg.matrix_rank(offsets - offsets.mean(axis=0)) < 3:
        return None
    if len(offsets) < LRF_SAMPLE_COUNT:
        repeats = rng.choice(len(offsets), LRF_SAMPLE_COUNT - len(offsets), replace=True)
        offsets = np.concatenate((offsets, offsets[repeats]))
    return offsets.T.astype(np.float32)


def describe(
    cloud: WorkingCloud,
    model: GeDiModel,
    *,
    radius_m: float,
    batch_size: int,
    keypoint_cap: int,
    seed: int,
) -> DescribedCloud:
    """Describe a seeded sample of occupied voxels, preserving valid row correspondence."""
    from scipy.spatial import cKDTree

    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive and finite")
    if batch_size <= 0 or keypoint_cap <= 0:
        raise ValueError("batch_size and keypoint_cap must be positive")

    xyz = cloud.points_m[np.isfinite(cloud.points_m).all(axis=1)]
    if not len(xyz):
        return DescribedCloud(xyz, np.empty((0, DESCRIPTOR_SIZE), dtype=np.float32))

    rng = np.random.default_rng(seed)
    keypoints = xyz
    if len(xyz) > keypoint_cap:
        selected = rng.choice(len(xyz), keypoint_cap, replace=False)
        keypoints = xyz[np.sort(selected)]
    tree = cKDTree(xyz)
    point_batches, descriptor_batches = [], []

    for start in range(0, len(keypoints), batch_size):
        centers = keypoints[start : start + batch_size]
        neighbors = tree.query_ball_point(centers, radius_m, return_sorted=True)
        sampled, samples_for_model, rows = [], [], []
        for row, (center, indices) in enumerate(zip(centers, neighbors, strict=True)):
            offsets = (xyz[indices] - center) / radius_m
            neighborhood = _sample_neighborhood(offsets, rng)
            if neighborhood is not None:
                sampled.append(neighborhood)
                samples_for_model.append(rng.choice(LRF_SAMPLE_COUNT, PATCH_SAMPLE_COUNT, replace=False))
                rows.append(row)
        if not rows:
            continue

        patches = canonicalize_patches(np.stack(sampled), np.stack(samples_for_model))
        valid = np.isfinite(patches).all(axis=(1, 2))
        if not valid.any():
            continue
        descriptors = model.describe_patches(patches[valid])
        norms = np.linalg.norm(descriptors, axis=1)
        usable = np.isfinite(norms) & (norms > 0)
        point_batches.append(centers[np.asarray(rows)[valid][usable]])
        descriptor_batches.append(descriptors[usable] / norms[usable, None])

    if not descriptor_batches:
        return DescribedCloud(xyz[:0], np.empty((0, DESCRIPTOR_SIZE), dtype=np.float32))
    return DescribedCloud(np.concatenate(point_batches), np.concatenate(descriptor_batches))


def _nearest_indices(
    queries: torch.Tensor, candidates: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    import torch

    nearest = torch.empty(len(queries), dtype=torch.long, device=queries.device)
    for i, block in enumerate(queries.split(chunk_size)):
        best_distance = torch.full((len(block),), torch.inf, dtype=queries.dtype, device=queries.device)
        best_index = torch.zeros(len(block), dtype=torch.long, device=queries.device)
        for j, candidate_block in enumerate(candidates.split(chunk_size)):
            # Use the same distance kernel for all chunk sizes, including the final tile.
            distances = torch.cdist(block, candidate_block, compute_mode="donot_use_mm_for_euclid_dist")
            local_distance, local_index = distances.min(dim=1)
            better = local_distance < best_distance
            best_distance = torch.where(better, local_distance, best_distance)
            best_index = torch.where(better, j * chunk_size + local_index, best_index)
        nearest[i * chunk_size : i * chunk_size + len(block)] = best_index
    return nearest


def mutual_matches(
    source_desc: np.ndarray, target_desc: np.ndarray, *, chunk_size: int, device: str
) -> NDArray[np.int64]:
    """Return reciprocal Euclidean nearest neighbors, resolving ties to the lower index."""
    import torch

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if source_desc.ndim != 2 or target_desc.ndim != 2 or source_desc.shape[1] != target_desc.shape[1]:
        raise ValueError("descriptor arrays must be two-dimensional with matching column counts")
    if not len(source_desc) or not len(target_desc):
        return np.empty((0, 2), dtype=np.int64)
    if not np.isfinite(source_desc).all() or not np.isfinite(target_desc).all():
        raise ValueError("descriptors must be finite")

    dtype = np.result_type(source_desc.dtype, target_desc.dtype, np.float32)
    with torch.inference_mode():
        source = torch.as_tensor(np.ascontiguousarray(source_desc, dtype=dtype), device=device)
        target = torch.as_tensor(np.ascontiguousarray(target_desc, dtype=dtype), device=device)
        forward = _nearest_indices(source, target, chunk_size)
        backward = _nearest_indices(target, source, chunk_size)
        source_rows = torch.arange(len(source), device=source.device)
        mutual = backward[forward] == source_rows
        return torch.stack((source_rows[mutual], forward[mutual]), dim=1).cpu().numpy()
