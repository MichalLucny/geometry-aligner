"""Fit a small translation using corresponding surfaces inside a selected ROI."""

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ..features import prepare_cloud
from ..ply import PlyIdentity
from ..quality import QualityPolicy, accept_pose, score_pose
from ..registration import RegistrationConfig, RegistrationOutcome
from ..results import publish_result, read_result
from ..transform import apply_pose
from .statistics import MetricROI


def refine_translation(
    source: np.ndarray, target: np.ndarray, *, cutoff_m: float,
) -> tuple[np.ndarray, float, float]:
    """Return a bounded translation and bidirectional mean distances in meters."""
    for points in (source, target):
        if len(points) < 6 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError("Select an ROI containing a shared surface with at least six points per cloud.")
    target_tree, source_tree = cKDTree(target), cKDTree(source)

    def matches(delta):
        return target_tree.query(source + delta), source_tree.query(target - delta)

    def distance(forward, reverse):
        return float((forward.mean() + reverse.mean()) / 2)

    policy = QualityPolicy()
    (forward, _), (reverse, _) = matches(np.zeros(3))
    if min(np.mean(forward <= cutoff_m), np.mean(reverse <= cutoff_m)) < policy.min_overlap:
        raise ValueError("The ROI has too little shared geometry within the saved run's cutoff.")
    before = distance(forward, reverse)
    centers = [np.quantile(cloud, [.025, .975], axis=0).mean(axis=0) for cloud in (source, target)]
    start = centers[1] - centers[0]
    best, after = np.zeros(3), before
    for initial in (np.zeros(3), start):
        delta = initial
        for _ in range(60):
            if np.linalg.norm(delta) > cutoff_m:
                break
            (forward, nearest_target), (reverse, nearest_source) = matches(delta)
            error = distance(forward, reverse)
            if error < after:
                best, after = delta, error
            step = ((target[nearest_target] - source - delta).mean(axis=0)
                    + (target - source[nearest_source] - delta).mean(axis=0)) / 2
            if np.linalg.norm(step) <= 1e-5:
                break
            delta = delta + step
    if after >= before - 1e-6:
        raise ValueError("A translation within the saved run's cutoff did not improve the ROI.")
    return best, before, after


def refine_saved_region(
    result_dir: Path, output_dir: Path, roi: MetricROI, *, source: Path, target: Path,
) -> None:
    start = perf_counter()
    run = read_result(result_dir)
    if run.pose_m is None or run.report["after"] is None:
        raise ValueError("Open an accepted alignment before refining an ROI.")

    recorded = run.report.get("configuration", {})
    if not isinstance(recorded, dict):
        raise ValueError("The saved registration configuration must be a JSON object.")
    checkpoint = Path(recorded.get("checkpoint", "third_party/gedi/data/chkpts/3dmatch/chkpt.tar"))
    options = {field.name: recorded[field.name] for field in fields(RegistrationConfig)
               if field.name in recorded and field.name not in {"checkpoint", "source_path", "target_path",
                                                                 "source_m_per_unit", "target_m_per_unit"}}
    config = RegistrationConfig(source, target, run.source_m_per_unit, run.target_m_per_unit,
                                checkpoint, **options)
    identities = {role: PlyIdentity.capture(path)
                  for role, path in (("source", config.source_path), ("target", config.target_path))}
    for role, expected in run.report.get("scan_sha256", {}).items():
        if identities[role].sha256 != expected:
            raise ValueError(f"The {role} scan differs from the saved alignment.")

    cutoff = run.report["after"]["cutoff_m"]
    def source_aligned(points):
        return apply_pose(points, run.pose_m)

    def local_points(path, factor, map_points):
        def select(points):
            return points[roi.rows(map_points(points))]

        cloud = prepare_cloud(path, unit_factor=factor, voxel_size_m=config.voxel_size_m / 4, select=select)
        points = cloud.points_m
        if len(points) > 50_000:
            points = points[np.linspace(0, len(points) - 1, 50_000, dtype=int)]
        return map_points(points)

    local_source = local_points(config.source_path, config.source_m_per_unit, source_aligned)
    local_target = local_points(config.target_path, config.target_m_per_unit, lambda points: points)
    delta, local_before, local_after = refine_translation(local_source, local_target, cutoff_m=cutoff)

    source_cloud = prepare_cloud(config.source_path, unit_factor=config.source_m_per_unit,
                                 voxel_size_m=config.voxel_size_m)
    target_cloud = prepare_cloud(config.target_path, unit_factor=config.target_m_per_unit,
                                 voxel_size_m=config.voxel_size_m)

    def score(pose):
        return score_pose(source_cloud.points_m, target_cloud.points_m, pose, cutoff_m=cutoff,
                          support_voxel_m=4 * config.voxel_size_m)

    pose = run.pose_m.copy()
    pose[:3, 3] += delta
    policy = QualityPolicy()
    after = score(pose)
    if not accept_pose(after, policy):
        raise ValueError("The ROI improved, but the corrected pose lacks sufficient whole-scan overlap.")
    outcome = RegistrationOutcome(
        pose_m=pose, before=score(np.eye(4)), after=after, refined_metrics=after,
        quality_policy=dict(min_overlap=policy.min_overlap, min_support_voxels=policy.min_support_voxels),
        counts=dict(source_input=source_cloud.input_count, source_finite=source_cloud.finite_count,
                    target_input=target_cloud.input_count, target_finite=target_cloud.finite_count,
                    source_working=len(source_cloud.points_m), target_working=len(target_cloud.points_m)),
        source_finite_count=source_cloud.finite_count, scan_identities=identities,
        refinement_selected=True, registration_seconds=perf_counter() - start,
        unit_selection=run.report.get("unit_selection"),
        regional_refinement=dict(
            base_result=str(run.result_dir), roi=asdict(roi), translation_m=delta.tolist(),
            mean_before_m=local_before, mean_after_m=local_after,
            source_points=len(local_source), target_points=len(local_target),
            previous_global_metrics=run.report["after"],
        ),
    )
    publish_result(output_dir, config, outcome)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("result-dir", "output-dir", "source", "target"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--roi", required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.roi)
        roi = MetricROI.from_dict(data)
        refine_saved_region(args.result_dir, args.output_dir, roi, source=args.source, target=args.target)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
