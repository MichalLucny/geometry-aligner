"""Fit a rigid alignment from corresponding landmarks in a saved scan pair."""

import argparse
import csv
from dataclasses import MISSING, fields
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .features import prepare_cloud
from .ply import PlyIdentity
from .quality import QualityPolicy, accept_pose, score_pose, validate_correspondences
from .registration import RegistrationConfig, RegistrationOutcome
from .results import publish_result, read_result
from .transform import apply_pose


PAIR_COLUMNS = ("source_x_m", "source_y_m", "source_z_m", "target_x_m", "target_y_m", "target_z_m")


def fit_point_pairs(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform from ordered, non-collinear pairs."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    validate_correspondences(source, target)
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    vt[-1] *= np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ u.T
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = target_center - rotation @ source_center
    return pose


def read_point_pairs(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if rows and tuple(cell.strip() for cell in rows[0]) == PAIR_COLUMNS:
        rows.pop(0)
    return np.asarray([[float(cell) for cell in row] for row in rows], dtype=float)


def split_point_pairs(rows) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.asarray(rows, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] != 6:
        raise ValueError("Provide six XYZ coordinates in meters per point pair.")
    return pairs[:, :3], pairs[:, 3:]


def align_saved_point_pairs(
    result_dir: Path, output_dir: Path, source_points_m: np.ndarray, target_points_m: np.ndarray,
    *, source_override: Path | None = None, target_override: Path | None = None,
) -> float:
    """Apply the landmark fit to the original source and publish a new run."""
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    start = perf_counter()
    run = read_result(result_dir)
    previous_pose = run.pose_m if run.pose_m is not None else np.eye(4)
    correction = fit_point_pairs(source_points_m, target_points_m)
    residuals = np.linalg.norm(apply_pose(source_points_m, correction) - target_points_m, axis=1)

    recorded = run.report.get("configuration")
    recorded = recorded if isinstance(recorded, dict) else {}
    settings = {field.name: recorded[field.name] for field in fields(RegistrationConfig)
                if field.name in recorded and field.default is not MISSING}
    config = RegistrationConfig(
        source_override or run.source_path, target_override or run.target_path,
        run.source_m_per_unit, run.target_m_per_unit,
        Path(recorded.get("checkpoint", "third_party/gedi/data/chkpts/3dmatch/chkpt.tar")),
        **settings,
    )
    saved_metrics = run.report["after"] or run.report["before"]
    cutoff = saved_metrics["cutoff_m"] if saved_metrics else 3 * config.voxel_size_m
    if residuals.max() > cutoff:
        raise ValueError(f"A landmark pair is more than {cutoff * 1000:g} mm apart after fitting. Check the picks.")

    paths = {"source": config.source_path, "target": config.target_path}
    identities = {role: PlyIdentity.capture(path) for role, path in paths.items()}
    for role, expected in run.report.get("scan_sha256", {}).items():
        if identities[role].sha256 != expected:
            raise ValueError(f"The {role} scan differs from the saved alignment.")
    source = prepare_cloud(config.source_path, unit_factor=config.source_m_per_unit,
                           voxel_size_m=config.voxel_size_m)
    target = prepare_cloud(config.target_path, unit_factor=config.target_m_per_unit,
                           voxel_size_m=config.voxel_size_m)

    def score(pose):
        return score_pose(source.points_m, target.points_m, pose, cutoff_m=cutoff,
                          support_voxel_m=4 * config.voxel_size_m)

    pose = correction @ previous_pose
    policy = QualityPolicy()
    after = score(pose)
    if not accept_pose(after, policy):
        raise ValueError("The landmark fit has insufficient whole-scan overlap or spatial support.")
    rmse = float(np.sqrt(np.mean(residuals**2)))
    outcome = RegistrationOutcome(
        pose_m=pose, before=score(np.eye(4)), after=after,
        quality_policy=dict(min_overlap=policy.min_overlap, min_support_voxels=policy.min_support_voxels),
        counts=dict(source_input=source.input_count, source_finite=source.finite_count,
                    target_input=target.input_count, target_finite=target.finite_count,
                    source_working=len(source.points_m), target_working=len(target.points_m)),
        source_finite_count=source.finite_count, scan_identities=identities,
        registration_seconds=perf_counter() - start, unit_selection=run.report.get("unit_selection"),
        manual_point_pairs=dict(
            base_result=str(run.result_dir),
            coordinates="Meters in the viewer before applying the manual fit",
            columns=PAIR_COLUMNS,
            pairs_m=np.column_stack((source_points_m, target_points_m)).tolist(),
            residuals_m=residuals.tolist(), pair_rmse_m=rmse,
            previous_global_metrics=run.report["after"],
        ),
    )
    publish_result(output_dir, config, outcome)
    return rmse


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="override the saved source path")
    parser.add_argument("--target", type=Path, help="override the saved reference path")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pairs", type=Path, help="CSV with source XYZ and reference XYZ in meters")
    inputs.add_argument("--pairs-json", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        rows = read_point_pairs(args.pairs) if args.pairs is not None else json.loads(args.pairs_json)
        source, target = split_point_pairs(rows)
        rmse = align_saved_point_pairs(args.result_dir, args.output_dir, source, target,
                                      source_override=args.source, target_override=args.target)
    except (OSError, ValueError, TypeError, np.linalg.LinAlgError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Manual alignment saved to {args.output_dir} · landmark RMSE {rmse * 1000:.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
