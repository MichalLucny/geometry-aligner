"""Register a pair in meters and retain diagnostics for the publication step."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ply import PlyIdentity
    from .quality import PoseMetrics
    from .solver import Pose


@dataclass(frozen=True)
class RegistrationConfig:
    """CLI settings calibrated on the V2_Trubky development fixtures."""

    source_path: Path
    target_path: Path
    source_m_per_unit: float
    target_m_per_unit: float
    checkpoint: Path
    seed: int = 42
    descriptor_batch_size: int = 64
    voxel_size_m: float = .015
    descriptor_radius_m: float = .35
    noise_bound_m: float = .035
    keypoint_cap: int = 2500
    match_tile: int = 1024

    def __post_init__(self):
        for name in ("source_path", "target_path", "checkpoint"):
            object.__setattr__(self, name, getattr(self, name).resolve())
        for name in (
            "source_m_per_unit", "target_m_per_unit", "voxel_size_m",
            "descriptor_radius_m", "noise_bound_m",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("descriptor_batch_size", "keypoint_cap", "match_tile"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")


@dataclass
class RegistrationOutcome:
    pose_m: Pose | None = None
    reasons: tuple[str, ...] = ()
    before: PoseMetrics | None = None
    after: PoseMetrics | None = None
    solver_metrics: PoseMetrics | None = None
    source_finite_count: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    quality_policy: dict[str, float | int] = field(default_factory=dict)
    refinement_selected: bool = False
    cuda_peak_allocated_bytes: int | None = None
    registration_seconds: float = 0.
    refined_metrics: PoseMetrics | None = None
    scan_identities: dict[str, PlyIdentity] = field(default_factory=dict)
    unit_selection: dict | None = None
    regional_refinement: dict | None = None


@contextmanager
def _stage(name, timings):
    start = perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.) + (perf_counter() - start)


def register_pair(config: RegistrationConfig) -> RegistrationOutcome:
    import numpy as np

    from .features import describe, mutual_matches, prepare_cloud
    from .gedi import GeDiModel
    from .ply import PlyIdentity
    from .quality import (
        QualityPolicy, UnverifiedAlignment, accept_pose, prefer_refined, score_pose,
        validate_correspondences,
    )
    from .refine import refine_pose
    from .solver import InvalidSolverPose, solve_rigid
    from .transform import apply_pose

    if not config.checkpoint.is_file():
        raise FileNotFoundError(f"GeDi checkpoint not found: {config.checkpoint}")

    start = perf_counter()
    out = RegistrationOutcome()
    timings = out.stage_seconds
    policy = QualityPolicy()
    out.quality_policy = asdict(policy)
    cutoff_m, support_voxel_m = 3 * config.voxel_size_m, 4 * config.voxel_size_m
    scan_paths = {"source": config.source_path, "target": config.target_path}

    with _stage("input_identity", timings):
        out.scan_identities = {role: PlyIdentity.capture(path) for role, path in scan_paths.items()}
    with _stage("preprocess", timings):
        source = prepare_cloud(config.source_path, unit_factor=config.source_m_per_unit,
                               voxel_size_m=config.voxel_size_m)
        target = prepare_cloud(config.target_path, unit_factor=config.target_m_per_unit,
                               voxel_size_m=config.voxel_size_m)
    timings["ply_read"] = source.ply_read_seconds + target.ply_read_seconds
    timings["preprocess"] -= timings["ply_read"]
    with _stage("input_identity", timings):
        for role, path in scan_paths.items():
            out.scan_identities[role].assert_unchanged(path)
    for role, cloud in (("source", source), ("target", target)):
        out.counts.update({
            f"{role}_input": cloud.input_count,
            f"{role}_finite": cloud.finite_count,
            f"{role}_working": len(cloud.points_m),
        })
    out.source_finite_count = source.finite_count
    xyz_source, xyz_target = source.points_m, target.points_m

    def score(pose):
        return score_pose(xyz_source, xyz_target, pose, cutoff_m=cutoff_m,
                          support_voxel_m=support_voxel_m)

    with _stage("score", timings):
        out.before = score(np.eye(4))

    try:
        if min(len(xyz_source), len(xyz_target)) < 3:
            raise UnverifiedAlignment("Too few usable points after voxel downsampling")

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GeDi requires a CUDA-enabled PyTorch installation and GPU")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _stage("gedi", timings):
            model = GeDiModel.load(config.checkpoint)
            descriptor_options = {
                "radius_m": config.descriptor_radius_m, "batch_size": config.descriptor_batch_size,
                "keypoint_cap": config.keypoint_cap, "seed": config.seed,
            }
            described_source = describe(source, model, **descriptor_options)
            described_target = describe(target, model, **descriptor_options)
            torch.cuda.synchronize()
        del model
        out.counts["source_descriptors"] = len(described_source.descriptors)
        out.counts["target_descriptors"] = len(described_target.descriptors)

        with _stage("match", timings):
            matches = mutual_matches(
                described_source.descriptors, described_target.descriptors,
                chunk_size=config.match_tile, device="cuda",
            )
            torch.cuda.synchronize()
        out.cuda_peak_allocated_bytes = torch.cuda.max_memory_allocated()
        out.counts["mutual_matches"] = len(matches)

        with _stage("screen", timings):
            matched_source = described_source.points_m[matches[:, 0]]
            matched_target = described_target.points_m[matches[:, 1]]
            validate_correspondences(matched_source, matched_target)

        def feature_support(pose, label):
            distances = np.linalg.norm(apply_pose(matched_source, pose) - matched_target, axis=1)
            inliers = distances <= config.noise_bound_m
            count = int(np.count_nonzero(inliers))
            out.counts[f"{label}_match_inliers"] = count
            if count < policy.min_match_inliers:
                return "The candidate has too few geometrically consistent feature matches"
            try:
                validate_correspondences(matched_source[inliers], matched_target[inliers])
            except UnverifiedAlignment as exc:
                return f"The candidate's feature inliers are degenerate: {exc}"
            return None

        with _stage("solve", timings):
            solver_pose = solve_rigid(matched_source, matched_target, noise_bound_m=config.noise_bound_m)
        with _stage("score", timings):
            out.solver_metrics = score(solver_pose)
            solver_failure = feature_support(solver_pose, "solver")

        with _stage("refine", timings):
            refined = refine_pose(xyz_source, xyz_target, solver_pose, voxel_size_m=config.voxel_size_m)

        with _stage("score", timings):
            if refined is not None:
                out.refined_metrics = score(refined)
                refined_failure = feature_support(refined, "refined")
                out.refinement_selected = refined_failure is None and prefer_refined(
                    out.solver_metrics, out.refined_metrics, policy,
                )
            if out.refinement_selected:
                out.pose_m, out.after = refined, out.refined_metrics
                out.counts["final_match_inliers"] = out.counts["refined_match_inliers"]
            elif solver_failure is None and accept_pose(out.solver_metrics, policy):
                out.pose_m, out.after = solver_pose, out.solver_metrics
                out.counts["final_match_inliers"] = out.counts["solver_match_inliers"]
            else:
                reason = solver_failure or (
                    "The candidate has insufficient bidirectional overlap or spatial support"
                )
                out.reasons = (
                    f"{reason}. Check the declared units and use scans with a larger shared region.",
                )
    except (UnverifiedAlignment, InvalidSolverPose) as exc:
        out.reasons = (f"{exc}. Check the declared units and scan overlap.",)

    out.registration_seconds = perf_counter() - start
    return out
