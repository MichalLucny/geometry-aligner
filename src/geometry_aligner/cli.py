"""Command-line entry point for one source and target pair."""

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys
from time import perf_counter

from .quality import QualityPolicy
from .registration import RegistrationConfig


class _UsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


def _unit(text):
    if text.casefold() == "auto":
        return None
    from .transform import meters_per_unit

    try:
        return meters_per_unit(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(
        prog="python -m geometry_aligner",
        description="Register one pair of binary RGB PLY point clouds.",
        epilog=f"Acceptance requires at least {QualityPolicy.min_overlap:.0%} overlap and "
        f"{QualityPolicy.min_support_voxels} occupied inlier support voxels per cloud, and "
        f"{QualityPolicy.min_match_inliers} mutual matches within the TEASER++ noise bound.",
    )
    parser.add_argument("--source", required=True, type=Path, help="source RGB PLY")
    parser.add_argument("--target", required=True, type=Path, help="target RGB PLY")
    for role in ("source", "target"):
        parser.add_argument(
            f"--{role}-unit", type=_unit, metavar="UNIT",
            help="auto (default), m, mm, or a positive finite meters-per-input-unit factor",
        )
    parser.add_argument("--output-dir", required=True, type=Path, help="new result directory")
    parser.add_argument(
        "--checkpoint", type=Path,
        help="GeDi 3DMatch checkpoint (default: GEOMETRY_ALIGNER_GEDI_CHECKPOINT)",
    )
    parser.add_argument("--seed", type=int, default=RegistrationConfig.seed,
                        help="sampling seed (default: %(default)s)")
    parser.add_argument("--descriptor-batch-size", type=int, default=RegistrationConfig.descriptor_batch_size,
                        help="CUDA descriptor batch size (default: %(default)s)")
    parser.add_argument("--keypoint-cap", type=int, default=RegistrationConfig.keypoint_cap,
                        help="maximum descriptor keypoints per cloud (default: %(default)s)")
    parser.add_argument("--voxel-size", type=float, default=RegistrationConfig.voxel_size_m, metavar="METERS",
                        help="working voxel size in meters (default: %(default)s)")
    parser.add_argument("--descriptor-radius", type=float, default=RegistrationConfig.descriptor_radius_m,
                        metavar="METERS",
                        help="GeDi neighborhood radius in meters (default: %(default)s)")
    parser.add_argument("--noise-bound", type=float, default=RegistrationConfig.noise_bound_m, metavar="METERS",
                        help="TEASER++ noise bound in meters (default: %(default)s)")

    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        return int(exc.code)

    try:
        if os.path.lexists(args.output_dir):
            raise FileExistsError(f"output directory already exists: {args.output_dir}")
        checkpoint = args.checkpoint or os.environ.get("GEOMETRY_ALIGNER_GEDI_CHECKPOINT")
        if not checkpoint:
            raise ValueError("specify --checkpoint or set GEOMETRY_ALIGNER_GEDI_CHECKPOINT")

        from .registration import register_pair
        from .results import publish_result
        from .units import unit_candidates

        automatic = args.source_unit is None or args.target_unit is None
        start = perf_counter()
        candidates = unit_candidates(args.source, args.target, args.source_unit, args.target_unit)
        attempts = []
        selected = None
        for source_factor, target_factor in candidates:
            config = RegistrationConfig(
                args.source, args.target, source_factor, target_factor, Path(checkpoint),
                seed=args.seed, descriptor_batch_size=args.descriptor_batch_size,
                voxel_size_m=args.voxel_size, descriptor_radius_m=args.descriptor_radius,
                noise_bound_m=args.noise_bound, keypoint_cap=args.keypoint_cap,
            )
            outcome = register_pair(config)
            accepted = outcome.pose_m is not None
            attempts.append({
                "source_m_per_unit": source_factor, "target_m_per_unit": target_factor,
                "status": "accepted" if accepted else "unverified",
                "reasons": list(outcome.reasons),
            })
            if selected is None or accepted:
                selected = config, outcome
            if accepted:
                break

        config, outcome = selected
        if automatic:
            outcome.unit_selection = {
                "source": "automatic" if args.source_unit is None else "explicit",
                "target": "automatic" if args.target_unit is None else "explicit",
                "attempts": attempts,
            }
            elapsed = perf_counter() - start
            outcome.stage_seconds["unit_selection"] = max(0., elapsed - outcome.registration_seconds)
            outcome.registration_seconds = elapsed
        publish_result(args.output_dir, config, outcome)
        if automatic:
            label = "Accepted units" if outcome.pose_m is not None else "Unverified units"
            print(f"{label} (meters per input unit): source={config.source_m_per_unit:g}, "
                  f"target={config.target_m_per_unit:g}")
    except Exception as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 1
    return 0 if outcome.pose_m is not None else 2
