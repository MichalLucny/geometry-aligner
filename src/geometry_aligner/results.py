"""Publish complete runs and read their metadata without registration backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .ply import PlyIdentity, read_header, write_aligned_ply
from .transform import input_unit_pose

if TYPE_CHECKING:
    from .registration import RegistrationConfig, RegistrationOutcome


_METRIC_MATRIX = "T_source_m_to_target_m"
_INPUT_MATRIX = "T_source_input_to_target_input"


@dataclass(frozen=True)
class SavedRun:
    result_dir: Path
    status: str
    reasons: tuple[str, ...]
    source_path: Path
    target_path: Path
    source_m_per_unit: float
    target_m_per_unit: float
    report: dict
    pose_m: np.ndarray | None = None
    pose_input_units: np.ndarray | None = None

    @property
    def aligned_source_path(self) -> Path | None:
        return self.result_dir / "aligned_source.ply" if self.status == "accepted" else None


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def _peak_working_set() -> int | None:
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset
    return None


def publish_result(
    output_dir: Path, config: RegistrationConfig, outcome: RegistrationOutcome,
) -> None:
    """Stage artifacts beside the destination and atomically rename on Windows."""
    start = perf_counter()
    output_dir = Path(os.path.abspath(output_dir))
    if os.path.lexists(output_dir):
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    config_data = asdict(config)
    scan_metadata = {
        "source_path": str(config_data.pop("source_path")),
        "target_path": str(config_data.pop("target_path")),
        "source_m_per_unit": config_data.pop("source_m_per_unit"),
        "target_m_per_unit": config_data.pop("target_m_per_unit"),
    }
    config_data["checkpoint"] = str(config_data["checkpoint"])
    accepted = outcome.pose_m is not None
    timings = dict(outcome.stage_seconds)
    scan_paths = {"source": config.source_path, "target": config.target_path}
    identity_start = perf_counter()
    identities = outcome.scan_identities or {
        role: PlyIdentity.capture(path) for role, path in scan_paths.items()
    }
    for role, path in scan_paths.items():
        identities[role].assert_unchanged(path)
    timings["input_identity"] = timings.get("input_identity", 0.) + (perf_counter() - identity_start)

    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp:
        stage = Path(temp)
        if accepted:
            export_start = perf_counter()
            pose_input = input_unit_pose(
                outcome.pose_m, config.source_m_per_unit, config.target_m_per_unit,
            )
            _write_json(stage / "transform.json", {
                **scan_metadata,
                "matrix_conventions": "Row-major 4x4 matrices acting on homogeneous column vectors.",
                _METRIC_MATRIX: outcome.pose_m.tolist(),
                _INPUT_MATRIX: pose_input.tolist(),
            })
            write_aligned_ply(
                config.source_path, stage / "aligned_source.ply", pose_input,
                finite_count=outcome.source_finite_count,
            )
            timings["export"] = perf_counter() - export_start

        report = {
            **scan_metadata,
            "scan_sha256": {role: identity.sha256 for role, identity in identities.items()},
            "status": "accepted" if accepted else "unverified",
            "reasons": list(outcome.reasons),
            "configuration": config_data,
            "quality_policy": outcome.quality_policy,
            "counts": outcome.counts,
            "before": asdict(outcome.before) if outcome.before is not None else None,
            "solver_metrics": asdict(outcome.solver_metrics) if outcome.solver_metrics is not None else None,
            "refined_metrics": asdict(outcome.refined_metrics) if outcome.refined_metrics is not None else None,
            "after": asdict(outcome.after) if accepted and outcome.after is not None else None,
            "refinement_selected": outcome.refinement_selected,
            "stage_seconds": timings,
            "process_peak_working_set_bytes": _peak_working_set(),
            "cuda_peak_allocated_bytes": outcome.cuda_peak_allocated_bytes,
            "elapsed_seconds": outcome.registration_seconds + (perf_counter() - start),
        }
        if outcome.unit_selection is not None:
            report["unit_selection"] = outcome.unit_selection
        if outcome.regional_refinement is not None:
            report["regional_refinement"] = outcome.regional_refinement
        _write_json(stage / "report.json", report)
        for role, path in scan_paths.items():
            identities[role].assert_unchanged(path)
        try:
            stage.rename(output_dir)
        except OSError as exc:
            if os.path.lexists(output_dir):
                raise FileExistsError(f"output directory already exists: {output_dir}") from exc
            raise


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite JSON value: {value}")
    return number


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        data = json.load(file, parse_float=_finite_float, parse_constant=_finite_float)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return data


def _scan_metadata(data: dict) -> tuple[Path, Path, float, float]:
    source, target = (Path(data[name]) for name in ("source_path", "target_path"))
    if not source.is_absolute() or not target.is_absolute():
        raise ValueError("scan paths must be absolute")
    units = data["source_m_per_unit"], data["target_m_per_unit"]
    if any(type(unit) not in (int, float) or not math.isfinite(unit) or unit <= 0 for unit in units):
        raise ValueError("scan unit factors must be positive finite numbers")
    return source, target, *units


def _validate_metrics(group: object) -> None:
    if group is None:
        return
    if not isinstance(group, dict):
        raise ValueError("metrics must be a JSON object or null")
    for key in ("source_overlap", "target_overlap"):
        if type(group[key]) not in (int, float) or not 0 <= group[key] <= 1:
            raise ValueError(f"{key} must be a fraction from zero to one")
    for key in ("source_support_voxels", "target_support_voxels"):
        if type(group[key]) is not int or group[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(group["cutoff_m"]) not in (int, float) or group["cutoff_m"] <= 0:
        raise ValueError("cutoff_m must be positive")
    for key in ("rmse_m", "median_m"):
        value = group[key]
        if value is not None and (type(value) not in (int, float) or value < 0):
            raise ValueError(f"{key} must be a nonnegative distance or null")


def _read_matrix(data: dict, key: str) -> np.ndarray:
    values = np.asarray(data[key])
    if values.shape != (4, 4) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{key} must be a finite 4x4 numeric matrix")
    values = values.astype(np.float64)
    if not np.allclose(values[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError(f"{key} must have a homogeneous last row")
    return values


def _validate_scan_records(report: dict) -> None:
    if "scan_sha256" in report:
        hashes = report["scan_sha256"]
        if (not isinstance(hashes, dict) or set(hashes) != {"source", "target"}
                or not all(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
                           for digest in hashes.values())):
            raise ValueError("scan_sha256 must contain a valid SHA-256 for each input")
    counts = report.get("counts", {})
    if not isinstance(counts, dict):
        raise ValueError("counts must be a JSON object")
    for role in ("source", "target"):
        for kind in ("input", "finite"):
            key = f"{role}_{kind}"
            if key in counts and (type(counts[key]) is not int or counts[key] < 0):
                raise ValueError(f"{key} must be a nonnegative integer")


def _validate_aligned_export(path: Path, expected_count: int | None) -> None:
    try:
        header = read_header(path)
        if expected_count is not None and header.vertex_count != expected_count:
            raise ValueError("aligned vertex count does not match source_finite")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def read_result(result_dir: Path) -> SavedRun:
    """Load report and transform metadata, leaving scan files for the viewer."""
    result_dir = result_dir.resolve()
    try:
        report = _read_json(result_dir / "report.json")
        status, reasons = report["status"], report["reasons"]
        if status not in ("accepted", "unverified"):
            raise ValueError("invalid run status")
        if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
            raise ValueError("reasons must be a list of strings")
        scan_metadata = _scan_metadata(report)
        _validate_scan_records(report)
        _validate_metrics(report["before"])
        _validate_metrics(report["after"])

        pose_m = pose_input = None
        if status == "accepted":
            _validate_aligned_export(result_dir / "aligned_source.ply", report.get("counts", {}).get("source_finite"))
            transform = _read_json(result_dir / "transform.json")
            if _scan_metadata(transform) != scan_metadata:
                raise ValueError("report and transform scan metadata disagree")
            pose_m = _read_matrix(transform, _METRIC_MATRIX)
            pose_input = _read_matrix(transform, _INPUT_MATRIX)
            rotation = pose_m[:3, :3]
            if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
                    or not math.isclose(np.linalg.det(rotation), 1, abs_tol=1e-6, rel_tol=0)):
                raise ValueError("the metric matrix must be rigid")
            if not np.allclose(pose_input, input_unit_pose(pose_m, *scan_metadata[2:]),
                               atol=1e-10, rtol=1e-10):
                raise ValueError("the input-unit matrix disagrees with the metric matrix")
        elif report["after"] is not None:
            raise ValueError("unverified runs cannot contain after metrics")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid saved run at {result_dir}: {exc}") from exc
    return SavedRun(result_dir, status, tuple(reasons), *scan_metadata, report, pose_m, pose_input)
