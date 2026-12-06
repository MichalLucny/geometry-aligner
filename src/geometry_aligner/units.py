"""Propose input-unit factors for the existing rigid registration checks."""

import math
from pathlib import Path

import numpy as np

from .ply import read_header


_SCANNER_UNITS = {"photoneo": .001, "lucid": 1., "lumotive": 1.}
_SAMPLE_COUNT = 2048
# Separate the usual meter and millimeter ranges for room-sized scans.
_MILLIMETER_RADIUS = math.sqrt(1000.)


def _scanner(path: Path) -> str:
    return path.stem.rsplit("_", 1)[-1].casefold()


def _sample_radius(path: Path) -> float | None:
    header = read_header(path)
    if not header.vertex_count:
        return None
    records = np.memmap(path, dtype=header.dtype, mode="r",
                        offset=header.payload_offset, shape=(header.vertex_count,))
    indices = np.linspace(0, header.vertex_count - 1,
                          min(_SAMPLE_COUNT, header.vertex_count), dtype=np.int64)
    sample = records[indices]
    points = np.column_stack([sample[axis] for axis in "xyz"]).astype(np.float64, copy=False)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        radius = float(np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)))
    return radius if math.isfinite(radius) and radius > 0 else None


def _nominal_factor(radius: float | None) -> float:
    return .001 if radius is not None and radius >= _MILLIMETER_RADIUS else 1.


def _relative_options(scanner: str, radius: float | None, estimate: float | None) -> list[float]:
    if scanner == "ids":
        factors = [1., 4.]
        if estimate is not None:
            factors.sort(key=lambda factor: abs(math.log(factor) - math.log(estimate)))
        return factors

    nominal = _nominal_factor(radius)
    if estimate is None:
        return [nominal]
    conventions = (.001, .004, 1., 4.)
    nearest = min(conventions, key=lambda factor: abs(math.log(factor) - math.log(estimate)))
    factors = list(dict.fromkeys((nominal, nearest)))
    if not any(math.isclose(estimate, factor, rel_tol=.1) for factor in factors):
        factors.append(estimate)
    return factors


def unit_candidates(
    source: Path, target: Path, source_override: float | None, target_override: float | None,
) -> list[tuple[float, float]]:
    """Return ordered pairs of meters per input unit with one metric anchor."""
    source_scanner, target_scanner = _scanner(source), _scanner(target)
    source_factor = source_override if source_override is not None else _SCANNER_UNITS.get(source_scanner)
    target_factor = target_override if target_override is not None else _SCANNER_UNITS.get(target_scanner)
    if source_factor is not None and target_factor is not None:
        return [(source_factor, target_factor)]

    source_radius, target_radius = _sample_radius(source), _sample_radius(target)
    if source_factor is None and target_factor is None:
        if target_scanner == "ids" and source_scanner != "ids":
            source_factor = _nominal_factor(source_radius)
        else:
            target_factor = _nominal_factor(target_radius)

    def relative(radius: float | None, reference: float | None, anchor: float) -> float | None:
        if radius is None or reference is None:
            return None
        estimate = reference * anchor / radius
        return estimate if math.isfinite(estimate) and estimate > 0 else None

    if target_factor is not None:
        options = _relative_options(source_scanner, source_radius,
                                    relative(source_radius, target_radius, target_factor))
        return [(factor, target_factor) for factor in options]

    options = _relative_options(target_scanner, target_radius,
                                relative(target_radius, source_radius, source_factor))
    return [(source_factor, factor) for factor in options]
