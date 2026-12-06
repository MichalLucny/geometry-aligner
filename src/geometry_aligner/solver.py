"""Estimate a rigid source-to-target transform with native TEASER++."""

from __future__ import annotations

import math
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Points: TypeAlias = NDArray[np.float64]
Pose: TypeAlias = NDArray[np.float64]


class InvalidSolverPose(RuntimeError):
    """TEASER++ did not return a valid rigid pose."""


def solve_rigid(source: Points, target: Points, *, noise_bound_m: float) -> Pose:
    """Solve matching Nx3 metric correspondences and return a 4x4 transform."""
    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
        raise ValueError("TEASER++ requires matching Nx3 correspondence arrays")
    if not math.isfinite(noise_bound_m) or noise_bound_m <= 0:
        raise ValueError("TEASER++ noise bound must be positive and finite")
    if len(src) == 0:
        raise InvalidSolverPose("TEASER++ received no correspondences")

    import teaserpp_python

    params = teaserpp_python.RobustRegistrationSolver.Params()
    params.noise_bound = noise_bound_m
    params.estimate_scaling = False
    solver = teaserpp_python.RobustRegistrationSolver(params)
    solver.solve(np.asfortranarray(src.T), np.asfortranarray(dst.T))
    solution = solver.getSolution()
    if not solution.valid:
        raise InvalidSolverPose("TEASER++ did not find a valid solution")

    rotation = np.asarray(solution.rotation, dtype=np.float64)
    translation = np.asarray(solution.translation, dtype=np.float64)
    if (
        rotation.shape != (3, 3)
        or translation.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
        or not math.isclose(solution.scale, 1.0, rel_tol=0, abs_tol=1e-8)
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
        or not math.isclose(np.linalg.det(rotation), 1.0, rel_tol=0, abs_tol=1e-6)
    ):
        raise InvalidSolverPose("TEASER++ returned an invalid rigid transform")

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose
