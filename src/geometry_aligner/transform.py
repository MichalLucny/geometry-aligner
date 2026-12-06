"""Coordinate transforms and input-unit conversion."""

import math

import numpy as np


def meters_per_unit(text: str) -> float:
    if text == 'm':
        return 1.0
    if text == 'mm':
        return 0.001
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError('unit must be m, mm, or a positive finite factor') from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError('unit factor must be positive and finite')
    return value


def apply_pose(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or pose.shape != (4, 4):
        raise ValueError('expected Nx3 points and a 4x4 pose')
    return points @ pose[:3, :3].T + pose[:3, 3]


def input_unit_pose(pose_m: np.ndarray, source_factor: float, target_factor: float) -> np.ndarray:
    if not math.isfinite(source_factor) or source_factor <= 0 or not math.isfinite(target_factor) or target_factor <= 0:
        raise ValueError('unit factors must be positive and finite')
    pose_m = np.asarray(pose_m, dtype=np.float64)
    if pose_m.shape != (4, 4):
        raise ValueError('expected a 4x4 pose')
    source_scale = np.diag([source_factor] * 3 + [1.0])
    inverse_target_scale = np.diag([1.0 / target_factor] * 3 + [1.0])
    return inverse_target_scale @ pose_m @ source_scale
