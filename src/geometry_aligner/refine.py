"""Guarded CPU point-to-plane ICP refinement."""

import numpy as np
from scipy.spatial import cKDTree

from geometry_aligner.quality import _points, _pose, _positive
from geometry_aligner.solver import Points, Pose


def refine_pose(source: Points, target: Points, initial: Pose, *, voxel_size_m: float) -> Pose | None:
    src, dst, initial = _points(source), _points(target), _pose(initial)
    _positive(voxel_size_m, 'voxel_size_m')
    if len(src) < 6 or len(dst) < 6:
        return None

    import open3d as o3d

    def cloud(points: Points):
        result = o3d.geometry.PointCloud()
        result.points = o3d.utility.Vector3dVector(points)
        return result

    source_cloud, target_cloud = cloud(src), cloud(dst)
    candidate = initial.copy()
    for scale in (4, 2, 1):
        voxel = scale * voxel_size_m
        s = source_cloud.voxel_down_sample(voxel)
        t = target_cloud.voxel_down_sample(voxel)
        target_points = np.asarray(t.points)
        if len(s.points) < 6 or len(target_points) < 6:
            return None
        tree = cKDTree(target_points)
        neighborhoods = tree.query_ball_point(target_points, 3 * voxel)
        supported = []
        for i, neighbors in enumerate(neighborhoods):
            if len(neighbors) >= 6:
                local = target_points[neighbors] - target_points[i]
                singular = np.linalg.svd(local, compute_uv=False)
                if singular[1] > 1e-3 * singular[0]:
                    supported.append(i)
        if len(supported) < 6:
            return None
        t.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel, max_nn=30))
        t = t.select_by_index(supported)
        result = o3d.pipelines.registration.registration_icp(
            s, t, 3 * voxel, candidate,
            o3d.pipelines.registration.TransformationEstimationPointToPlane())
        if len(result.correspondence_set) < 6:
            return None
        try:
            candidate = _pose(result.transformation)
        except ValueError:
            return None
    return candidate
