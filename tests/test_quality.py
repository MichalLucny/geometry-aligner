import numpy as np
import pytest

from geometry_aligner.quality import (PoseMetrics, QualityPolicy, UnverifiedAlignment,
    accept_pose, prefer_refined, score_pose, validate_correspondences)
from geometry_aligner.refine import refine_pose


def test_insufficient_and_collinear_matches_rejected():
    with pytest.raises(UnverifiedAlignment):
        validate_correspondences(np.zeros((2, 3)), np.zeros((2, 3)))
    line = np.column_stack((np.arange(5), np.zeros((5, 2))))
    with pytest.raises(UnverifiedAlignment):
        validate_correspondences(line, line)
    validate_correspondences(np.eye(3), np.eye(3))


def test_pose_scores_both_directions_at_same_cutoff():
    source = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]])
    target = np.array([[0., 0, 0], [1.1, 0, 0]])
    m = score_pose(source, target, np.eye(4), cutoff_m=.15, support_voxel_m=.5)
    assert m.source_overlap == pytest.approx(2/3)
    assert m.target_overlap == 1
    assert m.rmse_m == pytest.approx(np.sqrt(.005))
    assert m.source_support_voxels == m.target_support_voxels == 2
    empty = score_pose(source + 100, target, np.eye(4), cutoff_m=.15, support_voxel_m=.5)
    assert empty.rmse_m is None and empty.median_m is None


def test_reject_refinement_that_sheds_overlap():
    policy = QualityPolicy(min_overlap=.4, min_support_voxels=2)
    solver = PoseMetrics(.8, .8, .1, .1, .2, 5, 5)
    refined = PoseMetrics(.6, .6, .01, .01, .2, 5, 5)
    assert accept_pose(solver, policy)
    assert not prefer_refined(solver, refined, policy)
    weak = PoseMetrics(.9, .9, .01, .01, .2, 1, 1)
    assert not accept_pose(weak, policy)
    assert accept_pose(PoseMetrics(.4, .4, .1, .1, .2, 2, 2), policy)
    assert not accept_pose(PoseMetrics(.399, .4, .1, .1, .2, 2, 2), policy)


def test_icp_requires_supported_normals():
    line = np.column_stack((np.arange(10)*.01, np.zeros((10, 2))))
    assert refine_pose(line, line, np.eye(4), voxel_size_m=.01) is None


def test_icp_returns_rigid_candidate_at_already_optimal_pose():
    x, y = np.meshgrid(np.linspace(-.2, .2, 16), np.linspace(-.2, .2, 16))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    candidate = refine_pose(points, points, np.eye(4), voxel_size_m=.015)
    assert candidate is not None
    np.testing.assert_allclose(candidate, np.eye(4), atol=1e-12)


def test_icp_improves_noisy_rigid_fixture():
    rng = np.random.default_rng(42)
    source = rng.uniform(-.5, .5, (1500, 3))
    source[:, 2] = .2 * source[:, 0]**2 + .1 * source[:, 1]**2
    # Multiple intersecting surfaces constrain all rigid degrees of freedom.
    source[500:1000, 2] = source[500:1000, 0]
    source[1000:, 2] = source[1000:, 1] + .25
    target = source + np.array([.015, -.01, .012]) + rng.normal(0, .001, source.shape)
    initial = np.eye(4)
    candidate = refine_pose(source, target, initial, voxel_size_m=.025)
    assert candidate is not None
    before = score_pose(source, target, initial, cutoff_m=.075, support_voxel_m=.1)
    after = score_pose(source, target, candidate, cutoff_m=.075, support_voxel_m=.1)
    assert after.rmse_m < before.rmse_m


def test_invalid_pose_and_parameters_rejected():
    points = np.eye(3)
    bad = np.eye(4); bad[0, 0] = 2
    with pytest.raises(ValueError):
        score_pose(points, points, bad, cutoff_m=.1, support_voxel_m=.1)
    with pytest.raises(ValueError):
        refine_pose(points, points, np.eye(4), voxel_size_m=0)


def test_refinement_must_improve_even_if_solver_fails_policy():
    policy = QualityPolicy(min_overlap=.4, min_support_voxels=2)
    solver = PoseMetrics(.3, .3, .01, .01, .2, 5, 5)
    refined = PoseMetrics(.5, .5, .02, .02, .2, 5, 5)
    assert not prefer_refined(solver, refined, policy)


def test_small_cluster_lacks_spatial_support():
    cluster = np.random.default_rng(7).uniform(.01, .02, (100, 3))
    metrics = score_pose(cluster, cluster, np.eye(4), cutoff_m=.01, support_voxel_m=1)
    assert metrics.source_overlap == metrics.target_overlap == 1
    assert not accept_pose(metrics, QualityPolicy(min_overlap=.5, min_support_voxels=2))
