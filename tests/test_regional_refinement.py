import numpy as np
import pytest


def test_refine_translation_recovers_shift_in_a_bounded_planar_feature():
    from geometry_aligner.viewer.refine_region import refine_translation

    x, y = np.meshgrid(np.linspace(0, .14, 23), np.linspace(0, .12, 21))
    target = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    offset = np.array([-.027, .01, .006])
    delta, before, after = refine_translation(target - offset, target, cutoff_m=.045)
    np.testing.assert_allclose(delta, offset, atol=.002)
    assert after < before / 5


def test_refine_translation_rejects_an_unsupported_or_already_matching_roi():
    from geometry_aligner.viewer.refine_region import refine_translation

    points = np.random.default_rng(42).uniform(0, .2, (200, 3))
    with pytest.raises(ValueError, match="shared"):
        refine_translation(points, points + 10., cutoff_m=.045)
    with pytest.raises(ValueError, match="improve"):
        refine_translation(points, points, cutoff_m=.045)


def test_refine_saved_region_preserves_rotation_and_exports_the_full_source(tmp_path):
    from geometry_aligner.quality import score_pose
    from geometry_aligner.registration import RegistrationConfig, RegistrationOutcome
    from geometry_aligner.results import publish_result, read_result
    from geometry_aligner.ply import iter_vertex_blocks
    from geometry_aligner.viewer.refine_region import refine_saved_region
    from geometry_aligner.viewer.statistics import MetricROI
    from test_ply_transform import make_ply

    x, y = np.meshgrid(np.linspace(0, .14, 23), np.linspace(0, .12, 21))
    target_points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    target_points = np.vstack((target_points, [[.5, .5, .5]]))
    offset = np.array([-.027, .01, .006])
    source_points = target_points - offset
    source, target = tmp_path / "source.ply", tmp_path / "target.ply"
    rgb = np.arange(source_points.size, dtype=np.uint8).reshape(source_points.shape)
    make_ply(source, source_points, rgb, kind="double")
    make_ply(target, target_points, rgb, kind="double")
    original, refined = tmp_path / "original", tmp_path / "refined"
    config = RegistrationConfig(source, target, 1., 1., tmp_path / "weights.tar")
    metrics = score_pose(source_points, target_points, np.eye(4), cutoff_m=.045, support_voxel_m=.06)
    publish_result(original, config, RegistrationOutcome(
        pose_m=np.eye(4), before=metrics, after=metrics, source_finite_count=len(source_points),
    ))
    original_report = (original / "report.json").read_bytes()
    roi = MetricROI((-.05, .2, -.05, .2, -.04, .04))
    refine_saved_region(original, refined, roi, source=source, target=target)
    result = read_result(refined)
    assert result.report["regional_refinement"]["mean_after_m"] < .002
    np.testing.assert_array_equal(result.pose_m[:3, :3], np.eye(3))
    exported = next(iter_vertex_blocks(result.aligned_source_path))
    np.testing.assert_allclose(exported.xyz, target_points, atol=.002)
    np.testing.assert_array_equal(exported.rgb, rgb)
    assert (original / "report.json").read_bytes() == original_report
