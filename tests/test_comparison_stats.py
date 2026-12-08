from pathlib import Path

import numpy as np
import pytest

from geometry_aligner.viewer.model import CloudSample, ComparisonPreview


def _cloud(xs):
    xyz = np.column_stack((xs, np.zeros((len(xs), 2))))
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    return CloudSample(Path("test.ply"), np.arange(len(xs)), xyz, rgb)


def test_directed_c2c_and_fscore_and_symmetric_hausdorff():
    from geometry_aligner.viewer.statistics import compare_preview

    preview = ComparisonPreview(None, _cloud([0., 2.]), _cloud([0., 3., 6.]), None)
    stats = compare_preview(preview).before
    assert stats.c2c_mean_m == pytest.approx(.5)
    assert stats.c2c_rmse_m == pytest.approx(np.sqrt(.5))
    assert stats.hausdorff_m == 4.
    assert stats.hausdorff_96_m == 4.
    assert stats.pointssim_geometry is None
    assert stats.fscore(1.) == pytest.approx((.5, 1 / 3, .4))
    assert stats.fscore(1.01) == pytest.approx((1., 2 / 3, .8))
    assert stats.fscore(0.) == (0., 0., 0.)


def test_hausdorff_96_uses_nearest_rank_per_direction():
    from geometry_aligner.viewer.statistics import compare_preview

    source = _cloud(np.arange(100))
    target = _cloud([*np.arange(96), 100, 101, 102, 150])
    stats = compare_preview(ComparisonPreview(None, source, target, None)).before
    assert stats.hausdorff_m == 51.
    assert stats.hausdorff_96_m == 0.


def test_pointssim_variance_and_directional_pooling():
    from geometry_aligner.viewer.statistics import compare_preview

    source = _cloud([0., 2., 6.])
    target = _cloud([0., 2., 4.])
    result = compare_preview(ComparisonPreview(None, source, target, None))
    assert result.neighbors == 3
    # Geometry variances are [8, 2, 2] and [2, 0, 2].
    assert result.before.pointssim_geometry == pytest.approx(5 / 12)


def test_sample_cap_reuses_before_and_after_vertices():
    from geometry_aligner.viewer.statistics import compare_preview

    target = _cloud(np.arange(20))
    source = _cloud(np.arange(20) + 100)
    preview = ComparisonPreview(None, source, target, target)
    result = compare_preview(preview, max_points=5)
    assert (result.source_count, result.target_count, result.neighbors) == (5, 5, 5)
    assert result.before.fscore(1.) == (0., 0., 0.)
    assert result.after.hausdorff_m == 0.
    assert result.after.fscore(1.) == (1., 1., 1.)
    assert result.after.pointssim_geometry == pytest.approx(1.)


def test_empty_cloud_has_no_stats():
    from geometry_aligner.viewer.statistics import compare_preview

    result = compare_preview(ComparisonPreview(None, _cloud([]), _cloud([1.]), None))
    assert result.before is None
    assert result.after is None


def test_shared_voxels_drop_one_sided_coverage_and_keep_the_same_points_in_both_poses():
    from geometry_aligner.viewer.statistics import compare_preview

    source = _cloud([-30., -10., -8., 92.])
    aligned = _cloud([-20., 0., 2., 102.])
    target = _cloud([-.1, 2.9, 20.])
    preview = ComparisonPreview(None, source, target, aligned)
    stats = compare_preview(preview, shared_voxel_m=1.)
    assert (stats.source_count, stats.after_source_count, stats.target_count) == (2, 2, 2)
    assert stats.shared_coverage.source_fraction == .5
    assert stats.shared_coverage.target_fraction == pytest.approx(2 / 3)
    assert stats.before.c2c_mean_m == pytest.approx(8.9)
    assert stats.after.c2c_mean_m == pytest.approx(.5)
    assert stats.after.fscore(.2) == pytest.approx((.5, .5, .5))
    limited = compare_preview(preview, shared_voxel_m=1., max_points=1)
    assert limited.after.c2c_mean_m == pytest.approx(.1)
    assert limited.shared_coverage == stats.shared_coverage


def test_shared_voxels_apply_roi_and_use_before_when_no_pose_is_available():
    from geometry_aligner.viewer.statistics import MetricROI, compare_preview

    source = _cloud([.1, .2, 1.2])
    target = _cloud([.3, 5.2, 6.1])
    preview = ComparisonPreview(None, source, target, None)
    roi = MetricROI((0., 1., -.1, .1, -.1, .1))
    stats = compare_preview(preview, roi=roi, shared_voxel_m=1.)
    assert (stats.source_count, stats.target_count) == (2, 1)
    assert stats.shared_coverage.source_fraction == 1.
    assert stats.after is None
    empty_roi = MetricROI((.11, 1., -.1, .1, -.1, .1))
    no_overlap = compare_preview(
        ComparisonPreview(None, _cloud([.01]), target, None), roi=empty_roi, shared_voxel_m=1.,
    )
    assert no_overlap.before is None
    assert no_overlap.shared_coverage.source_fraction is None
    assert no_overlap.shared_coverage.target_fraction == 0.


def test_shared_voxel_parameters_and_display_rows_use_the_same_selection():
    from geometry_aligner.viewer.statistics import MetricROI, compare_preview

    source, aligned = _cloud([-1., .1, 2.9, 8.]), _cloud([0., 1.1, 3.9, 9.])
    target = _cloud([-.1, 1.3, 5.2, 20.])
    roi = MetricROI((-.2, 7., -.1, .1, -.1, .1))
    preview = ComparisonPreview(None, source, target, aligned)
    exact = compare_preview(preview, roi=roi, shared_voxel_m=1., neighbor_cells=0)
    np.testing.assert_array_equal(exact.shared_coverage.before_source_rows, [1])
    np.testing.assert_array_equal(exact.shared_coverage.after_source_rows, [1])
    np.testing.assert_array_equal(exact.shared_coverage.target_rows, [1])
    adjacent = compare_preview(preview, roi=roi, shared_voxel_m=1., neighbor_cells=1, max_points=1)
    np.testing.assert_array_equal(adjacent.shared_coverage.before_source_rows, [1])
    np.testing.assert_array_equal(adjacent.shared_coverage.after_source_rows, [0, 1])
    np.testing.assert_array_equal(adjacent.shared_coverage.target_rows, [0, 1])
    assert adjacent.after_source_count == 1
    wide = compare_preview(preview, roi=roi, shared_voxel_m=1., neighbor_cells=2)
    np.testing.assert_array_equal(wide.shared_coverage.before_source_rows, [1, 2])
    np.testing.assert_array_equal(wide.shared_coverage.after_source_rows, [0, 1, 2])
    np.testing.assert_array_equal(wide.shared_coverage.target_rows, [0, 1, 2])


def test_roi_crops_each_pose_before_sampling_and_excludes_outside_neighbors():
    from geometry_aligner.viewer.statistics import MetricROI, compare_preview

    reference = _cloud([0., .05, .6, 1.])
    source = _cloud([-1., 0., .05, .6])
    aligned = _cloud([0., 1., 1.05, 1.6])
    roi = MetricROI((0., 1., -.1, .1, -.1, .1))
    result = compare_preview(ComparisonPreview(None, source, reference, aligned), roi=roi, max_points=2)
    assert (result.source_count, result.after_source_count, result.target_count) == (2, 2, 2)
    assert result.before.hausdorff_m == pytest.approx(.4)
    assert result.after.hausdorff_m == 0.
    # Nearby source points just outside the X boundary must be excluded.
    shifted = _cloud([-.01, .08, 1.01])
    result = compare_preview(ComparisonPreview(None, shifted, reference, None), roi=roi)
    assert result.before.c2c_mean_m == pytest.approx(.03)
    assert result.before.hausdorff_m == pytest.approx(.92)
    assert result.after is None


def test_roi_can_have_an_empty_before_pose_and_a_valid_after_pose():
    from geometry_aligner.viewer.statistics import MetricROI, compare_preview

    target = _cloud([0., .3, .7, 1.])
    preview = ComparisonPreview(None, _cloud([-2., -1.7, -1.3, -1.]), target, target)
    result = compare_preview(preview, roi=MetricROI((0., 1., -1., 1., -1., 1.)))
    assert (result.source_count, result.after_source_count, result.target_count) == (0, 4, 4)
    assert result.before is None
    assert result.after.fscore(.01) == (1., 1., 1.)
    assert result.after.pointssim_geometry == pytest.approx(1.)


@pytest.mark.parametrize("bounds", [
    (0., 1., 0., 1., 0., np.inf),
    (0., 0., 0., 1., 0., 1.),
    (1., 0., 0., 1., 0., 1.),
])
def test_roi_requires_finite_increasing_bounds(bounds):
    from geometry_aligner.viewer.statistics import MetricROI

    with pytest.raises(ValueError):
        MetricROI(bounds)


def test_rotated_roi_selects_points_inside_the_box_including_its_faces():
    from geometry_aligner.viewer.statistics import MetricROI

    center = np.array([10., 20., 30.])
    diagonal = np.sqrt(.5)
    xyz = center + np.array([
        [0., 0., 0.],
        [diagonal, diagonal, 0.],
        [2 * diagonal, 2 * diagonal, .5],
        [0., 1., 0.],
        [1., 0., 0.],
    ])
    bounds = (8., 12., 19.7, 20.3, 29.5, 30.5)
    rotated = MetricROI(bounds, (0., 0., 45.))
    np.testing.assert_array_equal(rotated.rows(xyz), [0, 1, 2])
    np.testing.assert_array_equal(MetricROI(bounds).rows(xyz), [0, 4])


def test_roi_recovers_translation_rotation_and_size_from_widget_faces():
    from geometry_aligner.viewer.statistics import MetricROI

    center = np.array([.25, 4., -1.])
    pairs = np.array([[0., 0., 2.], [0., -3., 0.], [.5, 0., 0.]])
    faces = np.stack((center - pairs, center + pairs), axis=1).reshape(6, 3)
    roi = MetricROI.from_face_centers(faces)
    np.testing.assert_allclose(roi.bounds_m, [-1.75, 2.25, 1., 7., -1.5, -.5])
    np.testing.assert_allclose(roi.matrix[:3, :3], (pairs / [[2.], [3.], [.5]]).T, atol=1e-14)
    np.testing.assert_allclose(roi.matrix @ [*center, 1.], [*center, 1.])
