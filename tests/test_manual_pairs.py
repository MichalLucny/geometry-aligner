import numpy as np
import pytest

from geometry_aligner.transform import apply_pose


def test_point_pairs_fit_rotation_and_translation_with_fixed_scale():
    from geometry_aligner.manual_pairs import fit_point_pairs

    source = np.array([[.2, 0, 0], [1, .2, 0], [.2, 1, 0], [.8, .6, .3]])
    pose = np.array([[0, -1, 0, .1], [1, 0, 0, -.2], [0, 0, 1, .3], [0, 0, 0, 1.]])
    target = apply_pose(source, pose)
    fitted = fit_point_pairs(source, target)
    np.testing.assert_allclose(fitted, pose, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(fitted[:3, :3]), 1.)


def test_point_pairs_reject_collinear_or_mismatched_lists():
    from geometry_aligner.manual_pairs import fit_point_pairs

    points = np.column_stack((np.arange(5), np.zeros((5, 2))))
    with pytest.raises(ValueError, match="non-collinear"):
        fit_point_pairs(points, points)
    with pytest.raises(ValueError, match="matching shapes"):
        fit_point_pairs(points, points[:-1])


def test_manual_pairs_compose_with_the_saved_pose_and_export_full_cloud(saved_manual_base, tmp_path):
    from geometry_aligner.manual_pairs import align_saved_point_pairs
    from geometry_aligner.ply import iter_vertex_blocks
    from geometry_aligner.results import read_result

    base_dir, original, reference, initial_pose, expected_pose = saved_manual_base
    base_report = (base_dir / "report.json").read_bytes()
    output = tmp_path / "manual"
    prior = apply_pose(original, initial_pose)
    align_saved_point_pairs(base_dir, output, prior[:4], reference[:4])
    new = read_result(output)
    assert new.status == "accepted"
    assert new.report["manual_point_pairs"]["pair_rmse_m"] < 1e-10
    np.testing.assert_allclose(new.pose_m, expected_pose, atol=1e-12)
    exported = next(iter_vertex_blocks(new.aligned_source_path))
    np.testing.assert_allclose(exported.xyz, reference / new.target_m_per_unit, atol=1e-9)
    assert (base_dir / "report.json").read_bytes() == base_report


@pytest.fixture
def saved_manual_base(tmp_path):
    from geometry_aligner.quality import score_pose
    from geometry_aligner.registration import RegistrationConfig, RegistrationOutcome
    from geometry_aligner.results import publish_result
    from test_ply_transform import make_ply

    source, target = tmp_path / "source.ply", tmp_path / "target.ply"
    original = np.array([[0., 0, 0], [.2, 0, 0], [0, .2, 0], [.2, .2, 0], [.1, 0, .15]])
    initial = np.array([[0, -1., 0, .1], [1., 0, 0, -.2], [0, 0, 1., .3], [0, 0, 0, 1.]])
    expected = initial.copy()
    expected[:3, 3] += [.021, -.018, .003]
    reference = apply_pose(original, expected)
    rgb = np.zeros_like(original, dtype=np.uint8)
    make_ply(source, original / .004, rgb, kind="double")
    make_ply(target, reference / .001, rgb, kind="double")
    initial_score = score_pose(original, reference, initial, cutoff_m=.045, support_voxel_m=.06)
    config = RegistrationConfig(source, target, .004, .001, tmp_path / "weights.tar")
    base = tmp_path / "initial"
    publish_result(base, config, RegistrationOutcome(
        pose_m=initial, before=initial_score, after=initial_score, source_finite_count=len(original),
    ))
    return base, original, reference, initial, expected
