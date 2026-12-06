import os
from pathlib import Path

import pytest


def test_gedi_checkpoint_on_cuda():
    from geometry_aligner.gedi import GeDiModel

    import numpy as np
    import torch

    checkpoint = os.environ.get("GEOMETRY_ALIGNER_GEDI_CHECKPOINT")
    if not checkpoint:
        pytest.fail("Set GEOMETRY_ALIGNER_GEDI_CHECKPOINT to the upstream 3DMatch checkpoint")
    assert torch.cuda.is_available(), "CUDA is unavailable in this PyTorch installation"
    model = GeDiModel.load(Path(checkpoint))
    patches = np.random.default_rng(42).normal(0, 0.2, (2, 3, 512)).astype(np.float32)

    devices = []
    hook = model.network.register_forward_hook(
        lambda _network, args, output: devices.append((args[0].device.type, output.device.type))
    )
    try:
        descriptors = model.describe_patches(patches)
    finally:
        hook.remove()

    assert devices == [("cuda", "cuda")]
    assert descriptors.shape == (2, 32)
    assert np.isfinite(descriptors).all()
    np.testing.assert_allclose(np.linalg.norm(descriptors, axis=1), 1.0, atol=1e-4, rtol=0)
    np.testing.assert_allclose(model.describe_patches(patches[::-1]), descriptors[::-1], atol=1e-5)
    assert model.describe_patches(patches[:1]).shape == (1, 32)


def test_native_teaser_known_transform():
    from geometry_aligner.solver import solve_rigid

    import numpy as np

    source = np.random.default_rng(42).uniform(-1, 1, (20, 3))
    angle = 0.4
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    translation = np.array([0.17, -0.26, 0.38])
    target = source @ rotation.T + translation

    pose = solve_rigid(source, target, noise_bound_m=0.005)

    expected = np.eye(4)
    expected[:3, :3] = rotation
    expected[:3, 3] = translation
    np.testing.assert_allclose(pose, expected, atol=1e-4, rtol=0)
    np.testing.assert_allclose(source @ pose[:3, :3].T + pose[:3, 3], target, atol=1e-4, rtol=0)


def test_empty_teaser_correspondences_raise_invalid_pose():
    from geometry_aligner.solver import InvalidSolverPose, solve_rigid

    import numpy as np

    points = np.empty((0, 3))
    with pytest.raises(InvalidSolverPose):
        solve_rigid(points, points, noise_bound_m=0.005)


@pytest.mark.parametrize("valid_solver", [False, True])
def test_registration_requires_non_collinear_feature_inliers(tmp_path, monkeypatch, valid_solver):
    import numpy as np

    from geometry_aligner import features, refine, solver
    from geometry_aligner.gedi import GeDiModel
    from geometry_aligner.registration import RegistrationConfig, register_pair
    from test_ply_transform import make_ply

    line = np.column_stack((np.arange(20) * .1, np.zeros((20, 2))))
    ring = [[0, .4, 0], [0, 0, .4], [0, -.4, 0], [0, 0, -.4]]
    src = np.vstack((line, ring))
    dst = src + [.02, 0, 0] if valid_solver else np.vstack((line, np.array(ring) * 2))
    source, target = tmp_path / "source.ply", tmp_path / "target.ply"
    rgb = np.zeros_like(src)
    make_ply(source, src, rgb, kind="double")
    make_ply(target, dst, rgb, kind="double")
    described = iter(features.DescribedCloud(points[:-1], np.eye(23, dtype=np.float32))
                     for points in (src, dst))
    monkeypatch.setattr(GeDiModel, "load", lambda _: object())
    monkeypatch.setattr(features, "describe", lambda *args, **kwargs: next(described))
    if valid_solver:
        candidate = np.array([[1., 0, 0, .02], [0, 0, -1, 0],
                              [0, 1, 0, 0], [0, 0, 0, 1]])
        monkeypatch.setattr(solver, "solve_rigid", lambda *args, **kwargs: np.eye(4))
        monkeypatch.setattr(refine, "refine_pose", lambda *args, **kwargs: candidate)

    checkpoint = Path(os.environ["GEOMETRY_ALIGNER_GEDI_CHECKPOINT"])
    result = register_pair(RegistrationConfig(source, target, 1., 1., checkpoint))
    if valid_solver:
        assert result.refined_metrics.rmse_m < result.solver_metrics.rmse_m
        assert result.counts["refined_match_inliers"] == 20
        assert not result.refinement_selected
        np.testing.assert_array_equal(result.pose_m, np.eye(4))
    else:
        assert result.counts["solver_match_inliers"] == 20
        assert result.pose_m is None
        assert "non-collinear" in " ".join(result.reasons)
