import numpy as np
import pytest

from test_ply_transform import make_ply


def test_preprocess_is_meter_consistent(tmp_path, monkeypatch):
    from geometry_aligner import features, ply

    xyz = np.array([[-0.09, 0, 0], [0.01, 0, 0], [np.nan, 0, 0], [0.05, 0, 0]])
    meters, millimeters = tmp_path / "m.ply", tmp_path / "mm.ply"
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    make_ply(meters, xyz, rgb, kind="double")
    make_ply(millimeters, xyz * 1000, rgb, kind="double")
    monkeypatch.setattr(
        features, "iter_vertex_blocks", lambda path: ply.iter_vertex_blocks(path, block_vertices=2)
    )

    for path, unit_factor in ((meters, 1.0), (millimeters, 0.001)):
        cloud = features.prepare_cloud(path, unit_factor=unit_factor, voxel_size_m=0.1)
        assert cloud.input_count == 4
        assert cloud.finite_count == 3
        assert cloud.points_m.dtype == np.float64
        np.testing.assert_allclose(cloud.points_m, [[-0.09, 0, 0], [0.03, 0, 0]])


class RecordingModel:
    def __init__(self):
        self.batches = []

    def describe_patches(self, patches):
        assert patches.dtype == np.float32
        assert patches.shape[1:] == (3, 512)
        assert np.isfinite(patches).all()
        first_row = sum(map(len, self.batches))
        self.batches.append(patches.copy())
        return 2 * np.eye(32, dtype=np.float32)[first_row : first_row + len(patches)]


@pytest.fixture
def nonplanar_points():
    return np.array(
        [[0, 0, 0], [0.04, 0.01, 0], [0, 0.07, 0.02], [0.02, 0, 0.09], [0.03, 0.04, 0.05]]
    )


def test_sparse_patches_keep_descriptor_rows_aligned(nonplanar_points):
    from geometry_aligner.features import WorkingCloud, describe

    planar = np.array([[2, 0, 0], [2, 0.08, 0], [2, 0, 0.08], [2, 0.06, 0.06]])
    xyz = np.vstack(
        (planar[:2], nonplanar_points[:3], [[np.nan, 0, 0], [4, 0, 0]], planar[2:], nonplanar_points[3:])
    )
    model = RecordingModel()
    cloud = WorkingCloud(xyz, len(xyz), len(xyz) - 1)
    result = describe(cloud, model, radius_m=0.2, batch_size=len(xyz), keypoint_cap=len(xyz), seed=12)

    np.testing.assert_array_equal(result.points_m, nonplanar_points)
    np.testing.assert_array_equal(result.descriptors, np.eye(32)[:5])
    for patch in model.batches[0]:
        assert len(np.unique(patch.T, axis=0)) == 5

    empty = WorkingCloud(np.empty((0, 3)), 0, 0)
    result = describe(empty, model, radius_m=0.2, batch_size=3, keypoint_cap=3, seed=12)
    assert result.points_m.shape == (0, 3)
    assert result.descriptors.shape == (0, 32)


def test_undefined_local_frame_drops_descriptor():
    from geometry_aligner.features import WorkingCloud, describe

    axes = np.eye(3)
    xyz = np.vstack((np.zeros((1, 3)), axes, -axes))
    cloud = WorkingCloud(xyz, len(xyz), len(xyz))
    result = describe(cloud, RecordingModel(), radius_m=1, batch_size=7, keypoint_cap=7, seed=12)

    # The origin has volumetric support but every nonzero offset has zero LRF weight.
    assert result.points_m.shape == (0, 3)
    assert result.descriptors.shape == (0, 32)


def test_single_patch_batch_keeps_batch_dimension(nonplanar_points):
    from geometry_aligner.features import WorkingCloud, describe

    cloud = WorkingCloud(nonplanar_points, 5, 5)
    options = dict(radius_m=0.2, batch_size=2, keypoint_cap=3, seed=77)
    model = RecordingModel()
    first = describe(cloud, model, **options)
    other_model = RecordingModel()
    second = describe(cloud, other_model, **options)

    assert [len(batch) for batch in model.batches] == [2, 1]
    assert first.descriptors[-1:].shape == (1, 32)
    assert len(np.unique(first.points_m, axis=0)) == 3
    np.testing.assert_array_equal(first.points_m, second.points_m)
    np.testing.assert_array_equal(first.descriptors, second.descriptors)
    for lhs, rhs in zip(model.batches, other_model.batches, strict=True):
        np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mutual_matches_chunk_independent_on_ties(device):
    from geometry_aligner.features import mutual_matches

    source = np.array([[1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    target = np.array([[0, 1], [0, -1], [-1, 0]], dtype=np.float32)
    expected = np.array([[0, 0], [2, 2]], dtype=np.int64)
    for chunk_size in (1, 2, 5):
        pairs = mutual_matches(source, target, chunk_size=chunk_size, device=device)
        assert pairs.dtype == np.int64
        np.testing.assert_array_equal(pairs, expected)
        np.testing.assert_array_equal(pairs, mutual_matches(source, target, chunk_size=chunk_size, device="cpu"))
    assert mutual_matches(source[:0], target, chunk_size=1, device=device).shape == (0, 2)
