import numpy as np
import pytest

from geometry_aligner.ply import iter_vertex_blocks, read_header, write_aligned_ply
from geometry_aligner.transform import apply_pose, input_unit_pose, meters_per_unit


def make_ply(path, xyz, rgb, kind='float'):
    dtype = np.dtype([(name, '<f4' if kind == 'float' else '<f8') for name in 'xyz'] + [(name, 'u1') for name in ('red', 'green', 'blue')])
    rows = np.empty(len(xyz), dtype=dtype)
    for i, name in enumerate('xyz'):
        rows[name] = np.asarray(xyz)[:, i]
    for i, name in enumerate(('red', 'green', 'blue')):
        rows[name] = np.asarray(rgb)[:, i]
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(rows) + ''.join('property %s %s\n' % (kind, n) for n in 'xyz') + ''.join('property uchar %s\n' % n for n in ('red', 'green', 'blue')) + 'end_header\n')
    path.write_bytes(header.encode('ascii') + rows.tobytes())


@pytest.mark.parametrize('kind', ['float', 'double'])
def test_float32_and_float64_rgb_ply(tmp_path, kind):
    path = tmp_path / 'input.ply'
    make_ply(path, [[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [40, 50, 60]], kind)
    header = read_header(path)
    assert header.vertex_count == 2
    assert header.dtype.itemsize == (15 if kind == 'float' else 27)
    blocks = list(iter_vertex_blocks(path, block_vertices=1))
    assert [b.first_index for b in blocks] == [0, 1]
    assert blocks[0].xyz.dtype == np.float64
    assert blocks[0].rgb.dtype == np.uint8
    np.testing.assert_array_equal(blocks[1].xyz, [[4, 5, 6]])
    np.testing.assert_array_equal(blocks[1].rgb, [[40, 50, 60]])


def test_truncated_payload_rejected(tmp_path):
    path = tmp_path / 'input.ply'
    make_ply(path, [[1, 2, 3]], [[1, 2, 3]])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        read_header(path)


def test_export_preserves_finite_rgb_across_blocks(tmp_path, monkeypatch):
    source, dest = tmp_path / 'input.ply', tmp_path / 'out.ply'
    make_ply(source, [[1, 2, 3], [np.nan, 0, 1], [4, 5, 6]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    import geometry_aligner.ply as ply
    original = ply.iter_vertex_blocks
    monkeypatch.setattr(ply, 'iter_vertex_blocks', lambda path: original(path, block_vertices=1))
    pose = np.eye(4); pose[0, 3] = 10
    write_aligned_ply(source, dest, pose, finite_count=2)
    blocks = list(original(dest, block_vertices=1))
    np.testing.assert_array_equal(np.concatenate([b.xyz for b in blocks]), [[11, 2, 3], [14, 5, 6]])
    np.testing.assert_array_equal(np.concatenate([b.rgb for b in blocks]), [[1, 2, 3], [7, 8, 9]])
    assert read_header(dest).dtype.itemsize == 27
    with pytest.raises(ValueError):
        write_aligned_ply(source, tmp_path / 'wrong.ply', pose, finite_count=3)


def test_mixed_unit_transform():
    pose = np.array([[0, -1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    result = input_unit_pose(pose, meters_per_unit('m'), meters_per_unit('mm'))
    np.testing.assert_allclose(apply_pose(np.array([[1., 0, 0]]), result), [[0, 2000, 0]], atol=1e-12)
    assert meters_per_unit('0.5') == 0.5
    for value in ('0', '-1', 'nan', 'inf'):
        with pytest.raises(ValueError):
            meters_per_unit(value)


def test_export_rejects_overflow_from_finite_input(tmp_path):
    source, output = tmp_path / "source.ply", tmp_path / "aligned.ply"
    make_ply(source, [[2, 0, 0]], [[1, 2, 3]], kind="double")
    pose = input_unit_pose(np.eye(4), 1e308, 1.)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite"):
        write_aligned_ply(source, output, pose, finite_count=1)


def test_reordered_fields_and_extra_scalar(tmp_path):
    path = tmp_path / 'reordered.ply'
    dtype = np.dtype([('blue', 'u1'), ('z', '<f8'), ('normal', '<f4'), ('red', 'u1'), ('x', '<f4'), ('green', 'u1'), ('y', '<f8')])
    rows = np.array([(30, 3, 0.5, 10, 1, 20, 2)], dtype=dtype)
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex 1\n'
              'property uchar blue\nproperty double z\nproperty float normal\n'
              'property uchar red\nproperty float x\nproperty uchar green\n'
              'property double y\nend_header\n')
    path.write_bytes(header.encode('ascii') + rows.tobytes())
    block = next(iter_vertex_blocks(path))
    np.testing.assert_array_equal(block.xyz, [[1, 2, 3]])
    np.testing.assert_array_equal(block.rgb, [[10, 20, 30]])
    assert read_header(path).dtype.names == dtype.names


@pytest.mark.parametrize('extra', ['property float x', 'property list uchar int indices', 'property unknown intensity'])
def test_invalid_extra_properties_rejected(tmp_path, extra):
    path = tmp_path / 'invalid.ply'
    make_ply(path, [[1, 2, 3]], [[4, 5, 6]])
    path.write_bytes(path.read_bytes().replace(b'end_header\n', extra.encode('ascii') + b'\nend_header\n'))
    with pytest.raises(ValueError):
        read_header(path)
