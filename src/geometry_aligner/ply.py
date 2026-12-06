"""Streaming binary little-endian RGB PLY input and output."""

from dataclasses import dataclass
from hashlib import file_digest
import os
from pathlib import Path
from typing import Iterator

import numpy as np

from .transform import apply_pose


def _file_stamp(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class PlyIdentity:
    sha256: str
    stamp: tuple[int, ...]

    @classmethod
    def capture(cls, path: Path) -> "PlyIdentity":
        stamp = _file_stamp(path.stat())
        with path.open("rb") as stream:
            identity = cls(file_digest(stream, "sha256").hexdigest(), stamp)
            identity.assert_unchanged(path)
        return identity

    def assert_unchanged(self, path: Path) -> None:
        if _file_stamp(path.stat()) != self.stamp:
            raise ValueError(f"input PLY changed while in use: {path}")


@dataclass(frozen=True)
class PlyHeader:
    vertex_count: int
    payload_offset: int
    dtype: np.dtype


@dataclass(frozen=True)
class VertexBlock:
    first_index: int
    xyz: np.ndarray
    rgb: np.ndarray


def read_header(path: Path) -> PlyHeader:
    with Path(path).open('rb') as stream:
        if stream.readline(4097).strip() != b'ply':
            raise ValueError('not a PLY file')
        format_seen = False
        count = None
        properties = []
        while True:
            line = stream.readline(4097)
            if not line or len(line) > 4096:
                raise ValueError('invalid PLY header')
            try:
                parts = line.decode('ascii').split()
            except UnicodeDecodeError as exc:
                raise ValueError('invalid PLY header') from exc
            if not parts:
                raise ValueError('invalid PLY header')
            if parts[0] in ('comment', 'obj_info'):
                continue
            if parts == ['format', 'binary_little_endian', '1.0'] and not format_seen and count is None:
                format_seen = True
            elif len(parts) == 3 and parts[:2] == ['element', 'vertex'] and format_seen and count is None:
                try:
                    count = int(parts[2])
                except ValueError as exc:
                    raise ValueError('invalid vertex count') from exc
                if count < 0:
                    raise ValueError('invalid vertex count')
            elif len(parts) == 3 and parts[0] == 'property' and count is not None:
                properties.append((parts[1], parts[2]))
            elif parts == ['end_header']:
                break
            else:
                raise ValueError('unsupported PLY header')
        if not format_seen or count is None:
            raise ValueError('expected vertex-only XYZ RGB PLY')
        types = {
            'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
            'short': '<i2', 'int16': '<i2', 'ushort': '<u2', 'uint16': '<u2',
            'int': '<i4', 'int32': '<i4', 'uint': '<u4', 'uint32': '<u4',
            'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8',
        }
        names = [name for _, name in properties]
        if len(set(names)) != len(names) or any(kind not in types for kind, _ in properties):
            raise ValueError('duplicate or unsupported PLY property')
        fields = {name: kind for kind, name in properties}
        if any(fields.get(name) not in ('float', 'float32', 'double', 'float64') for name in 'xyz'):
            raise ValueError('unsupported XYZ properties')
        if any(fields.get(name) not in ('uchar', 'uint8') for name in ('red', 'green', 'blue')):
            raise ValueError('unsupported RGB properties')
        dtype = np.dtype([(name, types[kind]) for kind, name in properties])
        offset = stream.tell()
        stream.seek(0, 2)
        if stream.tell() != offset + count * dtype.itemsize:
            raise ValueError('PLY payload size does not match vertex count')
        return PlyHeader(count, offset, dtype)


def iter_vertex_blocks(path: Path, *, block_vertices: int = 262_144) -> Iterator[VertexBlock]:
    if block_vertices <= 0:
        raise ValueError('block_vertices must be positive')
    header = read_header(path)
    with Path(path).open('rb') as stream:
        stream.seek(header.payload_offset)
        for first in range(0, header.vertex_count, block_vertices):
            count = min(block_vertices, header.vertex_count - first)
            rows = np.fromfile(stream, dtype=header.dtype, count=count)
            if len(rows) != count:
                raise ValueError('truncated PLY payload')
            xyz = np.column_stack([rows[n] for n in ('x', 'y', 'z')]).astype(np.float64)
            rgb = np.column_stack([rows[n] for n in ('red', 'green', 'blue')]).astype(np.uint8)
            yield VertexBlock(first, xyz, rgb)


def write_aligned_ply(source: Path, destination: Path, pose_input_units: np.ndarray, *, finite_count: int) -> None:
    if finite_count < 0:
        raise ValueError('finite_count must be nonnegative')
    read_header(source)
    dtype = np.dtype([(n, '<f8') for n in 'xyz'] + [(n, 'u1') for n in ('red', 'green', 'blue')])
    header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {finite_count}\n'
              'property double x\nproperty double y\nproperty double z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with Path(destination).open('xb') as stream:
        stream.write(header.encode('ascii'))
        written = 0
        for block in iter_vertex_blocks(source):
            mask = np.isfinite(block.xyz).all(axis=1)
            with np.errstate(over="ignore", invalid="ignore"):
                xyz = apply_pose(block.xyz[mask], pose_input_units)
            if not np.isfinite(xyz).all():
                raise ValueError("aligned PLY contains nonfinite transformed vertices")
            rgb = block.rgb[mask]
            rows = np.empty(len(xyz), dtype=dtype)
            for i, name in enumerate('xyz'):
                rows[name] = xyz[:, i]
            for i, name in enumerate(('red', 'green', 'blue')):
                rows[name] = rgb[:, i]
            stream.write(rows.tobytes())
            written += len(rows)
        if written != finite_count:
            raise ValueError('finite vertex count does not match input')
