"""Generate development fixtures and validate the native registration CLI."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np
from scipy.spatial.transform import Rotation

from geometry_aligner.ply import iter_vertex_blocks, read_header
from geometry_aligner.results import read_result


ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT_SCAN = ROOT / "Scans/V2_Trubky/PROCESSED/V2_Trubky_Lucid.ply"
CASES = ("known-pose", "wrong-unit", "insufficient-overlap", "real-pairs")
RGB_NAMES = ("red", "green", "blue")
REAL_PAIRS = (
    ("barel-lucid-to-photoneo", "V2_Barel", "Lucid", "m", "Photoneo", "mm", 108660),
    ("roh-photoneo-to-lucid", "V2_Roh", "Photoneo", "mm", "Lucid", "m", 22000004),
)


def _run_real_pairs(run_dir: Path) -> None:
    for name, scan, source_sensor, source_unit, target_sensor, target_unit, count in REAL_PAIRS:
        scans = ROOT / "Scans" / scan / "PROCESSED"
        source = scans / f"{scan}_{source_sensor}.ply"
        target = scans / f"{scan}_{target_sensor}.ply"
        result_dir = run_dir / name
        command = [sys.executable, "-m", "geometry_aligner", "--source", str(source),
                   "--source-unit", source_unit, "--target", str(target),
                   "--target-unit", target_unit, "--output-dir", str(result_dir)]
        print(f"Running {name}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise ValueError(f"{name}: expected CLI exit 0, got {completed.returncode}")
        result = read_result(result_dir)
        counts = result.report["counts"]
        if (result.status != "accepted" or counts["source_input"] != count
                or counts["source_finite"] != count or counts["source_working"] <= 0
                or read_header(result.aligned_source_path).vertex_count != count):
            raise ValueError(f"{name}: unexpected status or source counts: {counts}")
        print(f"{name}: accepted; source input {count}, working {counts['source_working']}", flush=True)


def _write_cloud(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    fields = [(name, "<f8") for name in "xyz"] + [(name, "u1") for name in RGB_NAMES]
    rows = np.empty(len(xyz), dtype=fields)
    for name, coordinates in zip("xyz", xyz.T, strict=True):
        rows[name] = coordinates
    for name, colors in zip(RGB_NAMES, rgb.T, strict=True):
        rows[name] = colors
    header = [
        "ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}",
        *(f"property double {name}" for name in "xyz"),
        *(f"property uchar {name}" for name in RGB_NAMES), "end_header",
    ]
    with path.open("xb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        rows.tofile(stream)


def _write_fixtures(run_dir: Path, case: str) -> tuple[np.ndarray, int, float]:
    blocks = list(iter_vertex_blocks(DEVELOPMENT_SCAN))
    xyz = np.concatenate([block.xyz for block in blocks])
    rgb = np.concatenate([block.rgb for block in blocks])
    finite_rows = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    order = finite_rows[np.argsort(xyz[finite_rows, 0], kind="stable")]
    percent = 10 if case == "insufficient-overlap" else 80
    kept = len(order) * percent // 100
    source, target = order[:kept], order[-kept:]

    pose = np.eye(4)
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    pose[:3, :3] = Rotation.from_rotvec(np.deg2rad(23) * axis).as_matrix()
    pose[:3, 3] = [0.12, -0.05, 0.07]
    source_mm = ((xyz[source] - pose[:3, 3]) @ pose[:3, :3]) * 1000
    _write_cloud(run_dir / "source_mm.ply", source_mm, rgb[source])
    _write_cloud(run_dir / "target_m.ply", xyz[target], rgb[target])
    return pose, percent, float(xyz[target, 0].min() - xyz[source, 0].max())


def _validate_result(result_dir: Path, case: str, pose: np.ndarray, x_gap_m: float) -> None:
    result = read_result(result_dir)
    if case != "known-pose":
        if (
            result.status != "unverified"
            or {file.name for file in result_dir.iterdir()} != {"report.json"}
            or "check the declared units" not in " ".join(result.reasons).lower()
        ):
            raise ValueError(f"Expected an actionable diagnostic report, got {result.reasons}")
        if case == "insufficient-overlap" and x_gap_m <= result.report["before"]["cutoff_m"]:
            raise ValueError("The disjoint crops must be separated by more than the scoring cutoff")
        print(f"CLI exit 2. {' '.join(result.reasons)}")
        return

    relative = result.pose_m[:3, :3] @ pose[:3, :3].T
    rotation_error_deg = np.rad2deg(Rotation.from_matrix(relative).magnitude())
    translation_error_m = float(np.linalg.norm(result.pose_m[:3, 3] - pose[:3, 3]))
    print(f"CLI exit 0. Rotation error {rotation_error_deg:.5f} deg, "
          f"translation error {translation_error_m:.6f} m.")
    if rotation_error_deg > 2.0 or translation_error_m > 0.020:
        raise ValueError("The pose error exceeds 2 degrees or 0.020 m")

    expected_pose_input = result.pose_m @ np.diag([0.001, 0.001, 0.001, 1.0])
    if not np.allclose(result.pose_input_units, expected_pose_input, rtol=0, atol=1e-15):
        raise ValueError("The raw-input matrix does not account for the source's millimeters")

    aligned_path = result.aligned_source_path
    aligned_header = read_header(aligned_path)
    precision = np.finfo(aligned_header.dtype["x"]).eps
    for source, aligned in zip(
        iter_vertex_blocks(result.source_path), iter_vertex_blocks(aligned_path), strict=True,
    ):
        xyz = np.column_stack((source.xyz, np.ones(len(source.xyz))))
        expected_xyz = (xyz @ result.pose_input_units.T)[:, :3]
        tolerance = 8 * precision * max(1.0, np.abs(expected_xyz).max())
        if not (
            np.allclose(aligned.xyz, expected_xyz, rtol=0, atol=tolerance)
            and np.array_equal(aligned.rgb, source.rgb)
        ):
            raise ValueError("The exported coordinates or RGB differ from the raw-input matrix result")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        output_root = args.output_root.resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"{args.case}-", dir=output_root))
        print(f"Validation run at {run_dir}", flush=True)
        if args.case == "real-pairs":
            _run_real_pairs(run_dir)
            return 0
        pose, percent, x_gap_m = _write_fixtures(run_dir, args.case)
        result_dir = run_dir / "result"
        source_unit = "m" if args.case == "wrong-unit" else "mm"
        command = [
            sys.executable, "-m", "geometry_aligner",
            "--source", str(run_dir / "source_mm.ply"), "--source-unit", source_unit,
            "--target", str(run_dir / "target_m.ply"), "--target-unit", "m",
            "--output-dir", str(result_dir),
        ]
        completed = subprocess.run(command, check=False)
        metadata = {
            "case": args.case,
            "development_scan": str(DEVELOPMENT_SCAN),
            "keep_percent_per_crop": percent,
            "target_min_x_minus_source_max_x_m": x_gap_m,
            "T_source_m_to_target_m": pose.tolist(),
            "cli_exit_code": completed.returncode,
        }
        (run_dir / "fixture.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        expected_exit = 0 if args.case == "known-pose" else 2
        if completed.returncode != expected_exit:
            raise ValueError(f"Expected CLI exit {expected_exit}, got {completed.returncode}")
        _validate_result(result_dir, args.case, pose, x_gap_m)
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
