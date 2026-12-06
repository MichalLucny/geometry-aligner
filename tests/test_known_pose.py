import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geometry_aligner.ply import iter_vertex_blocks, read_header
from geometry_aligner.results import read_result


ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "Scans/V2_Trubky/PROCESSED/V2_Trubky_Lucid.ply"
RUNNER = ROOT / "tools/validation/run_windows.py"


def _read_cloud(path):
    blocks = list(iter_vertex_blocks(path))
    return np.concatenate([block.xyz for block in blocks]), np.concatenate([block.rgb for block in blocks])


def _run_validation(tmp_path, case):
    assert SCAN.is_file(), f"Required development scan is missing: {SCAN}"
    assert os.environ.get("GEOMETRY_ALIGNER_GEDI_CHECKPOINT"), "Set GEOMETRY_ALIGNER_GEDI_CHECKPOINT"
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--case", case, "--output-root", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=180, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    (run_dir,) = tmp_path.iterdir()
    return run_dir, read_result(run_dir / "result")


def test_native_cli_recovers_known_pose_and_exports_aligned_rgb(tmp_path):
    run_dir, result = _run_validation(tmp_path, "known-pose")
    assert result.status == "accepted"
    assert {file.name for file in result.result_dir.iterdir()} == {
        "report.json", "transform.json", "aligned_source.ply",
    }

    rotation = Rotation.from_rotvec(np.deg2rad(23) * np.array([1, 2, 3]) / np.sqrt(14))
    translation = np.array([0.12, -0.05, 0.07])
    truth = np.eye(4)
    truth[:3, :3], truth[:3, 3] = rotation.as_matrix(), translation
    recorded = json.loads((run_dir / "fixture.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(recorded["T_source_m_to_target_m"], truth, rtol=0, atol=1e-14)
    relative = Rotation.from_matrix(result.pose_m[:3, :3]) * rotation.inv()
    assert np.rad2deg(relative.magnitude()) <= 2.0
    assert np.linalg.norm(result.pose_m[:3, 3] - translation) <= 0.020

    assert (result.source_m_per_unit, result.target_m_per_unit) == (0.001, 1.0)
    base_xyz, base_rgb = _read_cloud(SCAN)
    ordered = np.argsort(base_xyz[:, 0], kind="stable")
    kept = len(ordered) * 4 // 5
    source_xyz, source_rgb = _read_cloud(result.source_path)
    target_xyz, target_rgb = _read_cloud(result.target_path)
    np.testing.assert_allclose(rotation.apply(source_xyz * 0.001) + translation,
                               base_xyz[ordered[:kept]], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(source_rgb, base_rgb[ordered[:kept]])
    np.testing.assert_array_equal(target_xyz, base_xyz[ordered[-kept:]])
    np.testing.assert_array_equal(target_rgb, base_rgb[ordered[-kept:]])

    expected_input_pose = result.pose_m @ np.diag([0.001, 0.001, 0.001, 1.0])
    np.testing.assert_allclose(result.pose_input_units, expected_input_pose, rtol=0, atol=1e-15)
    assert result.aligned_source_path is not None
    aligned_xyz, aligned_rgb = _read_cloud(result.aligned_source_path)
    raw_xyz1 = np.column_stack((source_xyz, np.ones(len(source_xyz))))
    expected_xyz = (raw_xyz1 @ result.pose_input_units.T)[:, :3]
    coord_dtype = read_header(result.aligned_source_path).dtype["x"]
    tolerance = 8 * np.finfo(coord_dtype).eps * max(1.0, np.abs(expected_xyz).max())
    np.testing.assert_allclose(aligned_xyz, expected_xyz, rtol=0, atol=tolerance)
    np.testing.assert_array_equal(aligned_rgb, source_rgb)
    assert result.report["cuda_peak_allocated_bytes"] > 0
    assert result.report["stage_seconds"]["solve"] > 0
    assert result.report["counts"]["final_match_inliers"] >= result.report["quality_policy"]["min_match_inliers"]


@pytest.mark.parametrize(
    ("case", "units", "action"),
    [
        ("wrong-unit", (1.0, 1.0), "check the declared units"),
        ("insufficient-overlap", (0.001, 1.0), "use scans with a larger shared region"),
    ],
)
def test_native_cli_rejects_unverifiable_pairs(tmp_path, case, units, action):
    run_dir, result = _run_validation(tmp_path, case)
    info = json.loads((run_dir / "fixture.json").read_text(encoding="utf-8"))
    assert info["cli_exit_code"] == 2
    assert result.status == "unverified"
    assert (result.source_m_per_unit, result.target_m_per_unit) == units
    assert {file.name for file in result.result_dir.iterdir()} == {"report.json"}
    assert action in " ".join(result.reasons).lower()
    if case == "insufficient-overlap":
        policy = result.report["quality_policy"]
        counts = result.report["counts"]
        assert counts["solver_match_inliers"] < policy["min_match_inliers"]
        assert counts["refined_match_inliers"] < policy["min_match_inliers"]
        assert result.report["refined_metrics"]["target_overlap"] >= policy["min_overlap"]
        assert "too few geometrically consistent feature matches" in " ".join(result.reasons)
        source_xyz, _ = _read_cloud(result.source_path)
        target_xyz, _ = _read_cloud(result.target_path)
        pose = np.asarray(info["T_source_m_to_target_m"])
        source_base_x = source_xyz * units[0] @ pose[0, :3] + pose[0, 3]
        assert target_xyz[:, 0].min() - source_base_x.max() > result.report["before"]["cutoff_m"]
