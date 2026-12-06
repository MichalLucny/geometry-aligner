from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier

import numpy as np
import pytest

from geometry_aligner import registration, results
from geometry_aligner.cli import main
from geometry_aligner.ply import iter_vertex_blocks
from geometry_aligner.quality import PoseMetrics
from geometry_aligner.registration import RegistrationConfig, RegistrationOutcome
from geometry_aligner.results import publish_result, read_result
from geometry_aligner.transform import apply_pose
from test_ply_transform import make_ply


@pytest.fixture
def pair(tmp_path):
    source, target = tmp_path / "source.ply", tmp_path / "target.ply"
    points = np.array([[1., 1., 0.], [2., 1., 0.], [1., 1., 1.]])
    rgb = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
    pose = np.eye(4)
    pose[:3, 3] = [.1, -.2, .3]
    make_ply(source, points, rgb)
    make_ply(target, apply_pose(points, pose) * 1000, rgb)
    checkpoint = tmp_path / "checkpoint.tar"
    checkpoint.touch()
    return RegistrationConfig(source, target, 1., .001, checkpoint), pose


def _arguments(config, output, *, source_unit="m"):
    return [
        "--source", str(config.source_path), "--target", str(config.target_path),
        "--source-unit", source_unit, "--target-unit", "mm",
        "--output-dir", str(output), "--checkpoint", str(config.checkpoint),
    ]


def _accepted(pose):
    metrics = PoseMetrics(1., 1., 0., 0., .045, 3, 3)
    return RegistrationOutcome(pose_m=pose, source_finite_count=3, after=metrics)


def test_cli_publishes_aligned_output_and_both_matrices(tmp_path, pair, monkeypatch):
    config, pose = pair
    output = tmp_path / "result"
    monkeypatch.setattr(registration, "register_pair", lambda config: _accepted(pose))
    assert main(_arguments(config, output)) == 0
    assert {path.name for path in output.iterdir()} == {
        "aligned_source.ply", "transform.json", "report.json",
    }

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    run = read_result(Path("../result"))
    assert run.status == "accepted"
    assert run.source_path == config.source_path
    assert run.target_path == config.target_path
    assert run.source_m_per_unit == 1.
    assert run.target_m_per_unit == .001
    np.testing.assert_array_equal(run.pose_m, pose)
    original = next(iter_vertex_blocks(run.source_path))
    aligned = next(iter_vertex_blocks(run.aligned_source_path))
    np.testing.assert_allclose(apply_pose(original.xyz, run.pose_input_units), aligned.xyz)
    np.testing.assert_allclose(apply_pose(original.xyz, pose) * 1000, aligned.xyz)
    np.testing.assert_array_equal(original.rgb, aligned.rgb)
    assert run.report["after"]["rmse_m"] == 0.
    assert run.report["stage_seconds"]["export"] >= 0
    assert "unit_selection" not in run.report


@pytest.mark.parametrize("scale", [1., 4.])
def test_cli_infers_ids_scale_against_photoneo(tmp_path, pair, monkeypatch, scale):
    config, pose = pair
    source, target = tmp_path / "Scene_IDS.ply", tmp_path / "Scene_Photoneo.ply"
    original = next(iter_vertex_blocks(config.source_path))
    make_ply(source, original.xyz / scale, original.rgb)
    config.target_path.rename(target)
    output = tmp_path / "auto"
    monkeypatch.setattr(registration, "register_pair", lambda config: _accepted(pose))

    assert main(["--source", str(source), "--target", str(target),
                 "--checkpoint", str(config.checkpoint), "--output-dir", str(output)]) == 0

    run = read_result(output)
    assert (run.source_m_per_unit, run.target_m_per_unit) == (scale, .001)
    assert run.report["unit_selection"]["source"] == "automatic"
    assert run.report["unit_selection"]["target"] == "automatic"


def test_cli_retries_ids_scale_and_respects_the_explicit_factor(tmp_path, pair, monkeypatch):
    config, pose = pair
    source = config.source_path.with_name("Scene_IDS.ply")
    config.source_path.rename(source)
    output = tmp_path / "auto"
    tried = []

    def register(settings):
        tried.append((settings.source_m_per_unit, settings.target_m_per_unit))
        if settings.source_m_per_unit == 1.:
            return RegistrationOutcome(reasons=("Rejected first scale",))
        return _accepted(pose)

    monkeypatch.setattr(registration, "register_pair", register)
    assert main(["--source", str(source), "--source-unit", "auto",
                 "--target", str(config.target_path), "--target-unit", "mm",
                 "--checkpoint", str(config.checkpoint), "--output-dir", str(output)]) == 0
    assert tried == [(1., .001), (4., .001)]
    run = read_result(output)
    assert run.report["unit_selection"]["target"] == "explicit"
    assert [attempt["status"] for attempt in run.report["unit_selection"]["attempts"]] == [
        "unverified", "accepted",
    ]


def test_cli_infers_units_for_unlabelled_meter_and_millimeter_scans(tmp_path, pair, monkeypatch):
    config, pose = pair
    output = tmp_path / "auto"
    monkeypatch.setattr(registration, "register_pair", lambda config: _accepted(pose))
    assert main(["--source", str(config.source_path), "--target", str(config.target_path),
                 "--checkpoint", str(config.checkpoint), "--output-dir", str(output)]) == 0
    run = read_result(output)
    assert (run.source_m_per_unit, run.target_m_per_unit) == (1., .001)


def test_cli_can_try_a_relative_scale_for_unlabelled_scans(tmp_path, pair, monkeypatch):
    config, pose = pair
    original = next(iter_vertex_blocks(config.source_path))
    make_ply(config.source_path, original.xyz / 2.5, original.rgb)
    output = tmp_path / "auto"

    def register(settings):
        if settings.source_m_per_unit == pytest.approx(2.5):
            return _accepted(pose)
        return RegistrationOutcome(reasons=("Rejected this scale",))

    monkeypatch.setattr(registration, "register_pair", register)
    assert main(["--source", str(config.source_path), "--target", str(config.target_path),
                 "--target-unit", "mm", "--checkpoint", str(config.checkpoint),
                 "--output-dir", str(output)]) == 0
    run = read_result(output)
    assert run.source_m_per_unit == pytest.approx(2.5)
    assert run.target_m_per_unit == .001


def test_unverified_publishes_only_report(tmp_path, pair):
    config, _ = pair
    output = tmp_path / "result"
    make_ply(config.source_path, [[0, 0, 0]], [[10, 20, 30]])
    assert main(_arguments(config, output)) == 2
    assert [path.name for path in output.iterdir()] == ["report.json"]
    run = read_result(output)
    assert run.status == "unverified"
    assert run.reasons and "units" in run.reasons[0]
    assert run.pose_m is None and run.report["after"] is None
    assert run.report["counts"]["source_working"] == 1
    assert run.report["stage_seconds"]["ply_read"] >= 0
    assert run.report["stage_seconds"]["preprocess"] >= 0
    assert run.report["scan_sha256"] == {
        role: hashlib.sha256(path.read_bytes()).hexdigest()
        for role, path in (("source", config.source_path), ("target", config.target_path))
    }
    assert run.report["stage_seconds"]["input_identity"] >= 0


def test_publish_rejects_input_changed_since_registration(tmp_path, pair):
    config, _ = pair
    make_ply(config.source_path, [[0, 0, 0]], [[10, 20, 30]])
    outcome = registration.register_pair(config)
    make_ply(config.source_path, [[0, 0, 0]], [[10, 20, 31]])
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="changed"):
        publish_result(output, config, outcome)
    assert not output.exists()


def test_bad_input_is_exit_one(tmp_path, pair, capsys):
    config, _ = pair
    config.source_path.write_bytes(b"bad PLY")
    output = tmp_path / "result"
    assert main(_arguments(config, output)) == 1
    assert "PLY" in capsys.readouterr().err
    assert not output.exists()


def test_missing_checkpoint_is_exit_one(tmp_path, pair, capsys):
    config, _ = pair
    config.checkpoint.unlink()
    make_ply(config.source_path, [[0, 0, 0]], [[10, 20, 30]])
    output = tmp_path / "result"
    assert main(_arguments(config, output)) == 1
    assert "checkpoint not found" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("unit", ["-1", "nan", "0", "in"])
def test_cli_bad_unit_is_exit_one(tmp_path, pair, unit, capsys):
    config, _ = pair
    output = tmp_path / "result"
    assert main(_arguments(config, output, source_unit=unit)) == 1
    assert "--source-unit" in capsys.readouterr().err
    assert not output.exists()


def test_export_failure_leaves_no_published_folder(tmp_path, pair, monkeypatch, capsys):
    config, pose = pair
    output = tmp_path / "result"
    monkeypatch.setattr(registration, "register_pair", lambda config: _accepted(pose))

    def fail(source, destination, pose, *, finite_count):
        destination.write_bytes(b"partial output")
        raise OSError("simulated export failure")

    monkeypatch.setattr(results, "write_aligned_ply", fail)
    assert main(_arguments(config, output)) == 1
    assert "simulated export failure" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".result-*"))


def test_concurrent_publish_has_one_winner(tmp_path, pair, monkeypatch):
    config, _ = pair
    output = tmp_path / "result"
    barrier = Barrier(2, timeout=10)
    write_json = results._write_json

    def wait_for_both(path, data):
        write_json(path, data)
        barrier.wait()

    monkeypatch.setattr(results, "_write_json", wait_for_both)

    def publish(reason):
        try:
            publish_result(output, config, RegistrationOutcome(reasons=(reason,)))
        except FileExistsError:
            return None
        return reason

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [winner for winner in pool.map(publish, ("first", "second")) if winner]
    assert len(winners) == 1
    assert read_result(output).reasons == tuple(winners)
    assert not list(tmp_path.glob(".result-*"))


def test_existing_destination_is_unchanged(tmp_path, pair):
    config, _ = pair
    output = tmp_path / "result"
    output.mkdir()
    with pytest.raises(FileExistsError):
        publish_result(output, config, RegistrationOutcome(reasons=("temporary",)))
    assert not list(output.iterdir())


def test_read_result_rejects_nonfinite_metric(tmp_path, pair):
    config, pose = pair
    output = tmp_path / "result"
    publish_result(output, config, _accepted(pose))
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["after"]["rmse_m"] = float("nan")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        read_result(output)


@pytest.mark.parametrize("damage", ["missing", "header", "truncated", "count"])
def test_read_result_rejects_incomplete_accepted_export(tmp_path, pair, damage):
    config, pose = pair
    output = tmp_path / "result"
    outcome = _accepted(pose)
    outcome.counts["source_finite"] = 3
    publish_result(output, config, outcome)
    aligned = output / "aligned_source.ply"
    if damage == "missing":
        aligned.unlink()
    elif damage == "header":
        aligned.write_bytes(b"bad header")
    elif damage == "truncated":
        aligned.write_bytes(aligned.read_bytes()[:-1])
    else:
        aligned.unlink()
        make_ply(aligned, [[1, 2, 3]], [[1, 2, 3]], kind="double")
    with pytest.raises(ValueError, match="aligned_source.ply"):
        read_result(output)


def test_read_result_skips_native_backends(tmp_path, pair):
    config, _ = pair
    output = tmp_path / "result"
    publish_result(output, config, RegistrationOutcome(reasons=("test",)))
    project_source = str(Path(__file__).resolve().parents[1] / "src")
    check = """
import sys
from pathlib import Path
from geometry_aligner.results import read_result
assert read_result(Path(sys.argv[1])).reasons == ("test",)
assert not set(sys.modules) & {
    "geometry_aligner.registration", "torch", "teaserpp_python", "open3d", "PySide6", "vtk",
}
"""
    environment = dict(os.environ, PYTHONPATH=project_source)
    subprocess.run([sys.executable, "-c", check, str(output)], env=environment, check=True)
