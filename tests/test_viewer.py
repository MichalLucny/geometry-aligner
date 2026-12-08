import hashlib
import json
import sys
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from geometry_aligner.ply import iter_vertex_blocks, write_aligned_ply
from geometry_aligner.results import read_result
from test_ply_transform import make_ply


@pytest.fixture
def saved_pair(tmp_path):
    source, target = tmp_path / "source.ply", tmp_path / "target.ply"
    xyz = np.array([[0, 0, 0], [np.nan, 0, 0], [1000, 0, 0], [0, 2000, 0]])
    rgb = np.arange(12, dtype=np.uint8).reshape(4, 3)
    target_xyz = [[.1, -.2, .3], [.1, .8, .3], [-1.9, -.2, .3]]
    make_ply(source, xyz, rgb)
    make_ply(target, target_xyz, rgb[[0, 2, 3]], kind="double")
    accepted, rejected = tmp_path / "accepted", tmp_path / "rejected"
    accepted.mkdir()
    rejected.mkdir()
    scan_metadata = dict(source_path=str(source), target_path=str(target),
                         source_m_per_unit=.001, target_m_per_unit=1.)
    pose = np.array([[0., -1., 0., .1], [1., 0., 0., -.2],
                     [0., 0., 1., .3], [0., 0., 0., 1.]])
    input_pose = pose.copy()
    input_pose[:3, :3] *= .001
    (accepted / "transform.json").write_text(json.dumps({
        **scan_metadata, "T_source_m_to_target_m": pose.tolist(),
        "T_source_input_to_target_input": input_pose.tolist(),
    }), encoding="utf-8")
    metrics = dict(source_overlap=1., target_overlap=1., source_support_voxels=3,
                   target_support_voxels=3, median_m=0., rmse_m=0., cutoff_m=.045)
    (accepted / "report.json").write_text(json.dumps({
        **scan_metadata, "status": "accepted", "reasons": [], "before": metrics, "after": metrics,
    }), encoding="utf-8")
    (rejected / "report.json").write_text(json.dumps({
        **scan_metadata, "status": "unverified", "reasons": ["Insufficient overlap"],
        "before": metrics, "after": None,
    }), encoding="utf-8")
    write_aligned_ply(source, accepted / "aligned_source.ply", input_pose, finite_count=3)
    return accepted, rejected


def test_after_view_agrees_with_aligned_export(saved_pair):
    from geometry_aligner.viewer.model import load_preview

    run = read_result(saved_pair[0])
    preview = load_preview(run)
    original = next(iter_vertex_blocks(run.source_path))
    exported = next(iter_vertex_blocks(run.aligned_source_path))
    finite_vertices = np.flatnonzero(np.isfinite(original.xyz).all(axis=1))
    sample_in_export = np.searchsorted(finite_vertices, preview.source.indices)
    np.testing.assert_array_equal(preview.source.indices, [0, 2, 3])
    np.testing.assert_array_equal(preview.source.indices, preview.aligned_source.indices)
    np.testing.assert_array_equal(preview.source.rgb, preview.aligned_source.rgb)
    np.testing.assert_array_equal(preview.aligned_source.rgb, exported.rgb[sample_in_export])
    np.testing.assert_allclose(preview.aligned_source.xyz_m,
                               exported.xyz[sample_in_export] * run.target_m_per_unit)
    np.testing.assert_allclose(preview.source.xyz_m, [[0, 0, 0], [1, 0, 0], [0, 2, 0]])
    np.testing.assert_allclose(preview.target.xyz_m, exported.xyz)


def test_unverified_view_hides_after(saved_pair, window):
    window.open_run(saved_pair[1])
    _wait_for(lambda: window.displayed_result_dir == saved_pair[1])
    assert "Insufficient overlap" in window.run_status.text()
    assert "unavailable" in window.after_title.text().lower()
    assert not window.after_actors
    assert window.before_actors
    values = window.stats_panel.values
    _wait_for(lambda: values["fscore", "before"].text() == "0.0%")
    assert values["fscore", "after"].text() == "—"
    assert "unavailable" in window.stats_panel.status.text()


def test_comparison_stats_populate_and_follow_fscore_cutoff(saved_pair, window):
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    values = panel.values
    _wait_for(lambda: values["fscore", "after"].text() == "100.0%")
    assert panel.cutoff.value() == 45.
    assert values["c2c_mean_m", "after"].text() == "0.000"
    assert values["fscore", "before"].text() == "0.0%"
    assert values["pointssim_geometry", "after"].text() == "1.000"
    assert ("pointssim_luminance", "after") not in values
    panel.cutoff.setValue(500.)
    assert values["fscore", "before"].text() == "33.3%"
    assert values["fscore", "after"].text() == "100.0%"


def test_metric_roi_applies_in_reference_frame_and_can_be_cleared(saved_pair, window):
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    values = panel.values
    _wait_for(lambda: values["fscore", "after"].text() == "100.0%")
    panel.cutoff.setValue(20.)
    controls = panel.roi_controls
    controls.edit_button.click()
    assert controls.editor.isVisibleTo(controls)
    for field, value in zip(controls.fields, ("-2", "0.2", "-0.3", "0.9", "0.25", "0.35")):
        field.setText(value)
    controls.apply_button.click()
    _wait_for(lambda: values["fscore", "after"].text() == "100.0%")
    assert values["fscore", "before"].text() == "—"
    assert "0 before" in panel.status.text()
    assert "3 after" in panel.status.text()
    assert panel.cutoff.value() == 20.
    assert all("metric-roi" in renderer.actors for renderer in window.plotter.renderers)
    assert window.before_actors["source"].mapper.dataset.n_points == 3
    controls.clear_button.click()
    _wait_for(lambda: values["fscore", "before"].text() == "0.0%")
    assert all("metric-roi" not in renderer.actors for renderer in window.plotter.renderers)
    assert panel.cutoff.value() == 20.


def test_shared_voxel_checkbox_recalculates_metrics_and_keeps_fscore_cutoff(saved_pair, window):
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    _wait_for(lambda: panel.values["fscore", "after"].text() == "100.0%")
    panel.cutoff.setValue(20.)
    assert not panel.shared_voxels.isChecked()
    panel.shared_voxels.click()
    _wait_for(lambda: "Source 100.0% · Reference 100.0%" in panel.status.text())
    assert "15 mm" in panel.status.text()
    assert panel.values["fscore", "before"].text() == "0.0%"
    assert panel.cutoff.value() == 20.
    panel.shared_voxels.click()
    _wait_for(lambda: panel.cutoff.isEnabled())
    assert "Shared voxels" not in panel.status.text()
    assert panel.cutoff.value() == 20.


def test_voxel_size_steps_from_the_saved_run_default(saved_pair, window):
    accepted, unverified = saved_pair
    report_path = unverified / "report.json"
    report = read_result(unverified).report
    report["configuration"] = {"voxel_size_m": .0275}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    panel = window.stats_panel
    window.open_run(accepted)
    _wait_for(lambda: window.displayed_result_dir == accepted)
    panel.shared_voxels.click()
    assert panel.voxel_default_label.text() == "Run default 15 mm"
    assert panel.voxel_size.value() == 15.
    panel.voxel_size.stepUp()
    assert panel.voxel_size.value() == 16.5
    panel.voxel_size.stepDown()
    panel.voxel_size.stepDown()
    assert panel.voxel_size.value() == 13.5
    _wait_for(lambda: "13.5 mm grid" in panel.status.text())
    panel.use_voxel_default.click()
    assert panel.voxel_size.value() == 15.

    window.open_run(unverified)
    _wait_for(lambda: window.displayed_result_dir == unverified)
    assert panel.voxel_default_label.text() == "Run default 27.5 mm"
    assert panel.voxel_size.value() == 27.5
    panel.voxel_size.stepUp()
    assert panel.voxel_size.value() == 30.25

    window.open_run(accepted)
    _wait_for(lambda: window.displayed_result_dir == accepted)
    assert panel.voxel_default_label.text() == "Run default 15 mm"
    assert panel.voxel_size.value() == 30.25
    panel.voxel_size.stepDown()
    assert panel.voxel_size.value() == 28.75

    panel.voxel_size.setValue(27.5)
    window.open_run(unverified)
    _wait_for(lambda: window.displayed_result_dir == unverified)
    assert panel.voxel_size.value() == 27.5
    window.open_run(accepted)
    _wait_for(lambda: window.displayed_result_dir == accepted)
    assert panel.voxel_size.value() == 27.5


def test_voxel_controls_and_discarded_display_share_the_metric_selection(saved_pair, window):
    run = read_result(saved_pair[0])
    xyz = [[.1, -.2, .3], [.1, .8, .3], [-1.947, -.2, .3]]
    make_ply(run.target_path, xyz, np.zeros((3, 3), dtype=np.uint8), kind="double")
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    _wait_for(lambda: panel.cutoff.isEnabled())
    assert window.after_actors["source"].mapper.dataset.n_points == 3
    panel.shared_voxels.click()
    _wait_for(lambda: "Source 66.7% · Reference 66.7%" in panel.status.text())
    assert window.after_actors["source"].mapper.dataset.n_points == 2
    discarded = window.plotter.renderers[1].actors["discarded-source"]
    assert discarded.mapper.dataset.n_points == 1
    assert not discarded.visibility
    panel.show_discarded.click()
    assert discarded.visibility
    assert panel.cutoff.isEnabled()
    window.source_visible.click()
    assert not discarded.visibility
    window.source_visible.click()
    assert discarded.visibility
    panel.neighbor_cells.setValue(4)
    _wait_for(lambda: "Source 100.0% · Reference 100.0%" in panel.status.text())
    assert window.after_actors["source"].mapper.dataset.n_points == 3
    panel.neighbor_cells.setValue(1)
    panel.voxel_size.setValue(100.)
    _wait_for(lambda: "100 mm grid" in panel.status.text())
    assert window.after_actors["source"].mapper.dataset.n_points == 3
    panel.shared_voxels.click()
    _wait_for(lambda: panel.cutoff.isEnabled())
    assert "discarded-source" not in window.plotter.renderers[1].actors
    assert window.after_actors["source"].mapper.dataset.n_points == 3


def test_no_shared_voxels_can_still_display_discarded_points(saved_pair, window):
    run = read_result(saved_pair[0])
    xyz = [[10., 10., 10.], [10., 11., 10.], [10., 10., 11.]]
    make_ply(run.target_path, xyz, np.zeros((3, 3), dtype=np.uint8), kind="double")
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    _wait_for(lambda: panel.cutoff.isEnabled())
    panel.shared_voxels.click()
    _wait_for(lambda: "No shared occupied voxels." in panel.status.text())
    assert not panel.cutoff.isEnabled()
    assert not window.after_actors["source"].visibility
    assert not window.after_actors["target"].visibility
    panel.show_discarded.click()
    for role in ("source", "target"):
        assert window.plotter.renderers[1].actors[f"discarded-{role}"].visibility
    panel.shared_voxels.click()
    _wait_for(lambda: panel.cutoff.isEnabled())
    assert all(actor.visibility for actor in window.after_actors.values())


def test_metric_roi_rotation_changes_the_sample_and_the_outline(saved_pair, window):
    window.open_run(saved_pair[0])
    panel = window.stats_panel
    controls = panel.roi_controls
    _wait_for(lambda: panel.values["fscore", "after"].text() == "100.0%")
    controls.edit_button.click()
    for field, value in zip(controls.fields, ("-0.5", "0.7", "0.2", "0.4", "0.25", "0.35")):
        field.setText(value)
    controls.apply_button.click()
    _wait_for(lambda: "0 after" in panel.status.text())
    controls.edit_button.click()
    controls.angle_fields[2].setText("90")
    controls.apply_button.click()
    _wait_for(lambda: "2 after" in panel.status.text())
    assert panel.values["fscore", "after"].text() == "100.0%"
    for renderer in window.plotter.renderers:
        outline = renderer.actors["metric-roi"].mapper.dataset
        np.testing.assert_allclose(outline.bounds, [0., .2, -.3, .9, .25, .35], atol=1e-6)
    controls.edit_button.click()
    assert float(controls.angle_fields[2].text()) == 90.


def test_moved_input_relink_is_read_only(saved_pair, tmp_path):
    from geometry_aligner.viewer.model import MissingScanError, load_preview

    result = saved_pair[0]
    run = read_result(result)
    relocated = run.source_path.rename(tmp_path / "relocated.ply")
    paths = [relocated, run.target_path, *result.iterdir()]
    before = [path.read_bytes() for path in paths]
    with pytest.raises(MissingScanError) as failure:
        load_preview(run)
    assert failure.value.scan == "source"
    assert failure.value.path == run.source_path
    preview = load_preview(run, source_override=relocated)
    assert preview.source.path == relocated
    assert "identity could not be verified" in " ".join(preview.warnings)
    assert read_result(result).source_path == run.source_path
    assert not run.source_path.exists()
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("role", ["source", "target"])
@pytest.mark.parametrize("relink", [False, True])
def test_preview_rejects_same_size_scan_with_different_content(saved_pair, tmp_path, role, relink):
    from geometry_aligner.viewer.model import ScanPreviewError, load_preview

    result = saved_pair[0]
    original = read_result(result)
    report_path = result / "report.json"
    report = original.report
    report["scan_sha256"] = {
        "source": hashlib.sha256(original.source_path.read_bytes()).hexdigest(),
        "target": hashlib.sha256(original.target_path.read_bytes()).hexdigest(),
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    run = read_result(result)
    path = getattr(run, f"{role}_path")
    overrides = {}
    if relink:
        path = path.rename(tmp_path / "renamed.ply")
        overrides[f"{role}_override"] = path
        assert load_preview(run, **overrides).aligned_source is not None
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ScanPreviewError, match="does not match"):
        load_preview(run, **overrides)


def test_legacy_relink_checks_stored_finite_count(saved_pair, tmp_path):
    from geometry_aligner.viewer.model import ScanPreviewError, load_preview

    result = saved_pair[0]
    report_path = result / "report.json"
    report = read_result(result).report
    report["counts"] = {"source_input": 4, "source_finite": 3}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    replacement = tmp_path / "replacement.ply"
    make_ply(replacement, np.zeros((4, 3)), np.zeros((4, 3)))
    with pytest.raises(ScanPreviewError, match="finite vertex count"):
        load_preview(read_result(result), source_override=replacement)


def test_preview_respects_cap_with_stable_indices(saved_pair):
    from geometry_aligner.viewer.model import load_preview

    run = read_result(saved_pair[0])
    # More than one PLY block, with the sparse region at the end of the file.
    xyz = np.zeros((270_000, 3))
    xyz[-100:, 0] = 100_000
    rgb = np.random.default_rng(42).integers(0, 256, size=xyz.shape, dtype=np.uint8)
    make_ply(run.source_path, xyz, rgb)
    first = load_preview(run, max_points_per_cloud=8)
    second = load_preview(run, max_points_per_cloud=8)
    assert len(first.source.indices) == 8
    assert len(first.target.indices) <= 8
    assert first.source.xyz_m[:, 0].max() > 80
    np.testing.assert_array_equal(first.source.indices, second.source.indices)
    np.testing.assert_array_equal(first.source.rgb, rgb[first.source.indices])
    np.testing.assert_array_equal(first.source.indices, first.aligned_source.indices)


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyvistaqt")
    from geometry_aligner.viewer.window import ComparisonWindow

    app = widgets.QApplication.instance() or widgets.QApplication([])
    window = ComparisonWindow(off_screen=True)
    yield window
    window.close()
    app.processEvents()


def _wait_for(condition):
    from PySide6.QtWidgets import QApplication

    deadline = monotonic() + 10
    while not condition():
        assert monotonic() < deadline, "timed out waiting for the viewer"
        QApplication.processEvents()
        sleep(.01)


@pytest.mark.parametrize("stage", ["load_preview", "compare_preview"])
def test_stale_viewer_worker_is_ignored(saved_pair, window, monkeypatch, stage):
    from PySide6.QtWidgets import QApplication
    from geometry_aligner.viewer import window as viewer

    accepted, rejected = saved_pair
    work = getattr(viewer, stage)
    first_started, release_first = Event(), Event()

    def finish_first_last(input_data, **kwargs):
        run = input_data if stage == "load_preview" else input_data.run
        if run.result_dir == accepted:
            first_started.set()
            assert release_first.wait(10)
        return work(input_data, **kwargs)

    monkeypatch.setattr(viewer, stage, finish_first_last)
    window.open_run(accepted)
    try:
        _wait_for(first_started.is_set)
        window.open_run(rejected)
        _wait_for(lambda: window.stats_panel.cutoff.isEnabled())
    finally:
        release_first.set()
    assert window.load_pool.waitForDone(10_000)
    QApplication.processEvents()
    assert window.displayed_result_dir == rejected
    assert not window.after_actors
    assert window.stats_panel.values["fscore", "after"].text() == "—"


def test_linked_views_share_camera_target_and_display_controls(saved_pair, window):
    accepted = saved_pair[0]
    window.open_run(accepted)
    _wait_for(lambda: window.displayed_result_dir == accepted)
    before, after = window.plotter.renderers
    assert before.camera is after.camera
    before.camera.Azimuth(20)
    before.camera.Zoom(1.3)
    before.camera.focal_point = (.3, .2, .1)
    assert after.camera.focal_point == (.3, .2, .1)
    target = window.before_actors["target"]
    after_target = window.after_actors["target"]
    target.mapper.update()
    after_target.mapper.update()
    np.testing.assert_array_equal(target.mapper.dataset.points, after_target.mapper.dataset.points)
    window.reset_button.click()
    np.testing.assert_allclose(after.camera.focal_point, target.mapper.dataset.center)
    window.point_size.setValue(5)
    window.source_visible.click()
    window.target_visible.click()
    window.original_rgb.click()
    for actors in (window.before_actors, window.after_actors):
        for actor in actors.values():
            assert actor.prop.point_size == 5
            assert not actor.visibility
            assert actor.mapper.scalar_visibility


def test_alignment_dialog_selects_paths_and_avoids_existing_results(saved_pair, window, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog
    from geometry_aligner.viewer.alignment import AlignmentDialog

    run = read_result(saved_pair[0])
    checkpoint = tmp_path / "weights.tar"
    checkpoint.touch()
    monkeypatch.setenv("GEOMETRY_ALIGNER_GEDI_CHECKPOINT", str(checkpoint))
    parent = tmp_path / "My Results"
    parent.mkdir()
    (parent / "source-to-target").mkdir()
    selected = iter([run.source_path, run.target_path])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(selected)), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(parent))

    dialog = AlignmentDialog(window)
    dialog.source_browse.click()
    dialog.target_browse.click()
    dialog.destination_browse.click()
    dialog.name_field.setText("source-to-target")
    dialog.show()
    dialog.destination_browse.setFocus()
    QApplication.processEvents()
    QTest.keyClick(dialog.destination_browse, Qt.Key.Key_Return)
    assert dialog.request is None
    assert "already exists" in dialog.error_label.text()
    dialog.name_field.clear()
    dialog.name_field.setFocus()
    QTest.keyClick(dialog.name_field, Qt.Key.Key_Enter)

    assert dialog.request.source == run.source_path
    assert dialog.request.target == run.target_path
    assert dialog.request.output_dir == parent / "source-to-target-2"
    assert dialog.request.checkpoint == checkpoint
    args = dialog.request.arguments()
    assert args[:2] == ["-m", "geometry_aligner"]
    assert args[args.index("--output-dir") + 1] == str(dialog.request.output_dir)
    assert "--source-unit" not in args and "--target-unit" not in args
    assert not dialog.request.output_dir.exists()


def test_rerun_prefills_saved_settings_and_uses_a_new_folder(saved_pair, window, tmp_path, monkeypatch):
    from geometry_aligner.viewer.alignment import AlignmentDialog

    accepted = saved_pair[0]
    original = read_result(accepted)
    checkpoint = tmp_path / "weights.tar"
    checkpoint.touch()
    report_path = accepted / "report.json"
    original.report.update(
        configuration={"checkpoint": str(checkpoint), "voxel_size_m": .01, "seed": 77},
        unit_selection={"source": "automatic", "target": "explicit"},
    )
    report_path.write_text(json.dumps(original.report), encoding="utf-8")
    saved_report = report_path.read_bytes()

    def edit_settings(dialog):
        assert dialog.source_field.text() == str(original.source_path)
        assert dialog.target_field.text() == str(original.target_path)
        assert dialog.destination_field.text() == str(accepted.parent)
        assert dialog.checkpoint_field.text() == str(checkpoint)
        assert dialog.source_unit_field.text() == "auto"
        assert dialog.target_unit_field.text() == "m"
        assert float(dialog.settings_fields["voxel_size_m"].text()) == .01
        assert dialog.settings_fields["seed"].text() == "77"
        dialog.source_unit_field.setText("0.001")
        dialog.settings_fields["voxel_size_m"].setText("0")
        dialog.accept()
        assert dialog.request is None
        assert "positive" in dialog.error_label.text()
        dialog.settings_fields["voxel_size_m"].setText("0.02")
        dialog.accept()
        return dialog.result()

    requests = []
    monkeypatch.setattr(AlignmentDialog, "exec", edit_settings)
    monkeypatch.setattr(window, "_start_alignment", requests.append)
    window.open_run(accepted)
    _wait_for(window.rerun_button.isEnabled)
    window.rerun_button.click()
    request, = requests
    assert request.output_dir.parent == accepted.parent
    assert request.output_dir != accepted
    args = request.arguments()
    assert float(args[args.index("--voxel-size") + 1]) == .02
    assert float(args[args.index("--source-unit") + 1]) == .001
    assert args[args.index("--target-unit") + 1] == "m"
    assert args[args.index("--seed") + 1] == "77"
    assert report_path.read_bytes() == saved_report


@pytest.mark.parametrize("exit_code", [0, 2, 1])
def test_align_button_runs_background_process_and_opens_result(
    saved_pair, window, tmp_path, monkeypatch, exit_code,
):
    from geometry_aligner.viewer import window as viewer
    from geometry_aligner.viewer.alignment import AlignmentRequest

    accepted, unverified = saved_pair
    source_result = unverified if exit_code == 2 else accepted
    run = read_result(source_result)
    output = tmp_path / "New result folder"
    request = AlignmentRequest(run.source_path, run.target_path, output, tmp_path / "weights.tar")

    class ChosenPaths:
        def __init__(self, parent):
            self.request = request

        def exec(self):
            return 1

    monkeypatch.setattr(viewer, "AlignmentDialog", ChosenPaths)
    if exit_code == 1:
        code = 'import sys; sys.stderr.write("Invalid scan header\\n"); sys.exit(1)'
    else:
        code = 'import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2]); sys.exit(int(sys.argv[3]))'
    monkeypatch.setattr(AlignmentRequest, "arguments", lambda self: [
        "-c", code, str(source_result), str(output), str(exit_code),
    ])
    window.alignment_process.setProgram(sys.executable)

    window.align_button.click()
    assert not window.align_button.isEnabled()
    assert "Aligning" in window.run_status.text()
    _wait_for(window.align_button.isEnabled)

    if exit_code == 1:
        assert "Invalid scan header" in window.run_status.text()
        assert window.displayed_result_dir is None
        assert not output.exists()
    else:
        _wait_for(lambda: window.displayed_result_dir == output)
        assert window.before_actors
        assert bool(window.after_actors) == (exit_code == 0)


def test_manual_point_pairs_button_runs_alignment_and_opens_result(saved_pair, window, monkeypatch):
    from geometry_aligner.viewer.point_pairs import PointPairsDialog

    original = saved_pair[0]
    original_report = (original / "report.json").read_bytes()

    def pick_landmarks(dialog):
        for actor in dialog._actors:
            assert actor.mapper.scalar_visibility
            colors = actor.mapper.dataset.active_scalars
            assert len(colors) == actor.mapper.dataset.n_points
            assert np.ptp(colors) > 0
        source, target = [actor.mapper.dataset.points for actor in dialog._actors]
        dialog._record_pick(1, target[0])
        assert not dialog.pairs and dialog.pending is None
        dialog._record_pick(0, source[0])
        dialog.point_size.setValue(8)
        assert all(actor.prop.point_size == 8 for actor in dialog._actors)
        np.testing.assert_array_equal(dialog.pending, source[0])
        dialog.undo.click()
        assert dialog.pending is None
        for left, right in zip(source, target):
            dialog._record_pick(0, left)
            dialog._record_pick(1, right)
        assert dialog.save.isEnabled()
        for side, renderer in enumerate(dialog.plotter.renderers):
            assert f"landmarks-{side}-labels" in renderer.actors
        dialog.save.click()
        return dialog.result()

    monkeypatch.setattr(PointPairsDialog, "exec", pick_landmarks)
    window.open_run(original)
    _wait_for(window.manual_button.isEnabled)
    window.manual_button.click()
    assert not window.manual_button.isEnabled()
    output = original.with_name("accepted-manual")
    _wait_for(lambda: window.displayed_result_dir == output)
    result = read_result(output)
    assert result.report["manual_point_pairs"]["pair_rmse_m"] < 1e-10
    assert len(result.report["manual_point_pairs"]["pairs_m"]) == 3
    assert (original / "report.json").read_bytes() == original_report


def test_manual_picker_flags_rejected_pairs_and_can_remove_one(saved_pair, window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from geometry_aligner.manual_pairs import align_saved_point_pairs
    from geometry_aligner.viewer.model import load_preview
    from geometry_aligner.viewer.point_pairs import PointPairsDialog

    run = read_result(saved_pair[0])
    preview = load_preview(run)
    source = np.insert(preview.aligned_source.xyz_m, 1, [.1, -.2, 1.3], axis=0)
    target = np.insert(preview.target.xyz_m, 1, [.1, -.2, 1.8], axis=0)
    output = tmp_path / "bad-pairs"
    with pytest.raises(ValueError, match="Landmark pair 2.*45 mm"):
        align_saved_point_pairs(run.result_dir, output, source, target)
    assert not output.exists()

    dialog = PointPairsDialog(window, preview, off_screen=True)
    try:
        for left, right in zip(source, target):
            dialog._record_pick(0, left)
            dialog._record_pick(1, right)
        assert not dialog.save.isEnabled()
        assert "Pair 2" in dialog.status.text()
        assert "45 mm" in dialog.status.text()

        def choose_pair(_parent, _title, _label, default, minimum, maximum):
            assert (default, minimum, maximum) == (2, 1, 4)
            return 2, True

        monkeypatch.setattr(QInputDialog, "getInt", choose_pair)
        dialog.remove_pair.click()
        np.testing.assert_array_equal(np.asarray(dialog.pairs)[:, 0], preview.aligned_source.xyz_m)
        np.testing.assert_array_equal(np.asarray(dialog.pairs)[:, 1], preview.target.xyz_m)
        assert dialog.save.isEnabled()
    finally:
        dialog.reject()
