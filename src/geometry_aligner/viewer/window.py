"""Qt alignment controls and linked VTK comparison viewports."""

import json
from math import isfinite
import os
from pathlib import Path
import sys

import numpy as np
from PySide6.QtCore import QObject, QProcess, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea, QSpinBox,
    QVBoxLayout, QWidget,
)
import pyvista as pv
from pyvistaqt import QtInteractor

from ..registration import RegistrationConfig
from ..results import SavedRun, read_result
from .alignment import AlignmentDialog, AlignmentRequest
from .model import CloudSample, ComparisonPreview, ScanPreviewError, load_preview
from .point_pairs import PointPairsDialog
from .statistics import ComparisonStatistics, MetricROI, SharedVoxelCoverage, compare_preview
from .stats_panel import ComparisonStatsPanel


_CLOUD_COLORS = {"source": "#f0ac62", "target": "#63c9e8"}
_DISCARDED_COLORS = {"source": "#806147", "target": "#3e6576"}
_ROI_COLOR = "#e1c2ff"
_ROI_ACTOR = "metric-roi"
_STYLE = """
QMainWindow, QDialog { background: #19212c; }
QLabel, QCheckBox { color: #e8eef5; }
QLabel[muted="true"] { color: #b5c3d2; }
QLabel[heading="true"] { font-size: 15px; font-weight: 600; }
QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #263547; color: #e8eef5; border: 1px solid #4a6078;
    border-radius: 4px; padding: 5px 9px;
}
QPushButton:hover { background: #354a61; }
QPushButton:disabled { color: #8290a1; }
QPushButton[primary="true"] { background: #175674; border-color: #428aa7; }
QPushButton[primary="true"]:hover { background: #216c8d; }
QFrame#comparisonStats { background: #202b39; border: 1px solid #405065; border-radius: 4px; }
QScrollArea#statsScroll, QWidget#statsScrollViewport { background: #19212c; }
"""


class _LoadSignals(QObject):
    finished = Signal(int, object, object)


class _LoadRun(QRunnable):
    def __init__(self, request: int, path: Path, overrides: dict[str, Path]):
        super().__init__()
        self.request = request
        self.path = path
        self.overrides = overrides
        self.signals = _LoadSignals()

    def run(self) -> None:
        run = None
        try:
            run = read_result(self.path)
            outcome = load_preview(run, **self.overrides)
        except (ValueError, OSError, FloatingPointError) as error:
            outcome = error
        self.signals.finished.emit(self.request, run, outcome)


class _StatisticsSignals(QObject):
    finished = Signal(int, object)


class _CalculateStatistics(QRunnable):
    def __init__(
        self, request: int, preview: ComparisonPreview, roi: MetricROI | None, shared_voxel_m: float | None,
        neighbor_cells: int,
    ):
        super().__init__()
        self.request = request
        self.preview = preview
        self.roi = roi
        self.shared_voxel_m = shared_voxel_m
        self.neighbor_cells = neighbor_cells
        self.signals = _StatisticsSignals()

    def run(self) -> None:
        try:
            result = compare_preview(
                self.preview, roi=self.roi, shared_voxel_m=self.shared_voxel_m, neighbor_cells=self.neighbor_cells,
            )
        except (ValueError, FloatingPointError, MemoryError) as error:
            result = error
        self.signals.finished.emit(self.request, result)


def _label(text: str = "", *, muted: bool = False, heading: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setProperty("muted", muted)
    label.setProperty("heading", heading)
    return label


def _metric_text(metrics: dict | None) -> str:
    if metrics is None:
        return "Metrics unavailable"
    rmse, median = metrics["rmse_m"], metrics["median_m"]
    rmse_text = "—" if rmse is None else f"{rmse:.4g} m"
    median_text = "—" if median is None else f"{median:.4g} m"
    return (
        f"Registration overlap  S→T {metrics['source_overlap']:.1%}   T→S {metrics['target_overlap']:.1%}\n"
        f"Inlier RMSE {rmse_text}   Median {median_text}   Cutoff {metrics['cutoff_m']:.4g} m"
    )


class ComparisonWindow(QMainWindow):
    def __init__(self, *, off_screen: bool = False):
        super().__init__()
        self.setWindowTitle("Geometry Aligner")
        self.resize(1240, 780)
        self.setStyleSheet(_STYLE)
        self._request = 0
        self._path: Path | None = None
        self._overrides: dict[str, Path] = {}
        self._missing_scan: ScanPreviewError | None = None
        self._preview: ComparisonPreview | None = None
        self._roi: MetricROI | None = None
        self._roi_widget = None
        self.displayed_result_dir: Path | None = None
        self._alignment_output: Path | None = None
        self._close_after_alignment = False
        self.alignment_process = QProcess(self)
        self.alignment_process.setProgram(sys.executable)
        self.alignment_process.finished.connect(self._finish_alignment)
        self.alignment_process.errorOccurred.connect(self._alignment_process_error)
        self.load_pool = QThreadPool(self)
        self.load_pool.setMaxThreadCount(2)
        self.before_actors: dict[str, pv.Actor] = {}
        self.after_actors: dict[str, pv.Actor] = {}
        self._full_cloud_data: tuple[dict[str, pv.PolyData], ...] = ({}, {})
        self._discarded_actors: tuple[dict[str, pv.Actor], ...] = ({}, {})

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.align_button = QPushButton("Align scans…")
        self.align_button.setProperty("primary", True)
        self.align_button.clicked.connect(self._choose_alignment)
        toolbar.addWidget(self.align_button)
        self.rerun_button = QPushButton("Rerun alignment…")
        self.rerun_button.setEnabled(False)
        self.rerun_button.clicked.connect(self._choose_rerun)
        toolbar.addWidget(self.rerun_button)
        self.manual_button = QPushButton("Manual point pairs…")
        self.manual_button.setEnabled(False)
        self.manual_button.clicked.connect(self._choose_point_pairs)
        toolbar.addWidget(self.manual_button)
        self.open_button = QPushButton("Open result folder…")
        self.open_button.clicked.connect(self._choose_run)
        toolbar.addWidget(self.open_button)
        self.reset_button = QPushButton("Reset to target")
        self.reset_button.clicked.connect(self._reset_camera)
        self.reset_button.setEnabled(False)
        toolbar.addWidget(self.reset_button)
        toolbar.addStretch()

        toolbar.addWidget(_label("Point size"))
        self.point_size = QSpinBox()
        self.point_size.setRange(1, 12)
        self.point_size.setValue(2)
        self.point_size.valueChanged.connect(self._update_display)
        toolbar.addWidget(self.point_size)
        self.source_visible = QCheckBox("Source")
        self.target_visible = QCheckBox("Target")
        self.original_rgb = QCheckBox("Original RGB")
        for checkbox, scan in ((self.source_visible, "source"), (self.target_visible, "target")):
            checkbox.setChecked(True)
            checkbox.setStyleSheet(f"color: {_CLOUD_COLORS[scan]}")
        for control in (self.source_visible, self.target_visible, self.original_rgb):
            control.toggled.connect(self._update_display)
            toolbar.addWidget(control)

        self.run_status = _label("Choose two scans to align or open a saved result.", heading=True)
        self.run_status.setWordWrap(True)
        self.run_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.scan_details = _label(muted=True)
        self.scan_details.setWordWrap(True)
        self.scan_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.run_status)
        layout.addWidget(self.scan_details)
        self.relink_button = QPushButton()
        self.relink_button.clicked.connect(self._choose_scan)
        layout.addWidget(self.relink_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.relink_button.hide()

        self.before_title = _label("Before alignment", heading=True)
        self.after_title = _label("After alignment", heading=True)
        self.before_metrics = _label(muted=True)
        self.after_metrics = _label(muted=True)
        self.before_metrics.setWordWrap(True)
        self.after_metrics.setWordWrap(True)
        review = QHBoxLayout()
        layout.addLayout(review, 1)
        viewports = QVBoxLayout()
        review.addLayout(viewports, 1)
        self.stats_panel = ComparisonStatsPanel()
        self.stats_panel.shared_voxels.toggled.connect(lambda _: self._calculate_statistics())
        self.stats_panel.voxel_size.valueChanged.connect(lambda _: self._calculate_statistics())
        self.stats_panel.neighbor_cells.valueChanged.connect(lambda _: self._calculate_statistics())
        self.stats_panel.show_discarded.toggled.connect(self._update_display)
        controls = self.stats_panel.roi_controls
        controls.edit_requested.connect(self._edit_roi)
        controls.draft_changed.connect(self._place_roi_widget)
        controls.applied.connect(self._apply_roi)
        controls.canceled.connect(self._cancel_roi_edit)
        controls.cleared.connect(lambda: self._apply_roi(None))
        stats_scroll = QScrollArea()
        stats_scroll.setObjectName("statsScroll")
        stats_scroll.viewport().setObjectName("statsScrollViewport")
        stats_scroll.setFrameShape(QFrame.Shape.NoFrame)
        stats_scroll.setWidgetResizable(True)
        stats_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        stats_scroll.setWidget(self.stats_panel)
        stats_scroll.setMinimumWidth(self.stats_panel.minimumWidth() + stats_scroll.verticalScrollBar().sizeHint().width())
        review.addWidget(stats_scroll)
        comparisons = QHBoxLayout()
        viewports.addLayout(comparisons)
        for title, metrics in ((self.before_title, self.before_metrics),
                               (self.after_title, self.after_metrics)):
            panel = QVBoxLayout()
            panel.setSpacing(3)
            panel.addWidget(title)
            panel.addWidget(metrics)
            comparisons.addLayout(panel, 1)

        self.plotter = QtInteractor(central, shape=(1, 2), off_screen=off_screen,
                                    auto_update=False, border=True, border_color="#405065")
        self.plotter.set_background("#0e141d", all_renderers=True)
        self.plotter.link_views()
        viewports.addWidget(self.plotter.interactor, 1)
        viewports.addWidget(_label("Drag to orbit   ·   Middle-drag to pan   ·   Scroll to zoom",
                                   muted=True))

    def _choose_alignment(self) -> None:
        self._show_alignment_dialog(AlignmentDialog(self))

    def _choose_rerun(self) -> None:
        if self._preview is not None:
            self._show_alignment_dialog(AlignmentDialog(self, previous=self._preview))

    def _show_alignment_dialog(self, dialog: AlignmentDialog) -> None:
        if dialog.exec() and dialog.request is not None:
            self._start_alignment(dialog.request)

    def _start_alignment(self, request: AlignmentRequest) -> None:
        self._clear_preview()
        self.scan_details.setText(f"Saving to {request.output_dir}")
        self._start_alignment_process(request.output_dir, request.arguments(),
                                      f"Aligning {request.source.name} → {request.target.name} …")

    def _choose_point_pairs(self) -> None:
        preview = self._preview
        if preview is None:
            return
        dialog = PointPairsDialog(self, preview, off_screen=self.plotter.iren is None)
        if not dialog.exec():
            return
        base = preview.run.result_dir
        stem = f"{base.name}-manual"
        output, index = base.with_name(stem), 2
        while os.path.lexists(output):
            output = base.with_name(f"{stem}-{index}")
            index += 1
        arguments = [
            "-m", "geometry_aligner.manual_pairs", "--result-dir", str(base),
            "--source", str(preview.source.path), "--target", str(preview.target.path),
            "--output-dir", str(output),
            "--pairs-json", json.dumps([left.tolist() + right.tolist() for left, right in dialog.pairs]),
        ]
        self._start_alignment_process(output, arguments, f"Fitting manual point pairs · {output.name} …")

    def _start_alignment_process(self, output: Path, arguments: list[str], message: str) -> None:
        self._alignment_output = output
        self.align_button.setEnabled(False)
        self.rerun_button.setEnabled(False)
        self.manual_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.stats_panel.roi_controls.setEnabled(False)
        self.run_status.setText(message)
        self.alignment_process.setArguments(arguments)
        self.alignment_process.start()

    def _alignment_process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finish_alignment(1, QProcess.ExitStatus.CrashExit)

    def _finish_alignment(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        output = self._alignment_output
        if output is None:
            return
        self._alignment_output = None
        self.align_button.setEnabled(True)
        self.open_button.setEnabled(True)
        if self._close_after_alignment:
            self.close()
        elif exit_status == QProcess.ExitStatus.NormalExit and code in (0, 2):
            self.open_run(output)
        else:
            stderr = bytes(self.alignment_process.readAllStandardError()).decode("utf-8", errors="replace")
            detail = stderr.strip()[-1200:] or (
                self.alignment_process.errorString() if exit_status == QProcess.ExitStatus.CrashExit
                else f"The aligner exited with code {code}."
            )
            self.run_status.setText(f"Alignment failed\n{detail}")
            if self._preview is None:
                self.after_title.setText("After alignment unavailable")
            else:
                self.rerun_button.setEnabled(True)
                self.manual_button.setEnabled({"source", "target"} <= self.before_actors.keys())
                self.stats_panel.roi_controls.setEnabled(bool(self.before_actors.get("target")))

    def _choose_run(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open alignment result folder",
                                                    str(self._path or ""))
        if folder:
            self.open_run(Path(folder))

    def _choose_scan(self) -> None:
        error = self._missing_scan
        if error is None:
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, f"Locate {error.scan} scan", str(error.path.parent), "PLY point clouds (*.ply)",
        )
        if filename:
            self._overrides[f"{error.scan}_override"] = Path(filename)
            self._start_load()

    def open_run(self, path: Path) -> None:
        self._path = path
        self._overrides.clear()
        self._start_load()

    def _clear_preview(self) -> None:
        self._request += 1
        self.load_pool.clear()
        self._preview = None
        self._roi = None
        self._close_roi_editor()
        self.rerun_button.setEnabled(False)
        self.manual_button.setEnabled(False)
        self.stats_panel.roi_controls.setEnabled(False)
        self.displayed_result_dir = None
        self._missing_scan = None
        self.relink_button.hide()
        self.scan_details.clear()
        self.before_metrics.clear()
        self.after_metrics.clear()
        self.stats_panel.reset()
        self.after_title.setText("After alignment")
        self.reset_button.setEnabled(False)
        self.before_actors.clear()
        self.after_actors.clear()
        self._full_cloud_data = ({}, {})
        self._discarded_actors = ({}, {})
        self.plotter.clear()
        self.plotter.render()

    def _start_load(self) -> None:
        self._clear_preview()
        self.run_status.setText(f"Loading {self._path} …")
        worker = _LoadRun(self._request, self._path, self._overrides.copy())
        worker.signals.finished.connect(self._finish_load, Qt.ConnectionType.QueuedConnection)
        self.load_pool.start(worker)

    @Slot(int, object, object)
    def _finish_load(
        self, request: int, run: SavedRun | None, outcome: ComparisonPreview | Exception,
    ) -> None:
        if request != self._request:
            return
        if run is not None:
            status = f"{run.status.capitalize()}  ·  {run.result_dir}"
            if run.report.get("manual_point_pairs"):
                status += "\nManual point-pair alignment"
            if run.reasons:
                status += "\n" + "\n".join(run.reasons)
            self.run_status.setText(status)
            self.before_metrics.setText(_metric_text(run.report["before"]))
            self.after_metrics.setText(_metric_text(run.report["after"]))
        if isinstance(outcome, Exception):
            self.after_title.setText("After alignment unavailable")
            if run is None:
                self.run_status.setText(f"Cannot open result folder\n{outcome}")
            else:
                self.scan_details.setText(str(outcome))
            if isinstance(outcome, ScanPreviewError):
                self._missing_scan = outcome
                self.relink_button.setText(f"Locate {outcome.scan} scan…")
                self.relink_button.show()
            return
        self._display_preview(outcome)
        self._preview = outcome
        self.rerun_button.setEnabled(True)
        self.manual_button.setEnabled({"source", "target"} <= self.before_actors.keys())
        self.stats_panel.roi_controls.setEnabled(bool(self.before_actors.get("target")))
        configuration = outcome.run.report.get("configuration")
        size = configuration.get("voxel_size_m") if isinstance(configuration, dict) else None
        default_size = size if type(size) in (float, int) and isfinite(size) and size > 0 else (
            RegistrationConfig.voxel_size_m
        )
        self.stats_panel.set_run_voxel_default(default_size)
        metrics = outcome.run.report["after"] or outcome.run.report["before"]
        self._calculate_statistics(cutoff_m=metrics["cutoff_m"] if metrics else .045)

    def _calculate_statistics(self, *, cutoff_m: float | None = None) -> None:
        if self._preview is None:
            return
        self._request += 1
        self.load_pool.clear()
        message = "Calculating ROI statistics…" if self._roi is not None else "Calculating comparison statistics…"
        shared_voxel_m = None
        if self.stats_panel.shared_voxels.isChecked():
            shared_voxel_m = self.stats_panel.voxel_size_m
            message = "Calculating shared-voxel statistics…"
        elif any(self._discarded_actors):
            self._display_shared_voxels(None)
        self.stats_panel.reset(message, cutoff_m=cutoff_m)
        worker = _CalculateStatistics(
            self._request, self._preview, self._roi, shared_voxel_m, self.stats_panel.neighbor_cells.value(),
        )
        worker.signals.finished.connect(self._finish_statistics, Qt.ConnectionType.QueuedConnection)
        self.load_pool.start(worker)

    @Slot(int, object)
    def _finish_statistics(self, request: int, result: ComparisonStatistics | Exception) -> None:
        if request != self._request:
            return
        if isinstance(result, Exception):
            self.stats_panel.reset(f"Statistics unavailable. {result}")
            if any(self._discarded_actors):
                self._display_shared_voxels(None)
        else:
            self.stats_panel.show_statistics(result, roi_active=self._roi is not None)
            if result.shared_coverage is not None:
                self._display_shared_voxels(result.shared_coverage)

    def _edit_roi(self) -> None:
        target = self._full_cloud_data[0].get("target")
        if target is None:
            return
        roi = self._roi
        if roi is None:
            bounds = target.bounds
            padded = []
            for lo, hi in zip(bounds[::2], bounds[1::2]):
                pad = max((hi - lo) * .001, abs(lo) * 1e-6, abs(hi) * 1e-6, 1e-6)
                padded.extend((lo - pad, hi + pad))
            roi = MetricROI(tuple(padded))
        self.stats_panel.roi_controls.begin_edit(roi)
        self._draw_roi(None)
        if self.plotter.iren is not None:
            self.plotter.subplot(0, 1 if self.after_actors else 0)
            self._roi_widget = self.plotter.add_box_widget(
                self._read_roi_widget, bounds=roi.bounds_m, factor=1., rotation_enabled=True,
                color=_ROI_COLOR, pass_widget=True,
            )
            self._roi_widget.GetHandleProperty().SetColor(pv.Color(_ROI_COLOR).float_rgb)
            self._roi_widget.SetHandleSize(.015)
            self._place_roi_widget(roi)

    def _read_roi_widget(self, box: pv.PolyData, widget) -> None:
        # PyVista also calls back during creation, before there has been a drag.
        if widget is self._roi_widget:
            try:
                # VTK supplies six signed-axis face centers after the eight vertices.
                roi = MetricROI.from_face_centers(box.points[8:14])
            except ValueError:
                return
            self.stats_panel.roi_controls.set_roi(roi)

    def _place_roi_widget(self, roi: MetricROI) -> None:
        if self._roi_widget is not None:
            self._roi_widget.PlaceWidget(roi.bounds_m)
            self._roi_widget.SetTransform(pv.Transform(roi.matrix))
            self.plotter.render()

    def _close_roi_editor(self) -> None:
        if self._roi_widget is not None:
            self._roi_widget = None
            self.plotter.clear_box_widgets()
        self.stats_panel.roi_controls.finish_edit(self._roi is not None)

    def _cancel_roi_edit(self) -> None:
        self._close_roi_editor()
        self._draw_roi(self._roi)

    def _apply_roi(self, roi: MetricROI | None) -> None:
        changed = roi != self._roi
        self._roi = roi
        self._close_roi_editor()
        self._draw_roi(roi)
        if changed:
            self._calculate_statistics()

    def _draw_roi(self, roi: MetricROI | None) -> None:
        for renderer in self.plotter.renderers:
            renderer.remove_actor(_ROI_ACTOR, render=False)
        if roi is not None:
            outline = pv.Box(bounds=roi.bounds_m).outline()
            outline.transform(roi.matrix, inplace=True)
            for column in range(2 if self.after_actors else 1):
                self.plotter.subplot(0, column)
                self.plotter.add_mesh(outline, name=_ROI_ACTOR, color=_ROI_COLOR, line_width=2,
                                      pickable=False, reset_camera=False, render=False)
        self.plotter.render()

    def _display_preview(self, preview: ComparisonPreview) -> None:
        scan_details = (
            f"Source  {preview.source.path.name}   ·   {len(preview.source.indices):,} preview points"
            f"        Target  {preview.target.path.name}   ·   {len(preview.target.indices):,} preview points"
        )
        self.scan_details.setText("\n".join((scan_details, *preview.warnings)))
        target = self._point_data(preview.target)
        source = self._point_data(preview.source)
        self.plotter.subplot(0, 0)
        self.before_actors = self._add_clouds(source, target)
        aligned = None
        if preview.aligned_source is None:
            self.after_title.setText("After alignment unavailable")
        else:
            aligned = self._point_data(preview.aligned_source)
            self.plotter.subplot(0, 1)
            self.after_actors = self._add_clouds(aligned, target)
        self._full_cloud_data = tuple(
            {name: mesh for name, mesh in zip(("source", "target"), meshes) if mesh is not None}
            for meshes in ((source, target), (aligned, target))
        )
        self.reset_button.setEnabled(target is not None)
        self._reset_camera()
        self._update_display()
        self.displayed_result_dir = preview.run.result_dir

    @staticmethod
    def _point_data(cloud: CloudSample) -> pv.PolyData | None:
        if cloud.indices.size:
            mesh = pv.PolyData(cloud.xyz_m)
            mesh.point_data["RGB"] = cloud.rgb
            return mesh
        return None

    def _add_clouds(self, source: pv.PolyData | None, target: pv.PolyData | None):
        actors = {}
        for name, mesh in (("target", target), ("source", source)):
            if mesh is None:
                continue
            actor = self.plotter.add_points(
                mesh, scalars="RGB", rgb=True, lighting=False, copy_mesh=False, name=name,
                reset_camera=False, render=False,
            )
            actor.prop.color = _CLOUD_COLORS[name]
            actor.mapper.update()
            actors[name] = actor
        return actors

    def _display_shared_voxels(self, coverage: SharedVoxelCoverage | None) -> None:
        source_rows = (None, None) if coverage is None else (coverage.before_source_rows, coverage.after_source_rows)
        target_rows = None if coverage is None else coverage.target_rows
        for column, (actors, full, discarded) in enumerate(zip(
            (self.before_actors, self.after_actors), self._full_cloud_data, self._discarded_actors,
        )):
            self.plotter.subplot(0, column)
            for name, actor in actors.items():
                mesh = full[name]
                rows = source_rows[column] if name == "source" else target_rows
                old_discarded = discarded.pop(name, None)
                if old_discarded is not None:
                    self.plotter.renderer.remove_actor(old_discarded, render=False)
                if rows is None or rows.size == mesh.n_points:
                    actor.mapper.dataset = mesh
                    actor.mapper.update()
                    continue
                kept = pv.PolyData(mesh.points[rows])
                if rows.size:
                    kept.point_data["RGB"] = mesh.point_data["RGB"][rows]
                actor.mapper.dataset = kept
                actor.mapper.update()
                excluded = np.ones(mesh.n_points, dtype=bool)
                excluded[rows] = False
                discarded[name] = self.plotter.add_points(
                    mesh.points[excluded], name=f"discarded-{name}", color=_DISCARDED_COLORS[name],
                    pickable=False, lighting=False, reset_camera=False, render=False,
                )
        self._update_display()

    def _update_display(self) -> None:
        visible = {"source": self.source_visible.isChecked(), "target": self.target_visible.isChecked()}
        point_size = self.point_size.value()
        for actors in (self.before_actors, self.after_actors):
            for name, actor in actors.items():
                actor.visibility = visible[name] and actor.mapper.dataset.n_points > 0
                actor.prop.point_size = point_size
                actor.mapper.scalar_visibility = self.original_rgb.isChecked()
        for actors in self._discarded_actors:
            for name, actor in actors.items():
                actor.visibility = visible[name] and self.stats_panel.show_discarded.isChecked()
                actor.prop.point_size = max(1, point_size - 1)
        self.plotter.render()

    def _reset_camera(self) -> None:
        renderer = self.plotter.renderers[0]
        target = self._full_cloud_data[0].get("target")
        bounds = target.bounds if target is not None else None
        renderer.view_isometric(bounds=bounds, render=False)
        self.plotter.render()

    def closeEvent(self, event) -> None:
        if self._alignment_output is not None:
            self._close_after_alignment = True
            self.scan_details.setText("The window will close after this alignment finishes.")
            event.ignore()
            return
        self._request += 1
        self.load_pool.clear()
        self._close_roi_editor()
        self.plotter.close()
        super().closeEvent(event)
