"""Qt alignment controls and linked VTK comparison viewports."""

from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)
import pyvista as pv
from pyvistaqt import QtInteractor

from ..results import SavedRun, read_result
from .alignment import AlignmentDialog, AlignmentRequest
from .model import CloudSample, ComparisonPreview, ScanPreviewError, load_preview
from .statistics import ComparisonStatistics, compare_preview
from .stats_panel import ComparisonStatsPanel


_CLOUD_COLORS = {"source": "#f0ac62", "target": "#63c9e8"}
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
    finished = Signal(int, object, float)


class _CalculateStatistics(QRunnable):
    def __init__(self, request: int, preview: ComparisonPreview):
        super().__init__()
        self.request = request
        self.preview = preview
        self.signals = _StatisticsSignals()

    def run(self) -> None:
        metrics = self.preview.run.report["after"] or self.preview.run.report["before"]
        cutoff_m = metrics["cutoff_m"] if metrics is not None else .045
        try:
            result = compare_preview(self.preview)
        except (ValueError, FloatingPointError, MemoryError) as error:
            result = error
        self.signals.finished.emit(self.request, result, cutoff_m)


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
        f"Overlap  S→T {metrics['source_overlap']:.1%}   T→S {metrics['target_overlap']:.1%}\n"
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
        review.addWidget(self.stats_panel)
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
        dialog = AlignmentDialog(self)
        if dialog.exec() and dialog.request is not None:
            self._start_alignment(dialog.request)

    def _start_alignment(self, request: AlignmentRequest) -> None:
        self._clear_preview()
        self._alignment_output = request.output_dir
        self.align_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.run_status.setText(f"Aligning {request.source.name} → {request.target.name} …")
        self.scan_details.setText(f"Saving to {request.output_dir}")
        self.alignment_process.setArguments(request.arguments())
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
            self.after_title.setText("After alignment unavailable")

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
        self.stats_panel.reset("Calculating comparison statistics…")
        worker = _CalculateStatistics(request, outcome)
        worker.signals.finished.connect(self._finish_statistics, Qt.ConnectionType.QueuedConnection)
        self.load_pool.start(worker)

    @Slot(int, object, float)
    def _finish_statistics(
        self, request: int, result: ComparisonStatistics | Exception, cutoff_m: float,
    ) -> None:
        if request != self._request:
            return
        if isinstance(result, Exception):
            self.stats_panel.reset(f"Statistics unavailable. {result}")
        else:
            self.stats_panel.show_statistics(result, cutoff_m)

    def _display_preview(self, preview: ComparisonPreview) -> None:
        scan_details = (
            f"Source  {preview.source.path.name}   ·   {len(preview.source.indices):,} displayed"
            f"        Target  {preview.target.path.name}   ·   {len(preview.target.indices):,} displayed"
        )
        self.scan_details.setText("\n".join((scan_details, *preview.warnings)))
        target = self._point_data(preview.target)
        self.plotter.subplot(0, 0)
        self.before_actors = self._add_clouds(self._point_data(preview.source), target)
        if preview.aligned_source is None:
            self.after_title.setText("After alignment unavailable")
        else:
            self.plotter.subplot(0, 1)
            self.after_actors = self._add_clouds(self._point_data(preview.aligned_source), target)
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
            actors[name] = actor
        return actors

    def _update_display(self) -> None:
        visible = {"source": self.source_visible.isChecked(), "target": self.target_visible.isChecked()}
        for actors in (self.before_actors, self.after_actors):
            for name, actor in actors.items():
                actor.visibility = visible[name]
                actor.prop.point_size = self.point_size.value()
                actor.mapper.scalar_visibility = self.original_rgb.isChecked()
        self.plotter.render()

    def _reset_camera(self) -> None:
        renderer = self.plotter.renderers[0]
        target = self.before_actors.get("target")
        bounds = target.mapper.dataset.bounds if target is not None else None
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
        self.plotter.close()
        super().closeEvent(event)
