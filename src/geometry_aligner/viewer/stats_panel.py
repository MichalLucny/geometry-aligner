"""Before-and-after comparison statistics for the desktop viewer."""

from PySide6.QtCore import QLocale, QSignalBlocker, Qt, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ..registration import RegistrationConfig
from .roi_controls import RoiControls
from .statistics import ComparisonStatistics


_METRICS = (
    ("c2c_mean_m", "C2C mean (mm)",
     "Mean distance from each source point to its nearest reference point."),
    ("c2c_rmse_m", "C2C RMSE (mm)",
     "Root-mean-square source-to-reference distance across all sampled points."),
    ("pointssim_geometry", "PointSSIM geometry",
     "Symmetric similarity of local neighbor-distance variance, from 0 to 1."),
    ("fscore", "F-score", "Harmonic mean of precision and recall at the selected cutoff."),
    ("precision", "Precision", "Fraction of source points strictly within the cutoff of the reference."),
    ("recall", "Recall", "Fraction of reference points strictly within the cutoff of the source."),
    ("hausdorff_m", "Hausdorff (mm)", "Maximum nearest-neighbor distance over both directions."),
    ("hausdorff_96_m", "Hausdorff 96% (mm)",
     "Larger of the two directed 96th-percentile distances, using nearest rank."),
)


class ComparisonStatsPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("comparisonStats")
        self.setMinimumWidth(284)
        self._stats: ComparisonStatistics | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Comparison statistics")
        title.setProperty("heading", True)
        layout.addWidget(title)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.shared_voxels = QCheckBox("Shared occupied voxels")
        self.shared_voxels.setToolTip(
            "Score points where the scans occupy the same or neighboring grid cells.",
        )
        layout.addWidget(self.shared_voxels)
        voxel_controls = QWidget()
        voxel_controls.hide()
        self.shared_voxels.toggled.connect(voxel_controls.setVisible)
        voxel_layout = QGridLayout(voxel_controls)
        voxel_layout.setContentsMargins(0, 0, 0, 0)
        voxel_label = QLabel("Voxel size")
        self.voxel_size = QDoubleSpinBox()
        self.voxel_size.setLocale(QLocale.c())
        self.voxel_size.setDecimals(3)
        self.voxel_size.setRange(.001, 1e9)
        self.voxel_size.setSuffix(" mm")
        self.voxel_size.setKeyboardTracking(False)
        self.voxel_size.setToolTip("The arrows change voxel size by 10% of the run default.")
        voxel_label.setBuddy(self.voxel_size)
        voxel_layout.addWidget(voxel_label, 0, 0)
        voxel_layout.addWidget(self.voxel_size, 1, 0)
        neighbor_label = QLabel("Neighbor cells")
        self.neighbor_cells = QSpinBox()
        self.neighbor_cells.setRange(0, 100)
        self.neighbor_cells.setValue(1)
        self.neighbor_cells.setKeyboardTracking(False)
        self.neighbor_cells.setToolTip("Number of neighboring cells allowed along each axis. Zero requires the same cell.")
        neighbor_label.setBuddy(self.neighbor_cells)
        voxel_layout.addWidget(neighbor_label, 0, 1)
        voxel_layout.addWidget(self.neighbor_cells, 1, 1)
        self.voxel_default_label = QLabel()
        self.voxel_default_label.setProperty("muted", True)
        self.voxel_default_label.setWordWrap(True)
        voxel_layout.addWidget(self.voxel_default_label, 2, 0)
        self.use_voxel_default = QPushButton("Use default")
        self.use_voxel_default.clicked.connect(self._restore_voxel_default)
        voxel_layout.addWidget(self.use_voxel_default, 2, 1)
        self._using_run_default = True
        self.voxel_size.valueChanged.connect(self._mark_voxel_size_edited)
        self.set_run_voxel_default(RegistrationConfig.voxel_size_m)
        self.show_discarded = QCheckBox("Show discarded points")
        self.show_discarded.setToolTip("Draw excluded preview points in muted colors.")
        voxel_layout.addWidget(self.show_discarded, 3, 0, 1, 2)
        layout.addWidget(voxel_controls)
        self.roi_controls = RoiControls()
        layout.addWidget(self.roi_controls)

        cutoff_row = QHBoxLayout()
        cutoff_label = QLabel("F-score cutoff")
        cutoff_row.addWidget(cutoff_label)
        cutoff_row.addStretch()
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setLocale(QLocale.c())
        self.cutoff.setDecimals(3)
        self.cutoff.setRange(0., 1e9)
        self.cutoff.setSuffix(" mm")
        self.cutoff.setSingleStep(1.)
        self.cutoff.setKeyboardTracking(False)
        self.cutoff.setValue(45.)
        self.cutoff.setToolTip("Counts distances strictly below this threshold. Starts at the run's evaluation cutoff.")
        cutoff_label.setBuddy(self.cutoff)
        cutoff_row.addWidget(self.cutoff)
        layout.addLayout(cutoff_row)

        table = QGridLayout()
        table.setHorizontalSpacing(12)
        table.setVerticalSpacing(7)
        table.setColumnStretch(0, 1)
        self.values: dict[tuple[str, str], QLabel] = {}
        for column, stage in enumerate(("before", "after"), start=1):
            table.setColumnMinimumWidth(column, 60)
            heading = QLabel(stage.capitalize())
            heading.setProperty("muted", True)
            table.addWidget(heading, 0, column, Qt.AlignmentFlag.AlignRight)
        for row, (key, name, description) in enumerate(_METRICS, start=1):
            label = QLabel(name)
            label.setToolTip(description)
            table.addWidget(label, row, 0)
            for column, stage in enumerate(("before", "after"), start=1):
                value = QLabel("—")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                value.setToolTip(description)
                value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self.values[key, stage] = value
                table.addWidget(value, row, column)
        layout.addLayout(table)
        layout.addStretch()
        self.cutoff.valueChanged.connect(self._update_fscore)
        self.reset()

    def set_run_voxel_default(self, size_m: float) -> None:
        self._run_default_m = size_m
        size_mm = size_m * 1000
        self._run_default_mm = min(
            self.voxel_size.maximum(), max(self.voxel_size.minimum(), round(size_mm, 3)),
        )
        self.voxel_default_label.setText(f"Run default {size_mm:g} mm")
        self.voxel_size.setSingleStep(max(self.voxel_size.minimum(), round(self._run_default_mm / 10, 3)))
        if self._using_run_default:
            with QSignalBlocker(self.voxel_size):
                self.voxel_size.setValue(self._run_default_mm)

    def _mark_voxel_size_edited(self) -> None:
        self._using_run_default = False

    def _restore_voxel_default(self) -> None:
        self.voxel_size.setValue(self._run_default_mm)
        self._using_run_default = True

    @property
    def voxel_size_m(self) -> float:
        size_mm = self.voxel_size.value()
        return self._run_default_m if size_mm == self._run_default_mm else size_mm / 1000

    def reset(
        self, message: str = "Open a result to compare the source and reference.",
        *, cutoff_m: float | None = None,
    ) -> None:
        self._stats = None
        self.status.setText(message)
        self.cutoff.setEnabled(False)
        if cutoff_m is not None:
            self.cutoff.setValue(cutoff_m * 1000)
        for value in self.values.values():
            value.setText("—")

    def show_statistics(self, stats: ComparisonStatistics, *, roi_active: bool = False) -> None:
        self._stats = stats
        summary = []
        coverage = stats.shared_coverage
        if coverage is not None:
            pose = " · before pose" if stats.after_source_count is None else ""
            cells = coverage.neighbor_cells
            neighborhood = "same cell" if not cells else f"±{cells} {'cell' if cells == 1 else 'cells'}"
            summary.append(f"Shared voxels · {coverage.voxel_size_m * 1000:g} mm grid · {neighborhood}{pose}")
            source = "—" if coverage.source_fraction is None else f"{coverage.source_fraction:.1%}"
            reference = "—" if coverage.target_fraction is None else f"{coverage.target_fraction:.1%}"
            summary.append(f"Retained   Source {source} · Reference {reference}")
            if not (coverage.source_fraction and coverage.target_fraction):
                summary.append("No shared occupied voxels.")
        if roi_active:
            summary.append(f"3D ROI · {stats.target_count:,} reference points")
            source_counts = f"Source points   {stats.source_count:,} before"
            if stats.after_source_count is not None:
                source_counts += f" · {stats.after_source_count:,} after"
            summary.append(source_counts)
        else:
            summary.append(f"Sampled points   {stats.source_count:,} source · {stats.target_count:,} reference")
        neighborhoods = [k for k in (stats.neighbors, stats.after_neighbors) if k is not None and k >= 3]
        if len(set(neighborhoods)) > 1:
            summary.append(f"PointSSIM neighbors   {stats.neighbors} before · {stats.after_neighbors} after")
        elif neighborhoods:
            summary.append(f"PointSSIM neighborhood   {neighborhoods[0]} points")
        needed = "source and reference points inside the ROI" if roi_active else "source and reference points"
        if stats.before is None:
            summary.append(f"Before requires {needed}.")
        if stats.after_source_count is None:
            summary.append("After alignment unavailable")
        elif stats.after is None:
            summary.append(f"After requires {needed}.")
        self.status.setText("\n".join(summary))
        self.cutoff.setEnabled(stats.before is not None or stats.after is not None)
        for stage, pose in (("before", stats.before), ("after", stats.after)):
            if pose is None:
                continue
            for key, _, _ in _METRICS:
                if key in {"fscore", "precision", "recall"}:
                    continue
                value = getattr(pose, key)
                if value is not None:
                    display = value * 1000 if key.endswith("_m") else value
                    self.values[key, stage].setText(f"{display:.3f}")
        self._update_fscore()

    @Slot()
    def _update_fscore(self) -> None:
        if self._stats is None:
            return
        cutoff_m = self.cutoff.value() / 1000
        for stage, pose in (("before", self._stats.before), ("after", self._stats.after)):
            if pose is not None:
                for key, value in zip(("precision", "recall", "fscore"), pose.fscore(cutoff_m)):
                    self.values[key, stage].setText(f"{value:.1%}")
