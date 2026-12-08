"""Pick corresponding landmarks on two independently navigable scans."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QLabel, QPushButton, QSlider, QVBoxLayout,
)
import pyvista as pv
from pyvistaqt import QtInteractor

from ..manual_pairs import fit_point_pairs, point_pair_cutoff_m, point_pair_residuals_m
from .model import ComparisonPreview


_NAMES = ("Source", "Reference")


def _depth_scalars(points: np.ndarray) -> np.ndarray:
    """Normalize depth along the scan's fitted plane normal for coloring."""
    centered = points / (np.abs(points).max() or 1.0)
    centered -= centered.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    normal = axes[:, 0]
    direction = np.copysign(1, normal[np.argmax(np.abs(normal))])
    depth = (centered @ normal) * direction
    low, high = np.percentile(depth, (2, 98))
    if np.isclose(low, high):
        # A flat scan still needs visible landmarks within its plane.
        depth = centered @ axes[:, -1]
        low, high = np.percentile(depth, (2, 98))
    if low == high:
        return np.full(len(points), .5)
    return np.interp(depth, (low, high), (0., 1.))


class PointPairsDialog(QDialog):
    def __init__(self, parent, preview: ComparisonPreview, *, off_screen: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Manual point-pair alignment")
        self.resize(1100, 670)
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.pending: np.ndarray | None = None
        self._cutoff_m = point_pair_cutoff_m(preview.run.report)
        self._worst_pair: int | None = None

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.instruction = QLabel()
        controls.addWidget(self.instruction, 1)
        controls.addWidget(QLabel("Point size"))
        self.point_size = QSlider(Qt.Orientation.Horizontal)
        self.point_size.setAccessibleName("Point size for both scans")
        self.point_size.setRange(1, 12)
        self.point_size.setValue(3)
        self.point_size.setFixedWidth(130)
        controls.addWidget(self.point_size)
        size_label = QLabel(str(self.point_size.value()))
        size_label.setMinimumWidth(size_label.fontMetrics().horizontalAdvance("12"))
        controls.addWidget(size_label)
        self.point_size.valueChanged.connect(lambda value: size_label.setText(str(value)))
        self.point_size.valueChanged.connect(self._set_point_size)
        titles = QHBoxLayout()
        layout.addLayout(titles)
        for title in _NAMES:
            label = QLabel(title)
            label.setProperty("heading", True)
            titles.addWidget(label, 1)

        self.plotter = QtInteractor(self, shape=(1, 2), off_screen=off_screen,
                                    auto_update=False, border=True, border_color="#405065")
        self.plotter.set_background("#0e141d", all_renderers=True)
        layout.addWidget(self.plotter.interactor, 1)
        source = preview.aligned_source if preview.aligned_source is not None else preview.source
        self._actors = []
        for role, cloud in enumerate((source, preview.target)):
            self.plotter.subplot(0, role)
            mesh = pv.PolyData(cloud.xyz_m)
            mesh["Depth"] = _depth_scalars(cloud.xyz_m)
            actor = self.plotter.add_points(
                mesh, scalars="Depth", cmap="turbo", clim=(0., 1.), show_scalar_bar=False,
                point_size=self.point_size.value(), lighting=False, render=False,
            )
            self._actors.append(actor)
            self.plotter.renderer.view_isometric(bounds=mesh.bounds, render=False)
        if self.plotter.iren is not None:
            self.plotter.enable_point_picking(
                callback=self._pick, picker="point", use_picker=True,
                show_message=False, show_point=False, tolerance=.006,
            )
        self.finished.connect(self.plotter.close)

        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.status = QLabel()
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        self.undo = QPushButton("Undo last pick")
        self.undo.clicked.connect(self._undo)
        bottom.addWidget(self.undo)
        self.remove_pair = QPushButton("Remove pair…")
        self.remove_pair.clicked.connect(self._remove_pair)
        bottom.addWidget(self.remove_pair)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.save = buttons.addButton("Align and save", QDialogButtonBox.ButtonRole.AcceptRole)
        self.save.setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        self._update_picks()

    def _set_point_size(self, size: int) -> None:
        for actor in self._actors:
            actor.prop.point_size = size
        self.plotter.render()

    def _pick(self, point, picker) -> None:
        for role, actor in enumerate(self._actors):
            if picker.GetActor() == actor:
                # Read the stored vertex coordinates in the same frame used by the fitter.
                self._record_pick(role, actor.mapper.dataset.points[picker.GetPointId()].copy())
                break

    def _record_pick(self, role: int, point: np.ndarray) -> None:
        expected = 0 if self.pending is None else 1
        if role != expected:
            return
        if any(np.array_equal(point, pair[role]) for pair in self.pairs):
            self.status.setText("That point is already paired. Choose a different landmark.")
            return
        if role == 0:
            self.pending = point
        else:
            self.pairs.append((self.pending, point))
            self.pending = None
        self._update_picks()

    def _undo(self) -> None:
        if self.pending is not None:
            self.pending = None
        elif self.pairs:
            self.pairs.pop()
        self._update_picks()

    def _remove_pair(self) -> None:
        number, confirmed = QInputDialog.getInt(
            self, "Remove landmark pair", "Pair number", self._worst_pair or len(self.pairs),
            1, len(self.pairs),
        )
        if confirmed:
            self.pairs.pop(number - 1)
            self._update_picks()

    def _update_picks(self) -> None:
        expected = 0 if self.pending is None else 1
        self.instruction.setText(
            f"Right-click {_NAMES[expected]} for pair {len(self.pairs) + 1}. "
            "Use distinct landmarks spread across the scene.",
        )
        self.undo.setEnabled(bool(self.pairs) or self.pending is not None)
        self.remove_pair.setEnabled(bool(self.pairs))
        self.save.setEnabled(False)
        self._worst_pair = None
        pair_labels = [str(number) for number in range(1, len(self.pairs) + 1)]
        description = f"{len(self.pairs)} complete pairs"
        if len(self.pairs) < 3:
            description += " · At least 3 non-collinear pairs required"
        else:
            left, right = np.asarray(self.pairs).transpose(1, 0, 2)
            try:
                pose = fit_point_pairs(left, right)
            except ValueError as error:
                description += f" · {error}"
            else:
                residuals = point_pair_residuals_m(left, right, pose)
                rmse_mm = 1000 * np.sqrt(np.mean(residuals**2))
                description += f" · Fit RMSE {rmse_mm:.2f} mm"
                flagged = np.flatnonzero(residuals > self._cutoff_m)
                if flagged.size:
                    worst = int(np.argmax(residuals))
                    self._worst_pair = worst + 1
                    description += (
                        f" · Pair {worst + 1} is {residuals[worst] * 1000:.1f} mm apart"
                        f" · Limit {self._cutoff_m * 1000:g} mm. Review flagged pairs."
                    )
                    for index in flagged:
                        pair_labels[index] += f" · {residuals[index] * 1000:.1f} mm"
                else:
                    self.save.setEnabled(self.pending is None)
        self.status.setText(description)
        for role in range(2):
            name = f"landmarks-{role}"
            positions = [pair[role] for pair in self.pairs]
            labels = pair_labels
            if role == 0 and self.pending is not None:
                positions.append(self.pending)
                labels = [*pair_labels, str(len(positions))]
            self.plotter.subplot(0, role)
            if positions:
                self.plotter.add_point_labels(
                    np.asarray(positions), labels,
                    name=name, font_size=16, always_visible=True, pickable=False,
                    point_color="white", point_size=9, reset_camera=False, render=False,
                )
            else:
                self.plotter.remove_actor(f"{name}-labels", render=False)
                self.plotter.remove_actor(f"{name}-points", render=False)
        self.plotter.render()
