"""Pick corresponding landmarks on two independently navigable scans."""

import numpy as np
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
import pyvista as pv
from pyvistaqt import QtInteractor

from ..manual_pairs import fit_point_pairs
from ..transform import apply_pose
from .model import ComparisonPreview


_NAMES = ("Source", "Reference")


class PointPairsDialog(QDialog):
    def __init__(self, parent, preview: ComparisonPreview, *, off_screen: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Manual point-pair alignment")
        self.resize(1100, 670)
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.pending: np.ndarray | None = None

        layout = QVBoxLayout(self)
        self.instruction = QLabel()
        layout.addWidget(self.instruction)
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
        for role, (cloud, color) in enumerate(((source, "#f0ac62"), (preview.target, "#63c9e8"))):
            self.plotter.subplot(0, role)
            mesh = pv.PolyData(cloud.xyz_m)
            actor = self.plotter.add_points(mesh, color=color, point_size=3, lighting=False, render=False)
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
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.save = buttons.addButton("Align and save", QDialogButtonBox.ButtonRole.AcceptRole)
        self.save.setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        self._update_picks()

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

    def _update_picks(self) -> None:
        expected = 0 if self.pending is None else 1
        self.instruction.setText(
            f"Right-click {_NAMES[expected]} for pair {len(self.pairs) + 1}. "
            "Use distinct landmarks spread across the scene.",
        )
        self.undo.setEnabled(bool(self.pairs) or self.pending is not None)
        self.save.setEnabled(False)
        description = f"{len(self.pairs)} complete pairs"
        if len(self.pairs) < 3:
            description += " · At least 3 non-collinear pairs required"
        elif self.pending is None:
            left, right = np.asarray(self.pairs).transpose(1, 0, 2)
            try:
                pose = fit_point_pairs(left, right)
            except ValueError as error:
                description += f" · {error}"
            else:
                residuals = np.linalg.norm(apply_pose(left, pose) - right, axis=1)
                rmse_mm = 1000 * np.sqrt(np.mean(residuals**2))
                description += f" · Fit RMSE {rmse_mm:.2f} mm"
                self.save.setEnabled(True)
        self.status.setText(description)
        for role in range(2):
            name = f"landmarks-{role}"
            positions = [pair[role] for pair in self.pairs]
            if role == 0 and self.pending is not None:
                positions.append(self.pending)
            self.plotter.subplot(0, role)
            if positions:
                self.plotter.add_point_labels(
                    np.asarray(positions), [str(i) for i in range(1, len(positions) + 1)],
                    name=name, font_size=16, always_visible=True, pickable=False,
                    point_color="white", point_size=9, reset_camera=False, render=False,
                )
            else:
                self.plotter.remove_actor(f"{name}-labels", render=False)
                self.plotter.remove_actor(f"{name}-points", render=False)
        self.plotter.render()
