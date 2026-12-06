"""Coordinate entry for the metric ROI box."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .statistics import MetricROI


class RoiControls(QWidget):
    edit_requested = Signal()
    draft_changed = Signal(object)
    applied = Signal(object)
    canceled = Signal()
    cleared = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.edit_button = QPushButton("Set 3D ROI…")
        self.edit_button.setToolTip("Limit comparison statistics to an adjustable 3D box.")
        self.edit_button.clicked.connect(self.edit_requested)
        actions.addWidget(self.edit_button)
        self.clear_button = QPushButton("Clear ROI")
        self.clear_button.clicked.connect(self.cleared)
        actions.addWidget(self.clear_button)
        actions.addStretch()

        self.editor = QWidget()
        layout.addWidget(self.editor)
        editor_layout = QVBoxLayout(self.editor)
        editor_layout.setContentsMargins(0, 0, 0, 0)

        hint = QLabel("Drag a face to rotate the box. Drag a handle to move or resize it.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        editor_layout.addWidget(hint)

        grid = QGridLayout()
        grid.addWidget(QLabel("Min (m)"), 0, 1)
        grid.addWidget(QLabel("Max (m)"), 0, 2)
        self.fields: list[QLineEdit] = []
        for row, axis in enumerate("XYZ", start=1):
            grid.addWidget(QLabel(axis), row, 0)
            for column, end in enumerate(("Minimum", "Maximum"), start=1):
                field = self._entry(f"{axis} {end.lower()} in meters", 110)
                field.setToolTip("Box bounds before rotation, in the reference frame.")
                self.fields.append(field)
                grid.addWidget(field, row, column)
        editor_layout.addLayout(grid)

        rotation = QGridLayout()
        rotation.addWidget(QLabel("Rotation (°)"), 0, 0, 1, 3)
        self.angle_fields: list[QLineEdit] = []
        for column, axis in enumerate("XYZ"):
            label = QLabel(axis)
            field = self._entry(f"Rotation about {axis} in degrees", 80)
            field.setToolTip("Angles apply about the box center, in reference-axis order X, Y, Z.")
            label.setBuddy(field)
            rotation.addWidget(label, 1, column)
            rotation.addWidget(field, 2, column)
            self.angle_fields.append(field)
        editor_layout.addLayout(rotation)

        self.error = QLabel("Enter finite bounds and angles, with each minimum below its maximum.")
        self.error.setWordWrap(True)
        editor_layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.canceled)
        buttons.addWidget(cancel)
        self.apply_button = QPushButton("Apply ROI")
        self.apply_button.setProperty("primary", True)
        self.apply_button.clicked.connect(self._apply)
        buttons.addWidget(self.apply_button)
        editor_layout.addLayout(buttons)
        self.finish_edit(False)
        self.setEnabled(False)

    def _entry(self, name: str, width: int) -> QLineEdit:
        field = QLineEdit()
        field.setAccessibleName(name)
        field.setMaximumWidth(width)
        field.setStyleSheet("padding: 4px 5px;")
        field.editingFinished.connect(self._update_draft)
        field.textEdited.connect(self._update_validity)
        return field

    def begin_edit(self, roi: MetricROI) -> None:
        self.set_roi(roi)
        self.edit_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        self.editor.show()

    def finish_edit(self, active: bool) -> None:
        self.editor.hide()
        self.edit_button.setText("Edit 3D ROI…" if active else "Set 3D ROI…")
        self.edit_button.setEnabled(True)
        self.clear_button.setVisible(active)
        self.clear_button.setEnabled(active)

    def set_roi(self, roi: MetricROI) -> None:
        for field, coordinate in zip(self.fields, roi.bounds_m):
            field.setText(str(coordinate))
            field.setCursorPosition(0)
        for field, angle in zip(self.angle_fields, roi.rotation_deg):
            field.setText(format(angle, ".12g"))
            field.setCursorPosition(0)
        self._update_validity()

    def _read_roi(self) -> MetricROI | None:
        try:
            return MetricROI(
                tuple(float(field.text()) for field in self.fields),
                tuple(float(field.text()) for field in self.angle_fields),
            )
        except ValueError:
            return None

    def _update_validity(self) -> None:
        valid = self._read_roi() is not None
        self.error.setVisible(not valid)
        self.apply_button.setEnabled(valid)

    def _update_draft(self) -> None:
        roi = self._read_roi()
        if roi is not None:
            self.draft_changed.emit(roi)

    def _apply(self) -> None:
        roi = self._read_roi()
        if roi is not None:
            self.applied.emit(roi)
