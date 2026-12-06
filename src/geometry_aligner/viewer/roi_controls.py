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
        self.edit_button.setToolTip("Limit comparison statistics to an axis-aligned box.")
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

        hint = QLabel("Drag the box handles or enter reference coordinates in meters.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        editor_layout.addWidget(hint)

        grid = QGridLayout()
        grid.addWidget(QLabel("Minimum"), 0, 1)
        grid.addWidget(QLabel("Maximum"), 0, 2)
        self.fields: list[QLineEdit] = []
        for row, axis in enumerate("XYZ", start=1):
            grid.addWidget(QLabel(axis), row, 0)
            for column, end in enumerate(("Minimum", "Maximum"), start=1):
                field = QLineEdit()
                field.setAccessibleName(f"{axis} {end.lower()} in meters")
                field.setMaximumWidth(110)
                field.setStyleSheet("padding: 4px 5px;")
                field.editingFinished.connect(self._update_draft)
                field.textEdited.connect(self._update_validity)
                self.fields.append(field)
                grid.addWidget(field, row, column)
        editor_layout.addLayout(grid)

        self.error = QLabel("Enter a finite minimum below the maximum on each axis.")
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

    def begin_edit(self, roi: MetricROI) -> None:
        self.set_bounds(roi)
        self.edit_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        self.editor.show()

    def finish_edit(self, active: bool) -> None:
        self.editor.hide()
        self.edit_button.setText("Edit 3D ROI…" if active else "Set 3D ROI…")
        self.edit_button.setEnabled(True)
        self.clear_button.setVisible(active)
        self.clear_button.setEnabled(active)

    def set_bounds(self, roi: MetricROI) -> None:
        for field, coordinate in zip(self.fields, roi.bounds_m):
            field.setText(str(coordinate))
            field.setCursorPosition(0)
        self._update_validity()

    def _read_bounds(self) -> MetricROI | None:
        try:
            return MetricROI(tuple(float(field.text()) for field in self.fields))
        except ValueError:
            return None

    def _update_validity(self) -> None:
        valid = self._read_bounds() is not None
        self.error.setVisible(not valid)
        self.apply_button.setEnabled(valid)

    def _update_draft(self) -> None:
        roi = self._read_bounds()
        if roi is not None:
            self.draft_changed.emit(roi)

    def _apply(self) -> None:
        roi = self._read_bounds()
        if roi is not None:
            self.applied.emit(roi)
