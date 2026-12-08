"""Choose an input pair and where to save its registration."""

from dataclasses import dataclass
import os
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from ..registration import RegistrationConfig
from ..transform import meters_per_unit
from .model import ComparisonPreview


_CHECKPOINT_PATH = Path("third_party/gedi/data/chkpts/3dmatch/chkpt.tar")
_OPTIONS = (
    ("voxel_size_m", "--voxel-size", "Working voxel size (m)", float),
    ("descriptor_radius_m", "--descriptor-radius", "GeDi descriptor radius (m)", float),
    ("noise_bound_m", "--noise-bound", "TEASER++ noise bound (m)", float),
    ("keypoint_cap", "--keypoint-cap", "Keypoint cap per cloud", int),
    ("descriptor_batch_size", "--descriptor-batch-size", "CUDA descriptor batch size", int),
    ("seed", "--seed", "Sampling seed", int),
)


@dataclass(frozen=True)
class AlignmentRequest:
    source: Path
    target: Path
    output_dir: Path
    checkpoint: Path
    source_unit: str = "auto"
    target_unit: str = "auto"
    configuration: RegistrationConfig | None = None

    def arguments(self) -> list[str]:
        args = [
            "-m", "geometry_aligner", "--source", str(self.source), "--target", str(self.target),
            "--output-dir", str(self.output_dir), "--checkpoint", str(self.checkpoint),
        ]
        for flag, value in (("--source-unit", self.source_unit), ("--target-unit", self.target_unit)):
            if value != "auto":
                args.extend((flag, value))
        if self.configuration is not None:
            for key, flag, _, _ in _OPTIONS:
                args.extend((flag, str(getattr(self.configuration, key))))
        return args


def _default_checkpoint() -> Path | None:
    configured = os.environ.get("GEOMETRY_ALIGNER_GEDI_CHECKPOINT")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend((
        Path.cwd() / _CHECKPOINT_PATH,
        Path(__file__).resolve().parents[3] / _CHECKPOINT_PATH,
    ))
    return next((path.resolve() for path in candidates if path.is_file()), None)


class AlignmentDialog(QDialog):
    def __init__(self, parent: QWidget, *, previous: ComparisonPreview | None = None):
        super().__init__(parent)
        self.setWindowTitle("Rerun alignment" if previous is not None else "Align scans")
        self.setMinimumWidth(680)
        self.request: AlignmentRequest | None = None

        layout = QVBoxLayout(self)
        description = QLabel("Move the source scan into the reference scan’s coordinate frame.")
        description.setWordWrap(True)
        layout.addWidget(description)
        form = QFormLayout()
        layout.addLayout(form)

        self.source_field, self.source_browse = self._path_field(form, "Source PLY")
        self.target_field, self.target_browse = self._path_field(form, "Reference PLY")
        self.destination_field, self.destination_browse = self._path_field(form, "Save in")
        self.name_field = QLineEdit()
        self.name_field.setPlaceholderText("Automatic")
        form.addRow("Result folder name", self.name_field)
        self.destination_field.setText(str(Path.cwd() / "results"))

        for field, button, title in (
            (self.source_field, self.source_browse, "Choose source scan"),
            (self.target_field, self.target_browse, "Choose reference scan"),
        ):
            button.clicked.connect(
                lambda checked=False, field=field, title=title:
                self._pick_file(field, title, "PLY point clouds (*.ply)")
            )
        self.destination_browse.clicked.connect(self._pick_destination)
        self.checkpoint_field, browse = self._path_field(form, "GeDi checkpoint")
        browse.clicked.connect(lambda: self._pick_file(
            self.checkpoint_field, "Choose GeDi checkpoint", "Model checkpoints (*.tar *.pt *.pth)",
        ))
        checkpoint = _default_checkpoint()
        if checkpoint is not None:
            self.checkpoint_field.setText(str(checkpoint))

        self.source_unit_field = QLineEdit("auto")
        self.target_unit_field = QLineEdit("auto")
        for label, field in (("Source units", self.source_unit_field), ("Reference units", self.target_unit_field)):
            field.setToolTip("Enter auto, m, mm, or a positive meters-per-input-unit factor.")
            form.addRow(label, field)
        self.settings_fields: dict[str, QLineEdit] = {}
        for key, _, label, _ in _OPTIONS:
            field = QLineEdit(str(getattr(RegistrationConfig, key)))
            form.addRow(label, field)
            self.settings_fields[key] = field
        if previous is not None:
            self._prefill(previous)

        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #ffc98f;")
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setAutoDefault(False)
        align = buttons.addButton("Rerun alignment" if previous is not None else "Align",
                                  QDialogButtonBox.ButtonRole.AcceptRole)
        align.setProperty("primary", True)
        align.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.source_field.setFocus()

    def _prefill(self, previous: ComparisonPreview) -> None:
        run = previous.run
        self.source_field.setText(str(previous.source.path))
        self.target_field.setText(str(previous.target.path))
        self.destination_field.setText(str(run.result_dir.parent))

        configuration = run.report.get("configuration")
        if isinstance(configuration, dict):
            checkpoint = configuration.get("checkpoint")
            if isinstance(checkpoint, str) and checkpoint:
                self.checkpoint_field.setText(checkpoint)
            for key, field in self.settings_fields.items():
                if type(configuration.get(key)) in (int, float):
                    field.setText(str(configuration[key]))

        selection = run.report.get("unit_selection")
        for role, field, factor in (
            ("source", self.source_unit_field, run.source_m_per_unit),
            ("target", self.target_unit_field, run.target_m_per_unit),
        ):
            if isinstance(selection, dict) and selection.get(role) == "automatic":
                field.setText("auto")
            else:
                field.setText({1.: "m", .001: "mm"}.get(factor, str(factor)))

    @staticmethod
    def _path_field(form: QFormLayout, label: str) -> tuple[QLineEdit, QPushButton]:
        row = QHBoxLayout()
        field = QLineEdit()
        button = QPushButton("Browse…")
        button.setAutoDefault(False)
        button.setAccessibleName(f"Browse {label.lower()}")
        row.addWidget(field, 1)
        row.addWidget(button)
        form.addRow(label, row)
        return field, button

    def _pick_file(self, field: QLineEdit, title: str, file_filter: str) -> None:
        initial = field.text() or str(Path.cwd() / "Scans")
        filename, _ = QFileDialog.getOpenFileName(self, title, initial, file_filter)
        if filename:
            field.setText(filename)

    def _pick_destination(self) -> None:
        directory = Path(self.destination_field.text().strip()).expanduser()
        folder = QFileDialog.getExistingDirectory(
            self, "Save alignment in", str(directory if directory.is_dir() else directory.parent),
        )
        if folder:
            self.destination_field.setText(folder)

    def _output_dir(self, source: Path, target: Path) -> Path:
        location = self.destination_field.text().strip()
        if not location:
            raise ValueError("Choose where to save the alignment.")
        parent = Path(location).expanduser().resolve()
        if parent.exists() and not parent.is_dir():
            raise ValueError("The save location must be a folder.")

        name = self.name_field.text().strip()
        if name:
            if (name in (".", "..") or name.endswith(".")
                    or any(char in name for char in '/\\<>:"|?*')
                    or getattr(os.path, "isreserved", lambda value: False)(name)):
                raise ValueError("Enter a valid result folder name.")
            if os.path.lexists(parent / name):
                raise ValueError("That result folder already exists. Choose a new name.")
            return parent / name

        stem = f"{source.stem[:40]}-to-{target.stem[:40]}".rstrip(" .")
        result = parent / stem
        number = 2
        while os.path.lexists(result):
            result = parent / f"{stem}-{number}"
            number += 1
        return result

    def accept(self) -> None:
        try:
            source = Path(self.source_field.text().strip()).expanduser().resolve()
            target = Path(self.target_field.text().strip()).expanduser().resolve()
            for label, path in (("source", source), ("reference", target)):
                if path.suffix.casefold() != ".ply" or not path.is_file():
                    raise ValueError(f"Choose an existing {label} PLY file.")
            destination = self._output_dir(source, target)
            checkpoint = Path(self.checkpoint_field.text().strip()).expanduser().resolve()
            if not checkpoint.is_file():
                raise ValueError("Choose the GeDi checkpoint file.")
            source_unit = self.source_unit_field.text().strip().lower() or "auto"
            target_unit = self.target_unit_field.text().strip().lower() or "auto"
            options = {}
            for key, _, label, parse in _OPTIONS:
                try:
                    options[key] = parse(self.settings_fields[key].text())
                except ValueError as exc:
                    description = "a whole number" if parse is int else "a number"
                    raise ValueError(f"{label} must be {description}.") from exc
            config = RegistrationConfig(
                source, target,
                1. if source_unit == "auto" else meters_per_unit(source_unit),
                1. if target_unit == "auto" else meters_per_unit(target_unit),
                checkpoint, **options,
            )
        except (ValueError, OSError, RuntimeError) as error:
            self.error_label.setText(str(error))
            return
        self.request = AlignmentRequest(source, target, destination, checkpoint, source_unit, target_unit, config)
        super().accept()
