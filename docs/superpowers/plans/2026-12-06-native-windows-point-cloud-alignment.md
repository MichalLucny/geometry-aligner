# Native Windows Point-Cloud Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** — Build a native Windows CLI that aligns two scans and a desktop viewer that compares the saved result before and after registration.

**Architecture** — The CLI normalizes units, computes GeDi descriptors and matches on CUDA, solves the rigid pose with native TEASER++ on CPU, and scores a possible ICP refinement. It publishes the full-resolution aligned PLY and machine-readable result files. A separate viewer reads those files and samples the original scans for a synchronized comparison.

**Tech stack** — Windows x64, CPython, NumPy, SciPy, PyTorch CUDA, GeDi with PointNet++ and pretrained 3DMatch weights, TEASER++ Python bindings, Open3D CPU APIs for ICP, PyVistaQt with VTK and PySide6, pytest.

**Spec** — [Native Windows point-cloud alignment](../specs/2026-12-06-native-windows-point-cloud-alignment-design.md).

## Global constraints

- Run the alignment and viewer natively on Windows x64. The initial hardware target is the RTX 4060 with 8 GB of VRAM.
- Accept one pair per CLI run. Read binary little-endian, vertex-only RGB PLY with 32-bit or 64-bit XYZ and 8-bit RGB. Open original scans read-only.
- Require `m`, `mm`, or a positive finite meters-per-input-unit factor for each scan. Fit a rigid transform in meters and export the aligned source in the target's original units and frame.
- Keep upstream GeDi weights, model architecture, and local-frame calculation. Use CUDA for descriptors and bounded mutual matching. Run the native TEASER++ solver with scale estimation disabled.
- Publish `aligned_source.ply`, `transform.json`, and `report.json` on exit 0. Publish the diagnostic report on exit 2. Report operational errors on standard error and exit 1. Reject existing output destinations.
- Keep Qt and VTK imports out of the CLI. Keep PyTorch, CUDA and TEASER++ imports out of the viewer.
- Use `.venv\Scripts\python.exe` after Task 1. Test commands below use the activated environment. This workspace has no Git metadata. Treat each commit point as a checkpoint and commit the named task files when executing in a Git checkout. Keep scans, external dependency checkouts, checkpoints, and generated results out of source control.

## Review focus

| Condition | Required behavior | Owning test |
| --- | --- | --- |
| Two runs publish the same output folder concurrently | Exactly one complete result wins and the other reports a conflict. | `test_concurrent_publish_has_one_winner` |
| A nonfinite source vertex sits at a block boundary | Export drops only that vertex and preserves the remaining RGB values and order. | `test_export_preserves_finite_rgb_across_blocks` |
| A matching distance tie crosses CUDA chunks | The result follows the same stable index rule regardless of chunk size. | `test_mutual_matches_chunk_independent_on_ties` |
| Refinement improves inlier RMSE by reducing overlap | The selection keeps the pose with broader geometric support. | `test_reject_refinement_that_sheds_overlap` |
| A slow viewer load finishes after the user opens a different result | The late result cannot replace the newly selected run. | `test_stale_viewer_load_is_ignored` |

## File map

| Files | Responsibility |
| --- | --- |
| `pyproject.toml`, `.gitignore`, `README.md`, `tools/windows/build_native.ps1` | Python packaging, ignored local assets, native build instructions and repeatable build commands |
| `src/geometry_aligner/gedi.py`, `solver.py` | Pretrained GeDi inference and native TEASER++ adapter |
| `src/geometry_aligner/ply.py`, `transform.py` | Bounded PLY I/O, unit conversion and matrix conventions |
| `src/geometry_aligner/features.py`, `quality.py`, `refine.py` | Preprocessing, descriptors and matching, geometric checks and ICP |
| `src/geometry_aligner/cli.py`, `registration.py`, `results.py` | Argument handling, pipeline orchestration and result-folder contract |
| `src/geometry_aligner/viewer/__main__.py`, `model.py`, `window.py` | Viewer entry point, preview data and native UI |
| `tests/`, `tools/validation/run_windows.py`, `docs/validation/windows-registration.md` | Regression coverage, actual scan acceptance commands and measured results |

Code signatures below use `Points` for float64 Nx3 coordinates, `Colors` for uint8 Nx3 RGB, and `Pose` for a float64 4×4 matrix applied to homogeneous column vectors. Point arrays are in meters unless the interface explicitly says raw input or target units.

### Task 1 — Prove GeDi CUDA and TEASER++ on native Windows

**Files** — Create `pyproject.toml`, `.gitignore`, `README.md`, `tools/windows/build_native.ps1`, `src/geometry_aligner/__init__.py`, `src/geometry_aligner/gedi.py`, `src/geometry_aligner/solver.py`, and `tests/test_native_backends.py`.

**Interfaces**

- `GeDiModel.load(checkpoint: Path) -> GeDiModel` loads the upstream weights for model inference on CUDA.
- `GeDiModel.describe_patches(patches: ndarray) -> ndarray` accepts canonicalized B×3×512 float32 patches and returns B×32 normalized descriptors in input order.
- `solve_rigid(source: Points, target: Points, *, noise_bound_m: float) -> Pose` accepts equal-length correspondence arrays and converts them to matching 3×N buffers. An invalid solution raises `InvalidSolverPose`. Build, import, and runtime exceptions are operational errors. Geometric screening happens in Task 4.

- [ ] Add smoke tests named `test_gedi_checkpoint_on_cuda` and `test_native_teaser_known_transform`. Use a seeded nonplanar patch batch and a noncoplanar known-pose fixture. Assert `descriptors.shape == (2, 32)`, finite descriptors, unit norms within `1e-4`, inference on CUDA, and a known pose reproduced within `1e-4` meters on noiseless correspondences.
- [ ] Run `python -m pytest tests/test_native_backends.py -v`. Confirm failures identify missing project adapters or unavailable backends. Provide the checkpoint location to the test through a documented environment variable named `GEOMETRY_ALIGNER_GEDI_CHECKPOINT`.
- [ ] Prepare a workspace-local virtual environment. Start with the installed CPython 3.13 x64 and inspect Visual Studio, NVCC and `torch.version.cuda` together. Select a Windows CUDA wheel and an NVCC/MSVC combination it supports. Treat the observed CUDA 13.3 installation as a candidate. Record the compatibility matrix and pin versions only after the actual build succeeds. Use an x64 Developer PowerShell for CMake and Ninja.
- [ ] Implement the repeatable native build with explicit local GeDi checkout, TEASER++ checkout, CUDA toolkit and Eigen paths. Record immutable upstream revisions and compatibility changes. GeDi's upstream extension overrides `TORCH_CUDA_ARCH_LIST` with older architectures and passes `-O3` to the host compiler. Make architecture selection configurable, start with the GPU capability reported by PyTorch, and select MSVC-compatible host flags. Decouple the upstream radius-search import from model inference. Keep PointNet++ operations and weights. Build MIT-SPARK TEASER++ Python bindings with testing, docs, and PCL features disabled. Use its native CPU solver and apply any portability fixes narrowly to the build or platform APIs. [GeDi extension setup](https://github.com/fabiopoiesi/gedi/blob/main/backbones/pointnet2_ops_lib/setup.py) · [PyTorch extension guide](https://docs.pytorch.org/docs/stable/cpp_extension.html) · [TEASER++ Windows build notes](https://github.com/MIT-SPARK/TEASER-plusplus/blob/master/doc/installation.rst#on-windows)
- [ ] Run the two native smoke tests with the original 3DMatch checkpoint. Confirm both pass and record the GPU, driver, Python, PyTorch, CUDA, MSVC and upstream revisions. If a backend fails, capture the failing command and exact compiler or runtime error. Resolve the Windows build issue or use the spec's verified GeDi PyTorch compatibility path before relying on that backend.
- [ ] Checkpoint the passing native build and usage instructions.

### Task 2 — Read, normalize, transform, and export PLY data

**Files** — Create `src/geometry_aligner/ply.py`, `transform.py`, and `tests/test_ply_transform.py`.

**Interfaces**

- `read_header(path: Path) -> PlyHeader` returns the vertex count, payload byte offset and structured dtype. `iter_vertex_blocks(path: Path, *, block_vertices: int = 262_144) -> Iterator[VertexBlock]` yields `VertexBlock(first_index: int, xyz: Points, rgb: Colors)` in raw input units.
- `meters_per_unit(text: str) -> float`, `apply_pose(points: Points, pose: Pose) -> Points`, and `input_unit_pose(pose_m: Pose, source_factor: float, target_factor: float) -> Pose`.
- `write_aligned_ply(source: Path, destination: Path, pose_input_units: Pose, *, finite_count: int) -> None` streams the transformed finite vertices with float64 coordinates and original RGB.

- [ ] Write `test_float32_and_float64_rgb_ply`, `test_truncated_payload_rejected`, `test_export_preserves_finite_rgb_across_blocks`, and `test_mixed_unit_transform`. In the mixed-unit case, use a 90° Z rotation and a one-meter Y translation. Assert that source `[1, 0, 0]` in meters maps to target `[0, 2000, 0]` in millimeters within float64 tolerance. Assert rejection for `0`, `-1`, `nan`, and `inf`.
- [ ] Run `python -m pytest tests/test_ply_transform.py -v` and confirm the new cases fail on absent behavior.
- [ ] Implement the interfaces. Validate header schema and payload bytes before allocating arrays. Stream finite rows in input order and verify the exported vertex count. Implement `inverse(S_target) @ T_m @ S_source` once for both metadata and exporter use.
- [ ] Rerun the tests. Read the actual headers for `V2_Barel_Lucid.ply` and `V2_Schody_Photoneo.ply` and verify their respective double and float XYZ schemas. Checkpoint the format and transform changes.

### Task 3 — Prepare neighborhoods and match descriptors on CUDA

**Files** — Create `src/geometry_aligner/features.py` and `tests/test_features.py`. Extend `gedi.py` for upstream patch canonicalization if needed.

**Interfaces**

- `prepare_cloud(path: Path, *, unit_factor: float, voxel_size_m: float) -> WorkingCloud` returns `points_m`, `input_count`, and `finite_count`. This is also the fixed downsampled cloud used in geometric scoring.
- `describe(cloud: WorkingCloud, model: GeDiModel, *, radius_m: float, batch_size: int, keypoint_cap: int, seed: int) -> DescribedCloud` returns corresponding `points_m` and normalized `descriptors`.
- `mutual_matches(source_desc: ndarray, target_desc: ndarray, *, chunk_size: int, device: str) -> ndarray` returns an int64 M×2 array of descriptor-row indices.

- [ ] Write `test_preprocess_is_meter_consistent`, `test_sparse_patches_keep_descriptor_rows_aligned`, `test_single_patch_batch_keeps_batch_dimension`, and `test_mutual_matches_chunk_independent_on_ties`. Assert repeated runs with the same seed choose the same keypoints. Assert empty, rank-deficient or nonfinite patches never create descriptor rows. Assert a final batch of one still produces one 32-component descriptor. Use explicit equal-distance descriptors and assert lower-index tie-breaking even at `chunk_size=1`.
- [ ] Run `python -m pytest tests/test_features.py -v` and confirm the cases fail before implementation.
- [ ] Implement spatial voxel aggregation over PLY blocks with float64 positions. Choose capped keypoints across occupied voxels, use SciPy radius queries in bounded batches, and keep the original GeDi local-frame transform. Apply repeat sampling only to geometrically valid sparse patches. Preserve keypoint-to-descriptor indexing when a patch is discarded. Run two directional nearest-neighbor searches with bounded CUDA distance buffers and retain their mutual pairs.
- [ ] Rerun the tests. Run the CUDA parametrization after Task 1 and compare its indices with the CPU test device on the tie fixture. Checkpoint feature generation and matching.

### Task 4 — Score rigid alignment and guard ICP refinement

**Files** — Create `src/geometry_aligner/quality.py`, `refine.py`, and `tests/test_quality.py`.

**Interfaces**

- `validate_correspondences(source: Points, target: Points) -> None` raises `UnverifiedAlignment` for too few or collinear pairs.
- `score_pose(source: Points, target: Points, pose: Pose, *, cutoff_m: float, support_voxel_m: float) -> PoseMetrics` returns `source_overlap`, `target_overlap`, pooled inlier `rmse_m` and `median_m`, `cutoff_m`, and per-cloud spatial support counts.
- `accept_pose(metrics: PoseMetrics, policy: QualityPolicy) -> bool` applies minimum overlap and distributed support limits. `prefer_refined(solver: PoseMetrics, refined: PoseMetrics, policy: QualityPolicy) -> bool` chooses between results scored on the same samples.
- `refine_pose(source: Points, target: Points, initial: Pose, *, voxel_size_m: float) -> Pose | None` attempts native CPU point-to-plane ICP, returning no candidate when correspondence or normal support is insufficient.

- [ ] Write `test_insufficient_and_collinear_matches_rejected`, `test_pose_scores_both_directions_at_same_cutoff`, `test_reject_refinement_that_sheds_overlap`, and `test_icp_requires_supported_normals`. Assert that a locally close cluster with weak scene support fails acceptance. Assert that a candidate with better RMSE and worse bidirectional coverage does not replace an accepted solver pose.
- [ ] Run `python -m pytest tests/test_quality.py -v` and confirm the tests fail before implementation.
- [ ] Implement bidirectional nearest-neighbor distances and occupied-voxel coverage at a shared distance cutoff. Represent absent residual metrics as `None`. Validate that candidate matrices are finite and rigid. Use Open3D on CPU to estimate target normals and refine coarse to fine with voxel sizes of `4×`, `2×`, and `1×` the base voxel size. Keep the candidate only when it passes coverage and support checks and improves the geometric score. Expose one policy for tests and development calibration. [Open3D point-to-plane ICP](https://www.open3d.org/docs/latest/tutorial/t_pipelines/t_icp_registration.html)
- [ ] Rerun the tests, including a noisy rigid fixture that improves from a nearby initial pose. Checkpoint scoring and refinement.

### Task 5 — Connect the CLI and publish complete run folders

**Files** — Create `src/geometry_aligner/__main__.py`, `cli.py`, `registration.py`, `results.py`, and `tests/test_cli_results.py`. Update `pyproject.toml` and `README.md`.

**Interfaces**

- `cli.main(argv: Sequence[str] | None = None) -> int` is the entry point behind `python -m geometry_aligner`.
- `register_pair(config: RegistrationConfig) -> RegistrationOutcome` returns report fields and an optional accepted metric-space pose. The config owns input paths, unit factors, checkpoint location, parameters and random seed.
- `publish_result(output_dir: Path, config: RegistrationConfig, outcome: RegistrationOutcome) -> None` publishes a report plus aligned PLY and transform for accepted outcomes. `read_result(result_dir: Path) -> SavedRun` reads and validates result JSON without importing registration backends.
- Result JSON uses `status` of `accepted` or `unverified` and `reasons` as a list of strings. Keep `source_path`, `target_path`, `source_m_per_unit`, `target_m_per_unit`, `before`, and `after` at known keys for the viewer. Use metric fields named as in Task 4. An unavailable metric group is JSON `null`.

- [ ] Write `test_cli_publishes_aligned_output_and_both_matrices`, `test_unverified_publishes_only_report`, `test_bad_input_is_exit_one`, and `test_concurrent_publish_has_one_winner`. Assert the exact accepted artifact filenames, the stated exit codes, that absolute scan paths resolve from another working directory, and that simulated export failure leaves no published folder. Test argparse invalid units with exit 1 per the project contract.
- [ ] Run `python -m pytest tests/test_cli_results.py -v` and confirm failures before wiring the pipeline.
- [ ] Implement the CLI flags `--source`, `--target`, `--source-unit`, `--target-unit`, `--output-dir`, `--checkpoint`, `--seed`, `--descriptor-batch-size`, `--voxel-size`, `--descriptor-radius`, and `--noise-bound`. Keep help and import-light result reading usable without native backends. Execute preparation, matching, screening, solving, scoring, refinement and export in order. Map `UnverifiedAlignment` and `InvalidSolverPose` to diagnostic results. Include per-stage wall time, process peak working set and synchronized CUDA peak allocation as applicable. Serialize finite JSON data. Stage output in a sibling temporary directory and publish with a Windows rename that fails if the destination exists. Recover staging on failure.
- [ ] Rerun the tests and `python -m geometry_aligner --help`. Confirm exit 0 on help and that the documented flags appear with distance units. Checkpoint the complete CLI.

### Task 6 — Calibrate using a known pose through the actual CLI

**Files** — Create `tools/validation/run_windows.py` and `tests/test_known_pose.py`. Update `cli.py`, `quality.py`, and `README.md` with measured defaults and their units.

**Interfaces** — `python tools/validation/run_windows.py --case known-pose --output-root results/validation` generates derived fixtures and runs the normal CLI with the native backends. Use a fresh child output folder for each invocation.

- [ ] Write the end-to-end assertion for a native run using `V2_Trubky_Lucid.ply` as the development source, separate from the real acceptance pairs. Keep the lowest 80% of points by base X for the source crop and the highest 80% for the target crop. Define the forward source-to-target pose as a 23° rotation about the normalized axis `(1, 2, 3)` followed by translation `[0.12, -0.05, 0.07]` m. Apply the inverse to the source crop and write it in millimeters. Save the target crop in meters and record the forward pose. Assert pose error of at most 2° and 0.020 m, and verify the exported PLY agrees with the raw-input matrix within coordinate precision.
- [ ] Add wrong-unit and insufficient-overlap cases. Give only one file a conversion factor off by 1,000 in the wrong-unit case. Use kept regions with a known lack of effective overlap in the other case. Assert exit 2, an actionable reason, and a report-only folder.
- [ ] Run `python -m pytest tests/test_known_pose.py -v` with the native environment and checkpoint. Capture the initial outcomes. Tune voxel size, descriptor radius and cap, noise bound, and quality thresholds using only the development fixtures. Preserve the GeDi and TEASER++ path in the CLI.
- [ ] Run the tests and the documented validation command again. Require the known-pose tolerances and both rejection cases to pass. Freeze and document the defaults before evaluating the real pairs. Checkpoint the fixture and calibrated CLI.

### Task 7 — Implement the saved-run desktop viewer

**Files** — Create `src/geometry_aligner/viewer/__init__.py`, `viewer/__main__.py`, `viewer/model.py`, `viewer/window.py`, and `tests/test_viewer.py`. Update `pyproject.toml` with a viewer dependency extra and document launch commands in `README.md`.

**Interfaces**

- `load_preview(run: SavedRun, *, max_points_per_cloud: int = 500_000, source_override: Path | None = None, target_override: Path | None = None) -> ComparisonPreview` returns sampled point identities, RGB values, normalized source and target XYZ, and optional aligned source XYZ. Read dense inputs in blocks and keep a bounded spatial sample.
- `viewer.__main__.main(argv: Sequence[str] | None = None) -> int` supports a folder picker and optional `--result-dir`. `ComparisonWindow.open_run(path: Path) -> None` schedules a loader and installs its result only when its request is still current.

- [ ] Write `test_after_view_agrees_with_aligned_export`, `test_unverified_view_hides_after`, `test_moved_input_relink_is_read_only`, `test_preview_respects_cap_with_stable_indices`, and `test_stale_viewer_load_is_ignored`. In the mixed-unit test, assert same source indices and RGB in both views, and compare the after positions in meters with the corresponding aligned PLY vertices. For a late load, finish request A after request B and assert B stays displayed.
- [ ] Run `python -m pytest tests/test_viewer.py -v` and confirm failures before implementation.
- [ ] Implement preview loading as an import-light layer over Task 2 and Task 5. Source and target working coordinates are in meters. Derive the after pose from `T_source_m_to_target_m`. Distinguish rejected runs, malformed reports and missing scan paths. Open source or target relink paths for the current review only.
- [ ] Build the Qt window with embedded linked VTK views. Label **Before alignment** and **After alignment**, use the fixed target in both, and show filenames, sampled counts, status, overlap and distances with units and cutoff. Provide orbit, pan, zoom, reset to target, point size, source and target toggles, and a per-scan colors/original RGB switch. Load in a worker and update VTK on the UI thread.
- [ ] Rerun the viewer tests and launch `python -m geometry_aligner.viewer --result-dir <known-pose-result>` on Windows. Verify the views stay linked and that a rejected run shows its diagnostic with the after view unavailable. Checkpoint the viewer.

### Task 8 — Validate and document real cross-sensor results

**Files** — Extend `tools/validation/run_windows.py` with `--case real-pairs`. Create `docs/validation/windows-registration.md` and update `README.md` with verified commands and limits.

- [ ] Run `python tools/validation/run_windows.py --case real-pairs --output-root results/validation` with the frozen settings. Run `V2_Barel` Lucid → Photoneo with `m` → `mm`, then `V2_Roh` Photoneo → Lucid with `mm` → `m`. Use the actual 22,000,004-vertex Photoneo source in the second run.
- [ ] Inspect each result against several distributed landmarks or visible geometric structures selected independently of GeDi. Record both direction overlap fractions, distance cutoff, inlier RMSE and median, and landmark residuals when landmark pairs are available. Record rejected or ambiguous placements as such.
- [ ] Open both results from the Windows viewer, verify camera and display controls, and check responsiveness while loading the dense scan and the configured render cap. Try a moved-scan relink and an unverified result. Record the outcomes in the validation notes.
- [ ] Record end-to-end wall time, each stage time, peak CPU working set, and peak CUDA allocation. Require the dense run to complete on the 8 GB RTX 4060. If profiling justifies another CUDA stage, compare end-to-end times including transfers and rerun the pose and regression checks.
- [ ] Run `python -m pytest -v` with both native dependencies, the checkpoint, and viewer extras installed. Verify a new session can follow the README from setup through the CLI and viewer. Publish measured settings, successful commands and any open validation failures. Checkpoint the release evidence.
