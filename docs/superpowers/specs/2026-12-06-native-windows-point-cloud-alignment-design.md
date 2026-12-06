# Native Windows point-cloud alignment

Status — approved on 2026-12-06.

## Goal and scope

Register two PLY point clouds of the same static scene on native Windows x64 and inspect the alignment in an interactive desktop viewer. The user chooses a source scan to move and a target scan that defines the output frame. The PowerShell-callable Python CLI accepts one pair per invocation and produces a reproducible rigid transform, an aligned full-resolution source scan, and a quality report. The viewer opens these saved result folders for visual comparison. The RTX 4060 with 8 GB of VRAM is the initial hardware target.

The alignment uses the upstream pretrained GeDi model for local descriptors and MIT-SPARK TEASER++ for robust pose estimation. The release scope is pairwise rigid registration of vertex-only RGB PLY files. Unit conversion is an explicit preprocessing step. The acceptance cases include cross-sensor scans with different sampling densities and partial overlap.

## Workspace evidence and assumptions

- `Scans/<scene>/PROCESSED/` contains 48 scans from 12 scenes. Each scene has IDS, Lucid, Lumotive, and Photoneo files.
- All 48 headers declare binary little-endian PLY vertices with XYZ and 8-bit RGB. Five Photoneo scans store XYZ as 32-bit floats. The other 43 store XYZ as 64-bit floats.
- Cloud sizes span about 51,500 to 22 million vertices. The input reader, working set, and final export must accommodate that range.
- Sampled Photoneo coordinates are consistent with millimeters, and Lucid and Lumotive coordinates are consistent with meters. IDS depths are roughly one quarter of Lucid depths in several scenes and close to Lucid depths in others. Sensor calibration and point-to-point ground truth have not been established. A per-file conversion factor keeps those assumptions visible. Establish any unusual conversion from known calibration or corresponding physical distances measured in the two scans.
- The Windows host exposes an RTX 4060 and has Visual Studio C++ tools and CUDA installed. The GeDi extension, its checkpoint, and the TEASER++ Python binding still need a native smoke test.

## Approaches

| Approach | Trade-off |
| --- | --- |
| Native Python CLI with GeDi's compiled PointNet++ CUDA operations and a native TEASER++ Python binding | Keeps the pretrained network and compiled GPU operations. Requires a compatible Windows compiler, CUDA toolkit and PyTorch build, plus verification of the native TEASER++ binding. |
| Native Python CLI with GeDi's PointNet++ operations adapted to standard PyTorch and a native TEASER++ binding | Removes the PointNet++ extension build dependency. Requires descriptor and registration parity checks, and GPU runtime and memory may be worse. |

Target native Windows and use the compiled CUDA approach first. The CLI interface and CPU radius search are design recommendations. Use SciPy's batched radius search for GeDi's CPU neighborhood lookup. Keep GeDi's local-frame calculation, network architecture, and upstream 3DMatch weights. If the compiled approach fails the native smoke test, record the exact blocker and revisit the second approach using the same pretrained network and solver.

## Command and output contract

```powershell
python -m geometry_aligner --source Scans/V2_Barel/PROCESSED/V2_Barel_Lucid.ply --target Scans/V2_Barel/PROCESSED/V2_Barel_Photoneo.ply --source-unit m --target-unit mm --output-dir results/barel-lucid-to-photoneo
```

- Source and target unit options are required. Each accepts `m`, `mm`, or a positive finite number giving meters per input coordinate unit. The command also exposes the random seed, descriptor batch size, voxel size, descriptor radius, and TEASER++ noise bound. Distances supplied as tuning parameters are in meters.
- `aligned_source.ply` contains all finite source vertices in source order, with RGB values preserved. Its XYZ coordinates are expressed in the target scan's original units and frame. The program reports dropped nonfinite vertices. The target PLY serves as the overlay reference.
- `transform.json` contains two row-major 4×4 matrices applied to homogeneous column vectors. `T_source_m_to_target_m` is the rigid transform in meters. `T_source_input_to_target_input` also applies the declared unit conversions. With `S_source = diag(source_m_per_unit, source_m_per_unit, source_m_per_unit, 1)` and the analogous `S_target`, the exported matrix is `inverse(S_target) @ T_source_m_to_target_m @ S_source`. Include source and target paths, unit factors, and matrix conventions.
- `report.json` includes the run status, reasons for rejection, source and target paths and unit factors, input and working point counts, configuration and seed, match and inlier counts, before and after alignment metrics, per-stage wall time, and peak GPU memory. Record the solver pose and final pose metrics when refinement runs. Save absolute input paths so the viewer can be launched from any directory.
- Exit 0 publishes the three files. Exit 2 publishes a diagnostic report for an unverified alignment. Exit 1 indicates an input, environment, solver, or output error and reports the cause on standard error. Stage the complete output before publishing into a new output directory. An existing output destination is an error. Read scan inputs without modifying them.

## Registration pipeline

1. Validate PLY headers and file structure, remove nonfinite vertices from the working sets, and normalize XYZ into meters. Allow positive finite custom factors to handle verified calibration cases.
2. Voxel-downsample each cloud for registration. Keep descriptor keypoints spatially distributed across each downsampled cloud and use point neighborhoods within a configurable radius. Skip empty and geometrically degenerate neighborhoods. Bound the number of neighborhoods held at once. Use a seed for sampling and record it.
3. Use GeDi with the upstream checkpoint to produce finite, normalized descriptors in bounded CUDA batches. Compute mutual nearest-neighbor matches in descriptor space. Use chunked CUDA distance calculations so GPU memory scales with the batch size. Pass corresponding three-dimensional positions in meters to TEASER++ as matching 3×N arrays.
4. Estimate the source-to-target rigid pose with TEASER++ on CPU and scale estimation disabled. Reject insufficient or spatially degenerate matches and invalid poses. Use TEASER++'s configurable noise bound for the expected metric error of position correspondences.
5. Attempt local, multiscale point-to-plane ICP refinement initialized by TEASER++ when target normals and overlap support it. Evaluate on a fixed downsampled geometry sample and keep the pose with the stronger bidirectional geometric agreement. A candidate with too little overlap or concentrated support is unverified even when its inlier residual is small.
6. Apply the accepted transform to the original source vertices. Export in bounded chunks where needed for the largest scans. Preserve the source vertex order and color and verify that the output agrees with the exported matrix.

CUDA inference and descriptor matching are part of the Windows design. Neighborhood search, PLY I/O, and the initial ICP implementation may run on CPU. Use the dense-pair timing to decide whether to move voxel filtering, ICP correspondence search, or full-resolution transform application to CUDA. Include host-to-device transfers in those timing comparisons.

## Desktop comparison viewer

Launch the viewer with `python -m geometry_aligner.viewer`. Choose a result folder in the app or open one directly with `python -m geometry_aligner.viewer --result-dir results/barel-lucid-to-photoneo`. The user can open another run from the same window. Registration runs through the CLI, and viewing uses only the saved run and its input scans. The proposed renderer is PyVista/VTK embedded in a Qt desktop window using PyVistaQt. Keep the rendering dependencies out of the headless registration path and allow saved runs to be viewed without a working CUDA environment.

- Provide two synchronized 3D views labeled **Before alignment** and **After alignment**. Both show the fixed target. The before view adds the original source after unit conversion only. The after view adds the source after the accepted rigid transform. Render all clouds in meters so the panels share scale. Use the same sampled point identities and target positions in both views.
- Link orbit, pan, and zoom between the views. Provide a reset-to-target view, a point-size control, source and target visibility toggles, and a switch between distinct per-scan colors and original RGB. Label the source and target and show their filenames.
- Display the run status, both directional overlap fractions, and before and after distance metrics with their measurement units and cutoff. When a run is unverified, show its reason and the before view when the input files are available. Mark the after view unavailable unless the run contains an accepted transform.
- Load clouds in the background and use a bounded, reproducible spatial sample for display. Start with a proposed cap of 500,000 rendered points per cloud and tune it on the RTX 4060. Reuse the same source sample and derive its aligned coordinates from the saved rigid matrix. Show the displayed point counts so the amount of sampling is clear. The full-resolution aligned PLY stays available as the export.
- Tell the user when a result folder is incomplete or a scan path no longer resolves. Offer a file picker to locate a moved source or target for the current review. Open run files and scans read-only.

## Validation and release acceptance

**Native build.** On native Windows, load the upstream checkpoint, generate finite 32-dimensional GeDi descriptors for nondegenerate patches on the RTX 4060, and solve a known-transform correspondence fixture with the native TEASER++ binding. Pin dependency versions and upstream revisions after this check. Document the exact setup and how to provide the upstream checkpoint locally.

**Known pose.** Derive a deterministic test from a scan with distinctive geometry. Apply a known rotation and translation, crop it to partial overlap, and save one side in a different declared unit. Exercise the normal CLI path. The proposed initial target is at most 2° rotation error and 20 mm translation error. Verify that the raw-coordinate matrix maps original source coordinates to the aligned PLY within the output coordinate precision.

**Cross-sensor pairs.** Start with `V2_Barel` Lucid → Photoneo using `m` and `mm`. Use `V2_Roh` Photoneo → Lucid as the dense-source acceptance case, with 22,000,004 input vertices and the reverse unit direction. Report the two directional overlap fractions, inlier distance RMSE and median at a shared distance threshold, and the absolute distance threshold in meters. Use several distributed, independently selected common landmarks or visible geometric structures to check each overlay. Report landmark residuals when landmark pairs are available. Cloud-to-cloud metrics alone can give a plausible score for an incorrect placement in repetitive geometry.

**Failure handling.** On the known-pose fixture, give one input a unit factor that is off by 1,000. Exercise a separate pair with insufficient effective overlap. A failed geometry check must produce a clear unverified report and no aligned scan or accepted matrix. Also exercise truncated PLY input, invalid unit factors, and an existing destination directory.

**Performance.** Time PLY I/O, preprocessing, GeDi, descriptor matching, TEASER++, refinement and export separately. Record end-to-end wall time, peak CPU working set, and peak GPU allocation for both real pairs. The dense-source case must complete on the 8 GB RTX 4060 without exhausting GPU memory. The initial spec sets a hardware and memory constraint. An elapsed-time target will be based on the first measured run.

### Viewer verification

On native Windows, open both real acceptance runs in the viewer. Verify that orbit, pan, and zoom stay synchronized, the visibility and color controls work, and the target remains in the same position in both views. For the mixed-unit known-pose fixture, compare sampled after-view coordinates with the same vertices in the aligned PLY after conversion to meters. For the dense-source run, check that loading leaves the window responsive, rendering stays within the configured point budget, and the user can inspect both views interactively. Open an unverified run and confirm that the reason is visible and the after view is marked unavailable. Exercise recovery for a moved input scan.

## Implementation decisions to confirm during validation

Select the exact toolchain versions, verified initial voxel size, descriptor radius, match cap, solver noise bound, and quality thresholds using the native smoke test and known-pose development case. Record defaults and units in the CLI help and quality report. Fix thresholds before evaluating the real acceptance pairs and record any subsequent changes and reruns. The result should be explainable through the reported geometric evidence even when a scene fails.

## Upstream references

- [GeDi repository and tested environment](https://github.com/fabiopoiesi/gedi)
- [GeDi inference and neighborhood lookup](https://github.com/fabiopoiesi/gedi/blob/main/gedi.py)
- [GeDi pretrained checkpoint downloader](https://github.com/fabiopoiesi/gedi/blob/main/download_data.py)
- [TEASER++ repository](https://github.com/MIT-SPARK/TEASER-plusplus)
- [TEASER++ Windows build notes](https://github.com/MIT-SPARK/TEASER-plusplus/blob/master/doc/installation.rst#on-windows)
- [SciPy radius search](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html)
- [PyVista linked views](https://docs.pyvista.org/examples/02-plot/linked_views)
- [PyVistaQt desktop embedding](https://qt.pyvista.org/usage.html)
