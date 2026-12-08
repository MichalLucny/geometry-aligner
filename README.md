# Geometry Aligner

Geometry Aligner registers one pair of RGB point clouds with GeDi descriptors on CUDA and the TEASER++ rigid solver on the CPU.

## Native Windows setup

Use x64 CPython 3.13 and an x64 Visual Studio Developer PowerShell. Both native smoke tests passed with the following combination.

| Component | Verified version |
|---|---|
| GPU and driver | NVIDIA GeForce RTX 4060, compute capability 8.9, 8,188 MiB, driver 610.88 |
| Python | CPython 3.13.13 x64 |
| PyTorch and wheel CUDA | PyTorch 2.14.0+cu132, CUDA 13.2 |
| CUDA Toolkit | NVCC 13.3.33 |
| Visual Studio and compiler | Visual Studio 2026 18.8.1, MSVC 19.51.36252, toolset 14.51.36231 |
| CMake and Ninja | CMake 3.25.0, Ninja 1.13.2 |
| Eigen and bindings | Eigen 3.4.0, pybind11 3.1.0, scikit-build-core 1.1.2 |

PyTorch reported a CUDA minor-version mismatch during extension compilation. The resulting GeDi extension passed CUDA inference with the original 3DMatch checkpoint.

Create and activate a workspace-local environment. Use the Python installer path on systems where the Python launcher is unavailable.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pip install setuptools==78.1.0 wheel==0.48.0 cmake==3.25.0 ninja==1.13.2 pybind11==3.1.0 scikit-build-core==1.1.2 torchgeometry==0.1.2
python -m pip install torch==2.14.0+cu132 --index-url https://download.pytorch.org/whl/cu132
~~~

Check the installed PyTorch and CUDA toolkit versions in the developer shell. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

~~~powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
nvcc --version
~~~

Place the pinned source checkouts in the following locations. The build stages Git archives of those revisions and applies the Windows compatibility changes to the staged sources.

| Checkout | Revision |
|---|---|
| [third_party/gedi](https://github.com/fabiopoiesi/gedi/tree/b3dd86776750d8221f89d39975118da9839b39f7) | b3dd86776750d8221f89d39975118da9839b39f7 |
| [third_party/TEASER-plusplus](https://github.com/MIT-SPARK/TEASER-plusplus/tree/52a9c52ee7d4c838c5e8a75458c33178be5bfb70) | 52a9c52ee7d4c838c5e8a75458c33178be5bfb70 |
| [third_party/eigen](https://gitlab.com/libeigen/eigen/-/tree/3147391d946bb4b6c68edd901f2add6ac1f31f8c) | 3147391d946bb4b6c68edd901f2add6ac1f31f8c |
| [third_party/pmc](https://github.com/jingnanshi/pmc/tree/a2dfd612a501bca83c47206255dbbff619481f97) | a2dfd612a501bca83c47206255dbbff619481f97 |
| [third_party/spectra](https://github.com/jingnanshi/spectra/tree/5c4fb1de050847988faaaaa50f60e7d3d5f16143) | 5c4fb1de050847988faaaaa50f60e7d3d5f16143 |
| [third_party/tinyply](https://github.com/ddiakopoulos/tinyply/tree/c9bb690dfe5e9105961e9e28120c48c9ae084bc6) | c9bb690dfe5e9105961e9e28120c48c9ae084bc6 |

Build both bindings from the project directory in the developer shell. Set the CUDA toolkit path for your machine.

~~~powershell
$native = @{
    GeDiCheckout = './third_party/gedi'
    TeaserCheckout = './third_party/TEASER-plusplus'
    CudaToolkit = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3'
    EigenDir = './third_party/eigen'
    PmcCheckout = './third_party/pmc'
    SpectraCheckout = './third_party/spectra'
    TinyplyCheckout = './third_party/tinyply'
}
.\tools\windows\build_native.ps1 @native
~~~

The script selects the visible GPU's CUDA capability by default. Override it with `-CudaArchitecture` or `TORCH_CUDA_ARCH_LIST`. `-Backend GeDi` and `-Backend Teaser` build individual backends. `-EigenDir` also accepts an installed directory containing `Eigen3Config.cmake`.

The GeDi build uses upstream PointNet++ kernels and places the Open3D ML radius-search import inside the upstream convenience method that uses it. The TEASER++ build links its native solver with scale estimation disabled in the Python adapter. The Windows build uses static solver libraries and disables PCL, docs, and C++ tests. [GeDi extension setup](https://github.com/fabiopoiesi/gedi/blob/b3dd86776750d8221f89d39975118da9839b39f7/backbones/pointnet2_ops_lib/setup.py) · [PyTorch C++ extension guide](https://docs.pytorch.org/docs/stable/cpp_extension.html) · [TEASER++ installation](https://github.com/MIT-SPARK/TEASER-plusplus/blob/52a9c52ee7d4c838c5e8a75458c33178be5bfb70/doc/installation.rst#on-windows)

## Native smoke tests

Download and extract the original 3DMatch checkpoint archive. Its `chkpts/3dmatch/chkpt.tar` file has SHA-256 `15723f382ecf60f7efbf9161f70bffda2d1c817025cb0702350baaa04060f5f4`. [Official checkpoint archive](https://drive.google.com/file/d/1Lpep5QigALjk60h8bNJAUH3DnxtnGcZX/view)

~~~powershell
$env:GEOMETRY_ALIGNER_GEDI_CHECKPOINT = (Resolve-Path './third_party/gedi/data/chkpts/3dmatch/chkpt.tar').Path
.\.venv\Scripts\python.exe -m pytest tests/test_native_backends.py -v
~~~

## Align one pair

Run the CLI with a new output directory. Units and scale are automatic by default.

~~~powershell
python -m geometry_aligner --source source.ply `
    --target target.ply --output-dir results/pair-01 `
    --checkpoint third_party/gedi/data/chkpts/3dmatch/chkpt.tar
~~~

For the supplied scans, the CLI uses the scanner name and sampled cloud size to choose candidate factors. It tests the two observed IDS factors, 1 and 4, when needed. For unnamed scans, it uses a room-scale meter/millimeter estimate and can try a relative scale based on the sampled cloud sizes. The usual geometric checks still apply to every attempt. The report lists the factors tried and the factors used for the result.

Absolute units depend on scanner information or an assumption about scene size. Use `--source-unit` or `--target-unit` when you know the calibration. Each flag accepts `auto`, `m`, `mm`, or a positive finite number of meters per input unit. An explicit factor is kept for every attempt.

The CLI also reads `GEOMETRY_ALIGNER_GEDI_CHECKPOINT` when `--checkpoint` is omitted. Run `python -m geometry_aligner --help` for the calibration options.

| Setting | Default |
|---|---:|
| Working voxel size | 0.015 m |
| GeDi descriptor radius | 0.35 m |
| TEASER++ noise bound | 0.035 m |
| GeDi keypoint cap | 2,500 per cloud |
| CUDA descriptor batch size | 64 |
| Matching tile size | 1,024 descriptors |
| Sampling seed | 42 |
| Geometric inlier distance cutoff | 3 working voxels (0.045 m) |
| Inlier support voxel size | 4 working voxels (0.060 m) |
| Minimum inlier overlap | 20% in each direction |
| Minimum inlier support | 3 occupied support voxels per cloud |
| Minimum feature match support | 8 mutual matches within the TEASER++ noise bound |

These settings were frozen using the `V2_Trubky_Lucid` development scan. Before and candidate scores use the same inlier cutoff.

| Exit code | Output |
|---|---|
| 0 | `aligned_source.ply`, `transform.json`, and `report.json` |
| 1 | Error on standard error |
| 2 | Diagnostic `report.json` with reasons for the unverified alignment |

The aligned PLY preserves finite source vertices and their colors in the target frame and input units. The transform JSON includes the rigid matrix in meters and the corresponding matrix between the original input units. Both matrices act on homogeneous column vectors. The report includes absolute scan paths, point and match counts, geometric metrics, stage timing, and peak memory.

## Align and review scans in the desktop app

Install the viewer extra and launch the app from the project directory in the Windows environment.

~~~powershell
python -m pip install -e ".[viewer]"
python -m geometry_aligner.viewer
python -m geometry_aligner.viewer --result-dir results/pair-01
~~~

Click **Align scans…** to choose a source PLY, a reference PLY, and the folder to save in. Leave **Result folder name** blank to use a name based on the scan filenames. Units default to automatic, and the GeDi checkpoint defaults to the configured or local file when available. The result opens in the comparison viewer when alignment finishes.

Click **Rerun alignment…** on an open result to reuse its scans and saved settings. You can change the input units, GeDi checkpoint, working voxel size, descriptor radius, TEASER++ noise bound, keypoint cap, CUDA batch size, or sampling seed. Each rerun saves to a new result folder.

Click **Manual point pairs…** on an open result to align by landmarks. Right-click a point in **Source**, then right-click the same physical feature in **Reference**. Pick at least three non-collinear pairs. Use four or more well-separated landmarks for a better check on the fit. **Align and save** applies one rigid rotation and translation to the full source at the saved scale, checks whole-scan overlap, and opens a new result.

For scripted use, supply a CSV with six columns in this order. The header is optional.

```csv
source_x_m,source_y_m,source_z_m,target_x_m,target_y_m,target_z_m
```

Coordinates are in meters as displayed before the manual fit. For an accepted run, use the already aligned source coordinates. For an unverified run, use the original source coordinates converted to meters using the saved factor. Reference coordinates use the saved reference factor in either case. The new report records the selected pairs and their residuals.

~~~powershell
python -m geometry_aligner.manual_pairs --result-dir results/pair-01 `
    --pairs landmarks.csv --output-dir results/pair-01-manual
~~~

To review an existing run, click **Open result folder…** and choose the folder containing `report.json`. Saved runs can be viewed without the CUDA registration backends. Both views use meters and share a camera and the same target points. Drag to orbit, middle-drag to pan, scroll to zoom, or use **Reset to target**. Adjust point size and scan visibility in the toolbar, and select **Original RGB** to see the captured colors.

The viewer displays a reproducible spatial preview with at most 500,000 points per cloud. It reuses the same source vertices on both sides. Unverified runs show their diagnostic and the before view when the scans are available. If a scan has moved, use **Locate source scan…** or **Locate target scan…** to relink it for the current review. The viewer checks the SHA-256 of both scans against the saved report, including relinked files. A renamed file with identical content works. For older reports, the viewer checks any stored vertex counts and displays a warning when a relink cannot be verified by content.

### Comparison statistics

The [one-page metrics guide](docs/point-cloud-metrics.pdf) explains each statistic and whether higher or lower is better.

The right panel compares the first scan (source) with the second (reference) before and after alignment. It samples up to 50,000 points per cloud from the viewer preview. With no ROI, the same source vertices are used in both poses. Distance values describe the samples and are displayed in millimeters.

Tick **Shared occupied voxels** to score and display shared coverage. **Voxel size** starts at the displayed run default, and its arrows step by 10% of that default. Enter a size in millimeters or click **Use default** to restore the saved working voxel size. An edited size carries over when opening another result during the same viewer session. **Neighbor cells** sets how far the viewer searches along each grid axis. Zero requires the same cell, and one includes the 26 surrounding cells.

Tick **Show discarded points** to draw the excluded preview points in muted orange and blue. This changes visibility only. The viewer selects shared points before the metric sampling cap, shows the percentage retained from each preview cloud, and carries the selected source vertices back to the before pose. With a 3D ROI active, shared coverage is found inside the box and each pose is evaluated inside that box. Points excluded by the box appear in the discarded layer. The F-score cutoff remains a separate setting.

Click **Set 3D ROI…** to limit the statistics to a box. Drag a face to rotate the box, or drag a handle to move or resize it. You can also enter the unrotated XYZ bounds in meters and the angles in degrees. The angles rotate about the box center around the reference axes in X, Y, Z order. Click **Apply ROI** to evaluate the selected volume.

The box selects points separately from the before and after poses. All metrics, including nearest-neighbor searches and PointSSIM neighborhoods, use points inside the box. The panel shows the counts for each pose and indicates when either cloud has no points in the box. **Clear ROI** returns to the full preview. The ROI applies to the viewer statistics for the open run.

- **C2C mean and RMSE** use the Euclidean nearest-reference distance for every sampled source point. [Diaz et al.](https://doi.org/10.1007/978-3-031-43699-4_20)
- **PointSSIM geometry** compares the local variance of neighbor distances and reports a symmetric score on a 0–1 scale. It uses sample variance, mean pooling and neighborhoods of up to 12 points, including the center. [Alexiou and Ebrahimi](https://doi.org/10.1109/ICMEW46912.2020.9106005) · [Reference implementation](https://github.com/mmspg/pointssim)
- **F-score** is the harmonic mean of source-to-reference precision and reference-to-source recall. Both count distances strictly below the editable cutoff. The cutoff starts at the saved run's evaluation threshold and applies to both poses. [Tanks and Temples](https://www.tanksandtemples.org/tutorial/)
- **Hausdorff** uses the larger of the two directed maximum distances. **Hausdorff 96%** uses the larger of the two directed 96th percentiles, computed by nearest rank. [Javaheri et al.](https://arxiv.org/abs/2003.13669)

## Reproduce the development validation

From the project directory, set the checkpoint and run the validation with the native Windows environment.

~~~powershell
$env:GEOMETRY_ALIGNER_GEDI_CHECKPOINT = (Resolve-Path './third_party/gedi/data/chkpts/3dmatch/chkpt.tar').Path
.\.venv\Scripts\python.exe tools/validation/run_windows.py --case known-pose --output-root results/validation
.\.venv\Scripts\python.exe tools/validation/run_windows.py --case wrong-unit --output-root results/validation
.\.venv\Scripts\python.exe tools/validation/run_windows.py --case insufficient-overlap --output-root results/validation
.\.venv\Scripts\python.exe -m pytest tests/test_known_pose.py -v
~~~

Each invocation reads `Scans/V2_Trubky/PROCESSED/V2_Trubky_Lucid.ply` and creates a fresh child of the output root containing the generated PLY files, the known pose and CLI exit code in `fixture.json`, and the CLI's `result` folder. Open the `result` folder in the viewer. The known-pose run checks a 2° rotation and 0.020 m translation error limit and checks the exported XYZ and RGB. Each rejection run verifies CLI exit 2 and a diagnostic-only result folder. The validation script exits 0 when its case meets these expectations.

## Real cross-sensor validation

With the checkpoint environment variable set as above, run both approved real pairs using fresh output directories:

~~~powershell
.\.venv\Scripts\python.exe tools/validation/run_windows.py --case real-pairs --output-root results/validation
.\.venv\Scripts\python.exe -m pytest -v
~~~

The runner prints `Validation run at <path>` for the fresh folder. Launch `python -m geometry_aligner.viewer`, choose **Open result folder…**, and select `barel-lucid-to-photoneo` or `roh-photoneo-to-lucid` inside that folder.

The commands use the Barel Lucid source in meters and Photoneo target in millimeters, then the full Roh Photoneo source in millimeters and Lucid target in meters. [Windows validation notes](docs/validation/windows-registration.md) contain measurements, fresh scripted outputs, viewer evidence, and limitations. The scans and checkpoint must be present locally. Review placements visually; no surveyed landmark ground truth was available.
