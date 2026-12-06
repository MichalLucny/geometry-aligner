# Windows cross-sensor validation

The following native Windows x64 runs use the RTX 4060 (8,188 MiB), frozen defaults in the README and the original 3DMatch checkpoint. The two fresh scripted results were accepted on 6 December 2026. A full test suite was running concurrently, so timings are single observations under shared load, not benchmarks. Reports contain all counts, configuration, metrics, and stage measurements.

| Pair | Source input / finite / working | Target input / finite / working | Mutual / final inlier matches | Result |
|---|---:|---:|---:|---|
| Barel Lucid m → Photoneo mm | 108,660 / 108,660 / 7,363 | 6,154,782 / 6,154,782 / 8,904 | 177 / 66 | [report](../../results/validation/real-pairs-738bql2v/barel-lucid-to-photoneo/report.json) |
| Roh Photoneo mm → Lucid m | 22,000,004 / 22,000,004 / 23,294 | 307,200 / 307,200 / 21,441 | 591 / 261 | [report](../../results/validation/real-pairs-738bql2v/roh-photoneo-to-lucid/report.json) |

Scores use working clouds and a 0.045 m inlier cutoff; RMSE and median cover inliers, not all points. The source and target overlap fractions have different denominators. Refinement was selected for both.

| Pair / stage | Source overlap | Target overlap | Inlier RMSE m | Inlier median m |
|---|---:|---:|---:|---:|
| Barel before | 0.0767 | 0.0869 | 0.02664 | 0.02352 |
| Barel solver | 0.5974 | 0.4864 | 0.01967 | 0.01258 |
| Barel refined / final | 0.6761 | 0.5658 | 0.01330 | 0.00683 |
| Roh before | 0.0583 | 0.0711 | 0.02636 | 0.02305 |
| Roh solver | 0.8186 | 0.8910 | 0.01917 | 0.01398 |
| Roh refined / final | 0.8368 | 0.9061 | 0.01174 | 0.00834 |

| Timing in seconds | Barel | Roh |
|---|---:|---:|
| PLY read | 0.119 | 0.417 |
| Preprocess | 0.720 | 2.296 |
| GeDi | 4.532 | 5.145 |
| Match | 0.097 | 0.102 |
| Screen | 0.00027 | 0.00031 |
| Solve | 0.018 | 0.059 |
| Refine | 0.747 | 1.115 |
| Score | 0.088 | 0.457 |
| Export | 0.016 | 2.887 |
| Reported elapsed | 8.205 | 14.672 |
| Peak process working set | 1,433,960,448 bytes | 1,487,777,792 bytes |
| Peak CUDA allocated | 356,942,336 bytes | 356,942,336 bytes |

Stage measurements are report instrumentation and need not sum to elapsed. Peak CUDA allocation is PyTorch allocation, not total GPU memory use. Dense Roh completed on the 8 GB device. No additional GPU stage or tuning was introduced.

## Visual review and limitations

The independently opened native viewer results at `results/validation/barel-lucid-to-photoneo` and `results/validation/roh-photoneo-to-lucid` were inspected. Barel's shared barrel curve and adjacent surface move into agreement. Roh's corner seam and upper and lower planar faces fit better. Sensor-only regions remain, and these observations do not establish absolute accuracy: surveyed landmark pairs were unavailable, so no landmark residuals can be reported. The 1,000 sampled XYZ and RGB rows for each export were independently checked against the source and raw-input transform. Both original source payloads had the counts listed above.

The viewer verification exercised linked orbit, pan, zoom, reset, visibility, point size, RGB, a moved-scan relink and an unverified result. Barel displayed 108,660 source and 500,000 target points. Roh displayed 500,000 source and 307,200 target points. Loads took 1.820 s and 6.174 s, with 89 and 304 timer callbacks respectively during loading. The dense viewer peak working set was 516.7 MiB. The render cap is 500,000 per cloud.

## Reproduce

From the project directory after setup, use the checkpoint environment variable and execute:

```powershell
$env:GEOMETRY_ALIGNER_GEDI_CHECKPOINT = (Resolve-Path './third_party/gedi/data/chkpts/3dmatch/chkpt.tar').Path
.\.venv\Scripts\python.exe tools/validation/run_windows.py --case real-pairs --output-root results/validation
.\.venv\Scripts\python.exe -m pytest -v
```

The runner prints `Validation run at <path>` for the fresh folder. Launch `python -m geometry_aligner.viewer`, choose **Open result folder…**, and select `barel-lucid-to-photoneo` or `roh-photoneo-to-lucid` inside that folder.

Each real-pairs invocation creates a fresh `real-pairs-*` folder and invokes the ordinary CLI for both pairs, checks exit status, accepted status, source input and finite counts, nonzero working count and exported vertex count. Results can differ with hardware and solver execution. Review each placement before use; acceptance is a geometric threshold, not ground truth.

## Final deliverable runs

The final native CLI accepted both pairs again with the same frozen calibration after the result-integrity and feature-geometry checks were added. Both reports record SHA-256 identities for the original scans. The full checkpoint-enabled test suite passed 62 tests.

| Saved result | Aligned source vertices | Elapsed | After inlier RMSE at 45 mm cutoff | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Barel Lucid to Photoneo | 108,660 | 8.05 s | 13.30 mm | 340.4 MiB |
| Roh Photoneo to Lucid | 22,000,004 | 14.11 s | 11.74 mm | 340.4 MiB |

The final Barel comparison was saved locally and opened from the project directory.

```powershell
.\.venv\Scripts\python.exe -m geometry_aligner.viewer --result-dir .\results\final\barel-lucid-to-photoneo
```
