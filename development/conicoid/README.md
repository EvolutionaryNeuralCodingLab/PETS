# Conicoid (Swirski) as the main gaze route

**Status:** in progress. **Branch:** the working line (`ephys_analysis`) until this piece gets its own branch from main.

Substantiating the conicoid (Swirski) eye model as PETS's main eye-angle tool, with Kerr as the check against it. Kerr stays the default until this is done.

## What is here

| Folder or file | What it is |
|---|---|
| `kerr_relative_error/` | How far Kerr angles are from the truth; its `outputs/` feed `analysis/kerr_component_error_export.py` and Fig S1 |
| `conicoid_relative_error/` | The same question for the conicoid route |
| `s1a_kerr_simulation/` | The Fig S1a simulation |
| `eye_simulation/` | The Nov 24 physical-eye simulation draft: Blender scenarios, rendering, analytic projection, scoring. Its finished parts are in `physical_eye_simulation/` at the repo root |
| `Lizard_MRI/` | MRI meshes for the simulation (on this computer only; not in git) |
| `handoff_conicoid_kerr.md` | Open questions from the last handoff |

## Still to do

The scoring, comparisons on real blocks, and the questions in `handoff_conicoid_kerr.md`.

## Graduates (step 6 of the consolidation plan)

The conicoid package, ellipse v2, batch rotation correction, the Conicoid tab and Kerr check, and `physical_eye_simulation` as the verification toolkit. They are tested on synthetic ground truth.

## The Conicoid tab (moved here from `docs/preprocessing.md`, 2026-12-21)

The Refine and Conicoid tabs are experimental and stay on working branches (`tabs/experimental.py`). What the docs said about them:

| Tab | Result |
|---|---|
| **Refine** (optional) | image-based ellipse refinement sidecars (`*_eye_data_refined_<tag>.csv`) |
| **Conicoid** | gaze normal `c_nx/c_ny/c_nz` in `left/right_conicoid_angle_<tag>.csv`, merged `*_eye_data_degrees_<tag>_conicoid.csv`, `conicoid_fit_meta_<tag>.json` |
| **Conicoid → Compare with Kerr** | `conicoid_vs_kerr_<tag>.csv`, `conicoid_vs_kerr_summary_<tag>.csv`, `conicoid_vs_kerr_<tag>.png` |

### Conicoid and the Kerr check

Kerr is the default gaze method. Conicoid (Swirski's pupil-on-sphere fit) is experimental: it is accurate on simulated eyes but not yet validated on real recordings. It never overwrites Kerr's output. Run both with the same `name_tag`, then press **Compare with Kerr** in the Conicoid tab (the batch run does this automatically when Kerr outputs exist).

- **Gaze result** is the unit normal `c_nx/c_ny/c_nz`. `c_phi/c_theta` are the same direction in Kerr's nested chart, kept for old consumers.
- **Disagreement** is the 3D angle between the conicoid normal and the normal implied by Kerr's `(phi, theta)`. Pairs are never subtracted. The summary lists the median, 90th percentile, and the fraction of frames that stayed finite for each method, per eye.
- **Ellipse geometry** must be version 2 (`analysis/ellipse_geometry_meta.json`, written by current Sync/Verify). For older blocks, the repaired `analysis/ellipse_v2/` tables from `python -m eye_tracking_system_tools.preprocessing.ellipse_recovery` are used instead. Otherwise the tab refuses to run.
- **Principal point** is the per-eye Kerr reference from Verify (`self_kerr_refs.csv`); the image centre is used, with a warning, when it is missing.
- **Focal length** comes from `analysis/LR_focal_length.csv` (`L_focal_length`, `R_focal_length`, in pixels), else the documented 652.6 px fallback (QILENS 3.7 mm on OV5647, scaled to 640 px). The source is recorded in `conicoid_fit_meta_<tag>.json` and in the comparison summary. Calibration's `LR_pix_size.csv` is not used: it is millimetres per pixel at the eye, not the sensor pixel pitch, so it does not give a focal length.
- **Sphere method** is Swirski 2D with RANSAC on. Dierkes 3D is selectable but provisional: it has not been validated against ground truth.

`examples/compare_kerr_conicoid_ground_truth.py` scores both methods against the synthetic Blender grid in `development/conicoid/kerr_relative_error/` with the same 3D-angle function.
