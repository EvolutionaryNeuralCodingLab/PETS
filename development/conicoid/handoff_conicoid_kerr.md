# Handoff: Swirski as the main gaze route, Kerr as the check

This file is for the next agent. Read it before planning. Do not implement the pipeline from this file. Write a plan, and ask the questions in the last section before that plan treats those points as decided.

The work below was done on `development/ellipse_rotation_angle_fix` (in sync with origin at `ec1f589` when this was written). The Swirski implementation is not on this branch. The comparison script loads it with `git archive` from branch `conicoid_approach`.

## What we are trying to leave in the repository

The preprocessing GUI should be able to run two gaze analyses on a naive block and compare them.

Swirski (the conicoid fit) is the analysis we want to trust. Kerr stays in the pipeline as a sanity check that the block, the ellipse, and the reference point still behave. Kerr is not removed, and its columns are not overwritten. A block that has never been through this GUI should be able to run both, write both results, and show the disagreement as an angle between gaze directions.

That GUI work belongs in an eventual pull request onto `conicoid_approach`. It should clean that branch up and add two things: a finished ellipse-rotation correction tool, and a Conicoid tab in the preprocessing GUI, next to the existing Kerr tab. The tab and the batch path should follow the scoring rules in this file.

Before that pull request, the ellipse-rotation work that already lives on `development/ellipse_rotation_angle_fix` needs an intermittent push. A lot of it is still untracked. Do not assume a clean checkout of the pushed branch can import it.

## What the conicoid fit does

An image ellipse is the projection of a circular pupil. With a pinhole, one ellipse becomes a cone. The cone has two possible circles, so one frame does not give a unique gaze or a unique distance. Swirski uses many frames from one eye: the lines implied by those cones have to meet at one sphere center. Each pupil is then placed on that sphere, and the gaze is the direction from the center through the pupil. That direction is the result. It is stored as `c_nx`, `c_ny`, `c_nz`.

Focal length is only the image plane the cone is built on. Eye distance and pupil radius scale the sphere and then drop out of the direction. On the synthetic grid, changing `eye_z` from 4 to 80 and pupil radius from 0.5 to 4 did not move the angle at all.

Kerr never builds that direction. `BlockSync.kerr` uses the pupil center and an internal length from the roundest pupil, then writes a nested pair: horizontal angle from the horizontal offset, then vertical angle from the vertical offset divided by the cosine of the horizontal angle. Those two numbers are not independent rotations. The GUI runs this from `tabs/kerr_tab.py` through `calculate_kerr_angles.py`, and stores `k_phi` and `k_theta`.

## What we changed, and why the first score was wrong

The first comparison subtracted Kerr’s nested pair from the simulation’s command angles (`x_angle`, `y_angle`). Those are different coordinates. A yaw followed by a pitch has the unit normal

```text
(sin x · cos y,  sin y,  −cos x · cos y)
```

Kerr’s formula does not invert that normal. On this grid, subtracting the Kerr pair of a perfect direction from the command angles still has a median of 4.94°. A straight-line fit of that subtraction splits into a slope of about 0.80 horizontally and 1.13 vertically. That split looked like a camera with two focal lengths. It was the coordinate change. The 4.9° floor near 310 px was the same thing: the fit had already found the direction, and the score was punishing the chart.

The score used now turns both outputs back into directions and takes the angle between them.

- Kerr’s `(φ, θ)` inverts to `(sin φ, sin θ cos φ, −cos φ cos θ)`.
- Swirski’s stored pair inverts with the same function, which returns its toward-camera normal. Prefer the stored normal (`c_nx`, `c_ny`, `c_nz`) when it is available, so the comparison does not depend on the round trip.
- The reported error is `arccos` of the dot product, in degrees.
- Arrows, when a map needs them, use a second chart of that same normal: `yaw = atan2(n_x, −n_z)` and `pitch = arcsin(n_y)`. This chart returns the command angles exactly. A correct direction draws no arrow. `hypot` of those chart differences is not the gaze error. The color is the 3D angle.

Checked on all 15,367 command directions of the synthetic table: the chart matches the command angles to about 10⁻¹⁴ of a degree, a direction compared with itself is zero to about 10⁻⁶ of a degree, and inverting the Kerr pair of a perfect direction comes back to within 10⁻⁶ of a degree. The old subtraction of that same perfect direction remains 4.94°.

## Numbers from the synthetic table

These numbers are for one Blender table only:

`outputs/material_aggregation_for_PDF_final/S1/metadata/ellipse_angle_mapping_correct_diameter_08mm_distance_13mm.csv`

15,367 frames, command angles on a 1° lattice from −60° to +60°. No images or blend file are in the repo. The filename says an 8 mm eye at 13 mm. The rendered pupil centers follow about `60.4 × (sin x cos y, sin y)` across the whole grid (RMS about 0.3 px). They do not follow a 653 px pinhole.

`653 px` is `(3.7 / 0.0014) × (640 / 2592)`: the QILENS 3.7 mm lens on an OV5647 sensor, scaled onto a 640-wide image. It is the fallback in `conicoid/camera.py` when a block has no `LR_focal_length.csv`. It is not a focal length stored in the Blender table. Half of it is 326 px.

Ellipse convention that kept every frame on this table: the stored axes are full lengths, `axs_1` is the shorter axis, Swirski semi-axes are the stored axes divided by 2, and the major-axis angle is `ellipse_phi + 90°`. RANSAC was off. Reference point `(320, 240)`.

After the 3D score, on that convention:

| Setting | Median 3D error | Frames kept | Yaw slope | Pitch slope |
|---|---:|---:|---:|---:|
| Kerr (its own internal length, about 55 px) | 6.41° | 95.3% | 1.24 | 1.13 |
| Swirski at 355 px | 0.34° | 99.3% | 1.02 | 1.01 |
| Swirski at 325 px (nearest grid point to 653/2) | 0.44° | 99.5% | 1.00 | 1.00 |
| Swirski at 652.6 px | 3.45° | 97.3% | 1.13 | 1.08 |
| Swirski at 1000 px | 4.74° | 96.0% | 1.18 | 1.10 |

The valley around 325–355 px is flat. 355 px is where this table’s 3D error is lowest. It is not the lab camera, and it must not be copied onto real video. At 355 px the fitted sphere radius was about 2.1 mm with the center held at z = 13, not the 4 mm radius in the filename. A good direction does not mean the eye is the right size in millimeters.

Eye distance and pupil radius do not move the direction. A ±4 px principal-point shift at 355 px moves the median from 0.34° to as much as 0.90°. `(320, 240)` was the best cell on this table. `swirski_2d` and `dierkes_3d` matched here. Refraction was not tested.

## Rules that have to survive into the pipeline

1. The gaze result is the unit normal. Degrees of error are the angle between two normals. Do not subtract `φ` from `θ`, and do not treat `hypot(Δφ, Δθ)` as that angle.
2. Kerr’s nested pair is a chart, not the direction. Invert it before comparing it with Swirski or with a stimulus defined as a horizontal rotation and a vertical rotation. Subtracting `c_phi − k_phi` is only a comparison inside Kerr’s chart, and even then the vertical Kerr angle is scaled by `cos φ`.
3. If a tool already reads `k_phi` and `k_theta`, keep writing those columns from Kerr. Write Swirski beside them (`c_nx`, `c_ny`, `c_nz`, and a Kerr-chart pair only where an old consumer needs one). Convert back to a normal before any number that claims to be degrees of gaze.
4. On a real block, use that block’s focal length: `analysis/LR_focal_length.csv`, else `LR_pix_size.csv` with the 3.7 mm lens, else the documented 653 px fallback. Do not retune the synthetic 355 px.
5. Turn RANSAC on for real ellipses. It was off only because this table has no blinks or failed fits.
6. Do not reuse this table’s axis convention on current ellipse geometry. `ellipse_fit.py` version 2 already stores semi-axes, with `width` the major semiaxis and `phi` the major-axis angle in radians. The synthetic CSV stored full axes and a short-axis angle in degrees. Feeding version-2 rows through the synthetic “divide by 2 and add 90°” path would silently look like a wrong focal length. Check the convention on one real frame before trusting a block.
7. Eye distance and pupil radius can stay at the existing defaults unless a real residual says otherwise. They did not move the direction here.
8. The angle bug comes back wherever a direction is saved as a pair and later subtracted from a pair from a different chart. The comparison between Swirski and Kerr on a real block has to call the same 3D score as `examples/compare_kerr_conicoid_ground_truth.py`.

## Where the code and the evidence are

On this branch, committed:

- `src/eye_tracking_system_tools/preprocessing/ellipse_fit.py` — geometry version 2.
- `src/eye_tracking_system_tools/preprocessing/BlockSync_class.py` — `BlockSync.kerr`.
- `src/eye_tracking_system_tools/preprocessing/calculate_kerr_angles.py` — writes `k_phi`, `k_theta`.
- `src/eye_tracking_system_tools/annotation/preprocessing_gui/tabs/kerr_tab.py` — Kerr stage in the GUI.
- `src/eye_tracking_system_tools/annotation/preprocessing_gui/app.py` — tab order is Sync, Verify, Kerr, Calibration, Explore, Saccades, Behavior, Sync-free.
- `docs/preprocessing.md` — Kerr is step 3 of the recommended order.

Untracked on this branch when this was written. A clean checkout cannot import these:

- `src/eye_tracking_system_tools/preprocessing/ellipse_overlay.py`
- `src/eye_tracking_system_tools/preprocessing/ellipse_geometry_meta.py`
- `src/eye_tracking_system_tools/preprocessing/ellipse_recovery.py`
- `src/eye_tracking_system_tools/annotation/preprocessing_gui/overlay_versions.py`
- `examples/compare_ellipse_pipelines.py`
- `examples/compare_kerr_conicoid_ground_truth.py`
- `examples/assemble_kerr_swirski_report.py`
- `tests/` (ellipse tests)

Swirski itself:

- Branch `conicoid_approach`, package `src/eye_tracking_system_tools/preprocessing/conicoid/`.
- The comparison script imports `CameraIntrinsics` and `fit_eye_and_gaze` from a temp extract of that branch. It does not import them as `eye_tracking_system_tools.preprocessing.conicoid`, because that name collides with the installed package.
- `conicoid/angles.py` — `gaze_to_kerr_angles`. This is the nested chart. Keep it for consumers that need Kerr columns. Do not use it as the error.
- `conicoid/camera.py` — 3.7 mm / OV5647 fallback, 652.6 px at 640×480.
- `conicoid/eye_model.py` — unproject, sphere, snap. Gaze after the snap is the radial. `eye_z` and `pupil_radius` do not survive into that direction.

Evidence, local, not necessarily committed:

- `outputs/kerr_vs_conicoid_ground_truth/sweep_focal_120_1000.csv` — 3D-error sweep, 120 to 1000 px in steps of 5, plus 652.6 px.
- `outputs/kerr_vs_conicoid_ground_truth/sweep_knobs_focal.csv` — eye distance, pupil radius, and principal point at 355 px and at 652.6 px.
- `outputs/kerr_vs_swirski_report/` — plots and `README.md` from that score.
- `outputs/ellipse_recovery/` — gitignored ledger of the orientation repair. Re-read it. Do not trust remembered counts of how many blocks were repaired.

Earlier ellipse-rotation state, as left on this branch: geometry version 2 is implemented. Orientation-only repair was run for `PV_*` blocks that the ledger marked auto-repairable, without touching the original tables. Degree-edited verified tables, blocks that need a refit, blocks with missing inputs, and non-`PV_*` animals were not finished. Confirm that against the ledger before describing it in the plan.

## What the plan needs to cover

Ask the questions below first. Then write a plan with two delivery steps. Do not start the implementation as part of writing the plan.

**Intermittent push, this branch.** `development/ellipse_rotation_angle_fix`. Commit and push the ellipse-rotation correction that is actually ready: the untracked modules the branch already imports, their tests, and whatever recovery behavior the user says is in scope for this push. Leave Kerr as it is. Do not vendor the conicoid package onto this branch in this push unless the user says so. This history is unrelated to `main`.

**Later pull request, `conicoid_approach`.** Clean that branch up and add the Conicoid tab plus a batch path that a naive block can run. The tab sits in the preprocessing GUI beside Kerr. Running it writes the normal and, beside it, Kerr’s existing outputs. The comparison between them uses the 3D angle. The ellipse-rotation correction from the intermittent push has to be available to that branch before the conicoid fit trusts live ellipses. The pull request description should say that Kerr remains the check, and that downstream tools which still read `k_phi` / `k_theta` are unchanged until a separate migration.

The plan should name the real insertion points: `tabs/__init__.py`, `app.py` `_TAB_CLASSES`, `docs/preprocessing.md` step order, `calculate_kerr_angles.py` as the pattern for a sibling writer, and `fit_eye_and_gaze` as the function the tab calls. It should say how a naive block gets a focal length, how RANSAC is turned on, and how the comparison CSV is written (per eye, the 3D angle, and the fraction of frames that stayed finite). It should not propose a focal-length sweep on real video, separate `fx` and `fy`, or a change to eye distance and pupil radius.

## Ask before the plan freezes these

These are not decided. Ask the user. Do not pick a default and bury it in the plan.

1. For the intermittent push, which untracked files go in, and is the synthetic comparison (`examples/compare_kerr_conicoid_ground_truth.py`, the report assembler, this handoff) part of that commit or only notes that stay local?
2. Should the Conicoid tab run automatically after Verify and Kerr, or only when the user asks? On a naive block, is “both analyses” one button or two tabs the user runs in order?
3. What should the comparison look like once it exists: a CSV only, a CSV plus a short summary in the tab, or also a plot? Is the summary the median 3D angle and the fraction of finite frames, or do they want the disagreement drawn on the session timeline?
4. Kerr’s reference point today comes from `analysis/self_kerr_refs.csv`, chosen in Verify. Does Swirski use that same point as the principal point, the image center, or a calibration value from `LR_focal_length.csv` / `LR_pix_size.csv`?
5. The synthetic fit used `swirski_2d`. On a real block, is `swirski_2d` the one to ship, or should the tab run `dierkes_3d` as well and show both?
6. Ellipse-rotation scope for the pull request: is the tool only the version-2 writer plus the orientation repair already ledgered, or does it also include the refit cases and the non-`PV_*` animals before conicoid is allowed to run on them?
7. Saccades, Explore, and Block Annotator still consume Kerr angles. For this pull request, do they keep reading `k_phi` / `k_theta` with no change, or should any one of them grow a switch to the Swirski normal?
8. The two branches have unrelated history. Confirm the order: push the ellipse-rotation branch first, then open the conicoid pull request against `conicoid_approach`, rather than merging either branch into `main`.
