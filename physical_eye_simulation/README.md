# Physical eye simulation — Kerr vs Swirski (conicoid)

Lightweight, GitHub-friendly package for comparing **Kerr** nested gaze angles
with the **conicoid / Swirski** sphere fit on a physical-eye–inspired pupil
simulation. Defaults match the Pogona (bearded dragon) MRI landmarks and the
PETS paper camera (3.7 mm lens on OV5647 @ 640×480 → **f ≈ 652.6 px**).

Large render dumps (videos, frame sequences, MRI meshes) are **not** stored
here; archive them separately (e.g. Zenodo). This folder is the **code
savepoint** plus one reference heatmap from the Pogona study.

## Why this exists

Most laboratory eye-tracking pipelines (including the historical PETS path)
convert pupil ellipses to gaze with **Kerr’s** nested `arcsin` mapping: cheap,
approachable, and good enough for many ethological questions. We wanted to
know whether that residual was acceptable for our work.

On a physical-eye simulation with known ground-truth gaze:

- **Kerr** leaves a systematic error that grows with eccentricity and with
  how far behind the pupil the eye rotates. For the Pogona eye rotating about
  its sclera-sphere centre with the camera at 13 mm: **~5.6–6.4° median within
  ±30°** of rest, and ~12–13° over the full ±60° grid (exact ellipses).
- **Swirski / conicoid** recovers gaze to **~0.007°** on exact ellipses, and
  **~0.24° within ±30° (~0.75° over ±60°)** when ellipses are fitted to
  rendered images with a sub-pixel edge — including renders of the full MRI
  eye around the pupil.
- Near straight-ahead gaze (within ~±7°) the pupil image is almost circular,
  its tilt direction is undefined, and the Swirski fit drops those rendered
  frames (the small blank disc in the rendered rows). About 4% of rendered
  frames are dropped in total.
- The MRI eye has no eyelids, and its rim never covers the pupil within ±60°;
  occlusion in real recordings (lids) is not modelled here.

**This is simulation only.** Swirski / conicoid is experimental in PETS: on real
recordings it has not been validated yet, and Kerr (`k_phi` / `k_theta`) is the
default gaze method. This package makes the comparison reproducible with **tweakable camera and eye knobs**.

Reference plate from the Pogona MRI-based study (both eyes; rows: exact
ellipses for Swirski and Kerr, Swirski on pupil-only renders, Swirski and Kerr
on renders of the full MRI eye; sclera-sphere pivot, camera 13 mm, 1° grid,
sub-pixel pupil fit; regenerated 2026-11-30 after the frame fix below):

![Kerr vs Swirski on Pogona simulation](examples/kerr_vs_swirski_pogona.png)

(`examples/kerr_vs_swirski_pogona.pdf` is the same figure.)

## Analytic vs Blender

| Mode | What you get | Needs |
|------|----------------|-------|
| **`analytic` (default)** | Exact pinhole image of a circular pupil → Kerr & Swirski heatmaps | Python + repo `src/` |
| **`blender`** | Same scoring on ellipses fitted from EEVEE frames of a **lightweight** sphere+pupil eye | Blender installed |

Analytic answers: *“If the ellipse were perfect, which method is right?”*  
Blender answers: *“What does imaging + fitting (and optional occlusion) cost?”*

## Quick start (analytic)

```bash
# from the PETS repo root
PYTHONPATH=.:src python -m physical_eye_simulation.run

# custom camera / geometry
PYTHONPATH=.:src python -m physical_eye_simulation.run \
  --lens-mm 3.7 --sensor-width-mm 3.6288 --width 640 --height 480 \
  --distance-mm 16 --pivot sclera_sphere_centre \
  --sides right left --step-deg 1 \
  --out outputs/physical_eye_simulation_runs/my_cam
```

Defaults live in [`config_default.yaml`](config_default.yaml). Geometry defaults
are Pogona landmarks in [`geometry/`](geometry/).

Outputs per scenario: `ground_truth_analytic.csv`, `eval_analytic/` heatmaps
and `summary.csv`.

## Optional Blender path

```bash
PYTHONPATH=.:src python -m physical_eye_simulation.run --mode blender --step-deg 5
```

This builds a **lightweight analytical eye** (sclera sphere + black pupil disc,
no MRI mesh) via
[`blender_build_analytic_eye.py`](blender_build_analytic_eye.py), renders with
EEVEE, fits ellipses, and scores Kerr / Swirski. Use a coarser `--step-deg`
for smoke tests; 1° grids are slow.

### MRI-mesh renders (occlusion by the real eye)

With the decimated MRI meshes available locally (not in git; default
`physical_eye_simulation/local/cache/<side>_eye_decimated.obj`, or the folder in
`PETS_EYE_LOCAL_DIR`), the full eye can be rendered around the pupil, so the eye's own anatomy can hide part of it.
One command runs the whole example (both eyes, one pivot, one camera
distance), and writes a README with the run's numbers next to its outputs:

```bash
PYTHONPATH=.:src python -m physical_eye_simulation.mri_example            # sclera-sphere centre, 13 mm, 1° grid
PYTHONPATH=.:src python -m physical_eye_simulation.mri_example --step-deg 5 --out /tmp/quick   # quick check
```

It builds each eye's scene (`blender_build_scenario.py`), renders two
**lossless videos** per eye with `blender_render_frames.py` (pupil only, the
cost of fitting; and with the MRI eye, adding what the eye's own anatomy
hides), fits the pupil in every frame (`render_and_fit.fit_scenario`), scores
Kerr and Swirski (`evaluate.evaluate_scenario_dir`), and draws the plate, a
fit-overlay video and a shaded showcase video (`blender_render_showcase.py`).

Analysis frames are written as one FFV1 `.mkv` per condition (bit-exact, with
Blender's render dither turned off), not one PNG per frame: a 1° grid is 14,641
frames, which was ~12 GB as PNGs. `fit_scenario` reads `<frames_subdir>.mkv`
when present and falls back to a PNG folder (`blender_render_frames.py --png`).

`fit_scenario` finds the pupil edge at sub-pixel accuracy by default (an
iso-contour of the anti-aliased edge, in the same pixel-centre convention as
the camera model). `subpixel=False` reproduces the earlier fit, which placed
centres half a pixel off and shrank the minor axis by ~4%. Scenes are built with
the mesh cleared in front of the pupil aperture (`--aperture-scale`, transparent
cornea), so MRI voxel noise at the lens opening cannot speckle the pupil.

### Coordinate frames (read before touching mesh code)

The MRI meshes are cached as OBJ files, which are **Y-up**. Blender's importer
maps OBJ `(x, y, z)` to `(x, −z, y)`, and the landmarks (and so every
`eye_geometry_*.json`) live in that imported frame. Any code that reads OBJ
vertices directly must apply
[`mesh_frames.obj_yup_to_blender_zup`](mesh_frames.py) first. Before
2026-11-30 two places did not: the sclera-sphere pivot sat ~20 mm outside the
eye (which made Kerr look accurate for one eye only), and the MRI mesh was off
camera in the "mesh" renders. `tests/test_eye_simulation_geometry.py` guards
both.

### Using your own MRI / landmarks (like the Pogona annotation)

1. Prepare eye surface meshes and place landmarks in Blender (`fovea_pit`,
   `lens_centre`, `pupil_disc`, `eye_centre`; optical axis = fovea → lens).
2. Export geometry JSON in the same schema as `geometry/eye_geometry_*.json`
   (or adapt `read_annotations.py` to your object names).
3. Point `--geometry-dir` at that folder and re-run `--mode analytic` or
   `--mode blender`.

MRI STLs and multi‑MB annotation `.blend` files stay **out of this package**;
keep them locally or on Zenodo.

## Package layout

```
physical_eye_simulation/
  README.md
  run.py / config_default.yaml
  geometry/eye_geometry_{left,right}.json
  examples/kerr_vs_swirski_pogona.{png,pdf}
  camera_model.py
  local_paths.py                  # where the local meshes and .blend files are
  mesh_frames.py                  # OBJ (Y-up) → Blender (Z-up) convention
  analytic_projection.py
  evaluate.py
  blender_build_analytic_eye.py   # lightweight sphere+pupil
  blender_build_scenario.py       # MRI mesh + pupil scene (needs local cache)
  blender_render_frames.py        # lossless analysis video (or --png)
  blender_render_showcase.py      # shaded display video (.mp4), not for scoring
  mri_example.py                  # one-command MRI-eye example + output README
  blender_build_annotation.py / read_annotations.py / render_and_fit.py
```

## Citations

- **Safaee-Rad et al. (1992)** — circular feature unprojection / conicoid
  (the “Reza” foundation for recovering a 3D circle from its image ellipse):  
  Safaee-Rad, R., Tchoukanov, I., Smith, K. C., & Benhabib, B. (1992).
  Three-dimensional location estimation of circular features for machine
  vision. *IEEE Transactions on Instrumentation and Measurement*, *41*(3),
  312–317. https://doi.org/10.1109/19.139454

- **Świrski & Dodgson (2013)** — multi-frame pupil-on-sphere fit used here
  (via the PETS `conicoid` port of singleeyefitter):  
  Świrski, Ł., & Dodgson, N. A. (2013). A fully-automatic, temporal approach
  to single camera, glint-free 3D eye model fitting. *Proceedings of the IEEE
  Conference on Computer Vision and Pattern Recognition Workshops* (PETMEI).  
  Implementation reference: https://github.com/LeszekSwirski/singleeyefitter

- **Kerr nested-angle mapping** — the production transform in PETS
  (`BlockSync.kerr`): horizontal then vertical `arcsin` of pupil-centre offsets
  from a reference, using an internal length scale. It is the approachable
  baseline most of our ethological pipelines used before the conicoid path;
  see the PETS preprocessing docs and `BlockSync_class.kerr` for the exact
  formulae used in this repository.

## Tests

```bash
PYTHONPATH=.:src pytest tests/test_eye_simulation_projection.py tests/test_eye_simulation_geometry.py -q
```
