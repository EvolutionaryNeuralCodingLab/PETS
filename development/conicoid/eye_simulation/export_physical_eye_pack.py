"""Assemble the exportable ``physical_eye_simulation`` verification pack.

Creates videos with ellipse overlays, copies Blender scenes / heatmaps /
geometry, and writes a self-contained README.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SRC_OUT = REPO / "outputs" / "pogona_eye_simulation"
ANN = REPO / "development" / "conicoid" / "eye_simulation" / "annotations"
CODE = REPO / "development" / "conicoid" / "eye_simulation"
PACK = REPO / "physical_eye_simulation"

SIDES = ("right", "left")
PIVOTS = ("eye_centre", "sclera_sphere_centre", "lens_centre")
DISTANCES = (10, 13, 16)
CODE_FILES = (
    "mesh_tools.py",
    "blender_build_annotation.py",
    "read_annotations.py",
    "camera_model.py",
    "analytic_projection.py",
    "blender_build_scenario.py",
    "blender_render_pupil_only.py",
    "render_and_fit.py",
    "evaluate_scenarios.py",
    "write_report.py",
    "run_render_all.sh",
    "export_physical_eye_pack.py",
)


def _draw_ellipse(img: np.ndarray, cx, cy, w, h, phi, color, thickness: int = 1) -> None:
    if not all(np.isfinite(v) for v in (cx, cy, w, h, phi)):
        return
    # LsqEllipse / analytic: width/height are semi-axes; phi in radians.
    axes = (max(1, int(round(abs(w)))), max(1, int(round(abs(h)))))
    angle_deg = float(np.degrees(phi)) % 180.0
    center = (int(round(cx)), int(round(cy)))
    cv2.ellipse(img, center, axes, angle_deg, 0, 360, color, thickness, lineType=cv2.LINE_AA)
    cv2.drawMarker(img, center, color, markerType=cv2.MARKER_CROSS, markerSize=6, thickness=1)


def _frame_path(frames_dir: Path, i: int) -> Path | None:
    for name in (f"frame_{i:04d}.png", f"frame_{i:05d}.png", f"{i:04d}.png"):
        p = frames_dir / name
        if p.is_file():
            return p
    return None


def write_overlay_video(scenario_dir: Path, out_mp4: Path, *, fps: int = 30) -> Path:
    """Encode pupil-only frames with analytic (green) + fitted (magenta) ellipses."""
    gt = pd.read_csv(scenario_dir / "ground_truth.csv")
    frames_dir = scenario_dir / "frames_pupil_only"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp4.parent / f".tmp_{out_mp4.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    n = len(gt)
    written = 0
    for i, row in enumerate(gt.itertuples(index=False)):
        src = _frame_path(frames_dir, int(row.frame) if hasattr(row, "frame") else i)
        if src is None:
            # Fall back to sequential index if frame column missing/misaligned.
            src = _frame_path(frames_dir, i)
        if src is None:
            continue
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            continue
        # Analytic GT ellipse (green).
        if hasattr(row, "center_x"):
            _draw_ellipse(
                img,
                row.center_x,
                row.center_y,
                row.width,
                row.height,
                row.phi if np.isfinite(getattr(row, "phi", np.nan)) else 0.0,
                (0, 200, 0),
                thickness=1,
            )
        # Rendered / fitted ellipse (magenta).
        if hasattr(row, "r_center_x"):
            _draw_ellipse(
                img,
                row.r_center_x,
                row.r_center_y,
                row.r_width,
                row.r_height,
                row.r_phi if np.isfinite(getattr(row, "r_phi", np.nan)) else 0.0,
                (255, 0, 255),
                thickness=1,
            )
        yaw = float(row.x_angle)
        pitch = float(row.y_angle)
        label = f"yaw={yaw:+.0f}  pitch={pitch:+.0f}  frame={i}"
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            "green=analytic  magenta=fitted",
            (8, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "green=analytic  magenta=fitted",
            (8, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(tmp_dir / f"ov_{written:05d}.png"), img)
        written += 1
        if (i + 1) % 1000 == 0:
            print(f"  overlays {i + 1}/{n}")

    if written == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FileNotFoundError(f"No frames for {scenario_dir}")

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(tmp_dir / "ov_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"wrote {out_mp4} ({written} frames)")
    return out_mp4


def _copy_heatmaps(pack: Path) -> None:
    for source in ("analytic", "rendered"):
        root = pack / "heatmaps" / source
        root.mkdir(parents=True, exist_ok=True)
        for side in SIDES:
            for pivot in PIVOTS:
                for dist in DISTANCES:
                    src = SRC_OUT / side / pivot / f"d{dist:g}mm" / f"eval_{source}"
                    if not src.is_dir():
                        continue
                    dst = root / side / pivot / f"d{dist:g}mm"
                    dst.mkdir(parents=True, exist_ok=True)
                    for name in (
                        "swirski_heatmap.png",
                        "swirski_heatmap_arrows.png",
                        "kerr_heatmap.png",
                        "kerr_heatmap_arrows.png",
                        "summary.csv",
                    ):
                        f = src / name
                        if f.is_file():
                            shutil.copy2(f, dst / name)
        cross = SRC_OUT / (
            "cross_scenario_median_error.png"
            if source == "analytic"
            else "cross_scenario_median_error_rendered.png"
        )
        if cross.is_file():
            shutil.copy2(cross, root / "cross_scenario_median_error.png")
        csv = SRC_OUT / (
            "cross_scenario_summary.csv"
            if source == "analytic"
            else "cross_scenario_summary_rendered.csv"
        )
        if csv.is_file():
            shutil.copy2(csv, root / "cross_scenario_summary.csv")


def _copy_blends(pack: Path) -> None:
    bdir = pack / "blender"
    bdir.mkdir(parents=True, exist_ok=True)
    ann = ANN / "pogona_eye_annotations.blend"
    if ann.is_file():
        shutil.copy2(ann, bdir / "pogona_eye_annotations.blend")
    scen_root = bdir / "scenarios"
    for side in SIDES:
        for pivot in PIVOTS:
            for dist in DISTANCES:
                src = SRC_OUT / side / pivot / f"d{dist:g}mm" / "scenario.blend"
                if not src.is_file():
                    continue
                dst = scen_root / side / pivot / f"d{dist:g}mm"
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst / "scenario.blend")
                for meta in ("scenario_render.json", "scenario_analytic.json", "scenario.json"):
                    m = SRC_OUT / side / pivot / f"d{dist:g}mm" / meta
                    if m.is_file():
                        shutil.copy2(m, dst / meta)


def _copy_geometry_and_code(pack: Path) -> None:
    gdir = pack / "geometry"
    gdir.mkdir(parents=True, exist_ok=True)
    for name in (
        "eye_geometry_right.json",
        "eye_geometry_left.json",
        "annotation_summary.json",
    ):
        src = ANN / name
        if src.is_file():
            shutil.copy2(src, gdir / name)

    cdir = pack / "code"
    cdir.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        src = CODE / name
        if src.is_file():
            shutil.copy2(src, cdir / name)
    tests = REPO / "tests" / "test_eye_simulation_projection.py"
    if tests.is_file():
        shutil.copy2(tests, cdir / "test_eye_simulation_projection.py")


def _copy_results(pack: Path) -> None:
    rdir = pack / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    report = SRC_OUT / "REPORT.md"
    if report.is_file():
        shutil.copy2(report, rdir / "REPORT.md")
    # Per-scenario ground-truth CSVs (compact verification tables).
    for side in SIDES:
        for pivot in PIVOTS:
            for dist in DISTANCES:
                src_dir = SRC_OUT / side / pivot / f"d{dist:g}mm"
                dst = rdir / "ground_truth" / side / pivot / f"d{dist:g}mm"
                dst.mkdir(parents=True, exist_ok=True)
                for name in ("ground_truth.csv", "ground_truth_analytic.csv"):
                    f = src_dir / name
                    if f.is_file():
                        shutil.copy2(f, dst / name)


def write_readme(pack: Path) -> None:
    report = (SRC_OUT / "REPORT.md").read_text(encoding="utf-8") if (SRC_OUT / "REPORT.md").is_file() else ""
    # Pull the result tables from the live report so the pack stays in sync.
    text = f"""# Physical eye simulation — verification pack

Self-contained export of the Pogona MRI-based eye simulation: Blender scenes,
ellipse-overlay videos, Kerr / Swirski heatmaps, geometry JSON, and the
scripts that produced them.

## Folder layout

```
physical_eye_simulation/
  README.md                 ← this file
  blender/
    pogona_eye_annotations.blend   # landmark annotation (manual corrections)
    scenarios/{{side}}/{{pivot}}/d{{dist}}mm/scenario.blend
  videos/
    {{side}}_{{pivot}}_d{{dist}}mm.mp4   # pupil-only EEVEE + ellipse overlays
  heatmaps/
    analytic/…              # exact pinhole ellipses (1° grid)
    rendered/…              # EEVEE + LsqEllipse (2° grid)
  geometry/                 # eye_geometry_{{left,right}}.json
  results/                  # REPORT.md + per-scenario ground-truth CSVs
  code/                     # pipeline scripts used for this pack
```

Video legend: **green** = analytic ground-truth ellipse, **magenta** = ellipse
fitted from the rendered frame. Text shows yaw / pitch for that frame.

---

## 1. Simulation and ground-truth creation

### Anatomy and landmarks

MRI eye surfaces (ITK-SNAP STLs in **millimetres**) are the geometry source.
There is no iris/pupil in the MRI, so landmarks are placed in Blender
(`pogona_eye_annotations.blend`):

| Landmark | Role |
|----------|------|
| `fovea_pit` | Retinal pit; with lens centre defines the optical axis |
| `lens_centre` | Lens centre; also pivot (c) |
| `pupil_disc` | Flat circular pupil (plane, centre, radius) |
| `eye_centre` | Pivot (a), volume centre |
| `sclera_sphere_centre` | Pivot (b), sphere fit to outer sclera |

The optical axis is **fovea → lens centre** (recomputed by the reader; the
axis line in the blend is a visual aid only). Scripts:
`code/mesh_tools.py` (automatic guesses) → manual edit →
`code/read_annotations.py` → `geometry/eye_geometry_*.json`.

### Camera model

Paper camera: **3.7 mm** lens on OV5647, sensor width 2592 × 1.4 µm =
3.6288 mm, **640×480**, horizontal fit → **f ≈ 652.6 px**, principal point
at the image centre. No lens shift, no distortion, refraction off.

Rest pose: optical axis aimed at the camera; pupil plane at distance
**D ∈ {{10, 13, 16}} mm**. Yaw then pitch over ±60°, same convention as the
lab dataset (`yaw_pitch_to_normals`).

Pivots tested: eye centre, sclera-sphere centre, lens centre (each snapped
onto the optical axis so the pupil stays centred for a clean Swirski
baseline). Matrix: **2 eyes × 3 pivots × 3 distances = 18 scenarios**.

### Two ground-truth tracks

1. **Analytic** (`code/analytic_projection.py`) — exact pinhole image of the
   circular pupil for every yaw/pitch on a **1°** grid (14 641 frames).
   Columns `center_x/y`, `width`, `height`, `phi` plus true gaze normals.
2. **Rendered** (`code/blender_build_scenario.py` +
   `blender_render_pupil_only.py` + `render_and_fit.py`) — EEVEE frames of
   the black pupil disc (MRI mesh hidden for scoring), then contour
   `LsqEllipse` fit → `r_*` columns on a **2°** grid (3 721 frames).

Scenario Blender files live under `blender/scenarios/`. Videos under
`videos/` are those rendered frames with both ellipses drawn for manual
checks.

---

## 2. Analytics → heatmaps

`code/evaluate_scenarios.py` scores each scenario twice (analytic /
rendered):

- **Swirski (conicoid):** `fit_eye_and_gaze` at the true f = 652.6 px,
  image-centre principal point.
- **Kerr:** `BlockSync.kerr` with the rest-pose pupil centre as reference.
- **Error:** 3D angle between estimated and true gaze normals
  (`angle_between_normals_deg`).

Per scenario, turbo heatmaps are written with and without quiver arrows
(yaw/pitch axes). Cross-scenario figures compare median error by
pivot × distance × eye.

Heatmap locations:

- `heatmaps/analytic/{{side}}/{{pivot}}/d{{dist}}mm/`
- `heatmaps/rendered/{{side}}/{{pivot}}/d{{dist}}mm/`
- `heatmaps/{{source}}/cross_scenario_median_error.png`

---

## 3. Results summary

{report}

---

## How to spot-check

1. Open a video in `videos/` and scrub; green and magenta ellipses should
   nearly coincide near rest and stay close across the grid.
2. Open the matching heatmaps under `heatmaps/rendered/` (and compare to
   `analytic/` — analytic Swirski should be ~0° everywhere).
3. Open `blender/pogona_eye_annotations.blend` to inspect landmarks on the
   MRI meshes; open a `scenarios/.../scenario.blend` to inspect camera /
   pupil / pivot keyframes.
4. CSV ground truth: `results/ground_truth/.../ground_truth.csv`.

## Reproducing (from the PETS repo)

```bash
# After editing annotations:
Blender -b development/conicoid/eye_simulation/annotations/pogona_eye_annotations.blend \\
  --python development/conicoid/eye_simulation/read_annotations.py
PYTHONPATH=.:src python -c "from development.conicoid.eye_simulation.analytic_projection import run_all_analytic; run_all_analytic(step_deg=1)"
PYTHONPATH=.:src python -m development.conicoid.eye_simulation.evaluate_scenarios --source analytic
bash development/conicoid/eye_simulation/run_render_all.sh
PYTHONPATH=.:src python -m development.conicoid.eye_simulation.write_report
PYTHONPATH=.:src python -m development.conicoid.eye_simulation.export_physical_eye_pack
```
"""
    (pack / "README.md").write_text(text, encoding="utf-8")
    print(f"wrote {pack / 'README.md'}")


def main() -> int:
    if PACK.exists():
        # Keep regeneration idempotent but do not delete videos mid-write clumsily:
        # remove only managed subdirs we recreate.
        for sub in ("blender", "heatmaps", "geometry", "results", "code"):
            p = PACK / sub
            if p.exists():
                shutil.rmtree(p)
    PACK.mkdir(parents=True, exist_ok=True)
    (PACK / "videos").mkdir(parents=True, exist_ok=True)

    print("Copying Blender / geometry / code / heatmaps / results …")
    _copy_blends(PACK)
    _copy_geometry_and_code(PACK)
    _copy_heatmaps(PACK)
    _copy_results(PACK)

    print("Building overlay videos …")
    for side in SIDES:
        for pivot in PIVOTS:
            for dist in DISTANCES:
                scen = SRC_OUT / side / pivot / f"d{dist:g}mm"
                out = PACK / "videos" / f"{side}_{pivot}_d{dist:g}mm.mp4"
                if not (scen / "ground_truth.csv").is_file():
                    print(f"skip missing GT {scen}")
                    continue
                if not (scen / "frames_pupil_only").is_dir():
                    print(f"skip missing frames {scen}")
                    continue
                write_overlay_video(scen, out, fps=30)

    write_readme(PACK)
    print(f"Pack ready: {PACK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
