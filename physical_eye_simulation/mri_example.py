"""One well-rendered MRI-eye example: both eyes, one pivot, one camera distance.

Builds the scene from the Pogona MRI mesh and landmarks, renders lossless
analysis videos (pupil only, and with the MRI eye), fits the pupil ellipse in
every frame, scores Kerr and Swirski against the known gaze, and writes:

    <out>/
      README.md                      what was run and how to read it (with this run's numbers)
      heatmaps_plate.{png,pdf}       5 rows x 2 eyes of 3D gaze-error maps
      summary.csv                    one row per eye x source x method
      videos/<side>_showcase.mp4     shaded MRI eye on a smooth gaze path (display only)
      videos/<side>_overlay_fit.mp4  analysis frames, true (green) vs fitted (magenta) pupil
      <side>/<pivot>/d<D>mm/         scene, lossless videos, per-frame tables, per-method heatmaps

Needs Blender and the local decimated MRI meshes (not in git)::

    PYTHONPATH=.:src python -m physical_eye_simulation.mri_example
    PYTHONPATH=.:src python -m physical_eye_simulation.mri_example --step-deg 5   # quick check
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from physical_eye_simulation.analytic_projection import run_scenario  # noqa: E402
from physical_eye_simulation.evaluate import evaluate_scenario_dir  # noqa: E402
from physical_eye_simulation.local_paths import MESH_CACHE  # noqa: E402
from physical_eye_simulation.render_and_fit import fit_scenario  # noqa: E402

PACKAGE = Path(__file__).resolve().parent
SIDES = ("right", "left")
CONDITIONS = ("pupil_only", "mesh")
PLATE_ROWS = (
    ("eval_analytic", "swirski", "Exact ellipses · Swirski"),
    ("eval_analytic", "kerr", "Exact ellipses · Kerr"),
    ("eval_rendered_pupil_only", "swirski", "Rendered pupil only · Swirski"),
    ("eval_rendered_mesh", "swirski", "Rendered MRI eye · Swirski"),
    ("eval_rendered_mesh", "kerr", "Rendered MRI eye · Kerr"),
)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pivot", default="sclera_sphere_centre",
                   choices=("eye_centre", "sclera_sphere_centre", "lens_centre"))
    p.add_argument("--distance-mm", type=float, default=13.0)
    p.add_argument("--step-deg", type=float, default=1.0)
    p.add_argument("--sides", nargs="+", choices=SIDES, default=list(SIDES))
    p.add_argument("--out", type=Path, default=Path("outputs/physical_eye_simulation_runs/mri_example"))
    p.add_argument("--cache-dir", type=Path, default=MESH_CACHE)
    p.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    p.add_argument("--showcase-frames", type=int, default=360)
    p.add_argument("--overlay-step-deg", type=int, default=5)
    p.add_argument("--skip-render", action="store_true",
                   help="reuse existing scenes/videos; only fit, score and report")
    return p.parse_args(argv)


def _blender(args, *cmd: str) -> None:
    subprocess.run([args.blender, "-b", *cmd], check=True, stdout=subprocess.DEVNULL)


def _scenario_dir(out: Path, side: str, pivot: str, distance: float) -> Path:
    return out / side / pivot / f"d{distance:g}mm"


def render_side(args, out: Path, side: str) -> Path:
    scen = _scenario_dir(out, side, args.pivot, args.distance_mm)
    _blender(args, "--python", str(PACKAGE / "blender_build_scenario.py"), "--",
             "--side", side, "--pivot", args.pivot, "--distance", str(args.distance_mm),
             "--step", str(args.step_deg), "--out-root", str(out), "--cache-dir", str(args.cache_dir))
    shutil.rmtree(scen / "frames", ignore_errors=True)  # empty PNG folder the builder makes
    blend = str(scen / "scenario.blend")
    for cond in CONDITIONS:
        extra = ["--show-mesh"] if cond == "mesh" else []
        _blender(args, blend, "--python", str(PACKAGE / "blender_render_frames.py"), "--",
                 "--out-subdir", f"frames_{cond}", *extra)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    _blender(args, blend, "--python", str(PACKAGE / "blender_render_showcase.py"), "--",
             "--frames", str(args.showcase_frames),
             "--out", str((out / "videos" / f"{side}_showcase.mp4").resolve()))
    return scen


def fit_and_score(args, scen: Path, side: str) -> None:
    run_scenario(side, args.pivot, args.distance_mm, step_deg=args.step_deg, out_dir=scen)
    evaluate_scenario_dir(scen, source="analytic")
    for cond in CONDITIONS:
        fit_scenario(scen, frames_subdir=f"frames_{cond}", out_csv_name="ground_truth.csv",
                     eval_tag=f"rendered_{cond}", subpixel=True)
        evaluate_scenario_dir(scen, source="rendered")
        shutil.rmtree(scen / f"eval_rendered_{cond}", ignore_errors=True)
        (scen / "eval_rendered").rename(scen / f"eval_rendered_{cond}")
        (scen / "ground_truth.csv").replace(scen / f"ground_truth_{cond}.csv")


def _draw_ellipse(img, cx, cy, w, h, phi, color) -> None:
    if not all(np.isfinite(v) for v in (cx, cy, w, h)):
        return
    ang = float(np.degrees(phi if np.isfinite(phi) else 0.0)) % 180.0
    # Fits use continuous coordinates (pixel i spans [i, i+1)); cv2 draws at indices.
    cv2.ellipse(img, (int(round(cx - 0.5)), int(round(cy - 0.5))),
                (max(int(round(abs(w))), 1), max(int(round(abs(h))), 1)),
                ang, 0, 360, color, 1, cv2.LINE_AA)


def overlay_video(scen: Path, out_mp4: Path, step: int) -> int:
    """Snake path through the grid at ``step``-degree spacing, read from the lossless video."""
    gt = pd.read_csv(scen / "ground_truth_mesh.csv")
    yi, pi = gt.x_angle.round().astype(int), gt.y_angle.round().astype(int)
    keep = gt[(yi % step == 0) & (pi % step == 0)].copy()
    keep["yi"], keep["pi"] = yi[keep.index], pi[keep.index]
    order = []
    for k, pitch in enumerate(sorted(keep.pi.unique())):
        order.append(keep[keep.pi == pitch].sort_values("yi", ascending=(k % 2 == 0)))
    keep = pd.concat(order)
    position = {int(f): n for n, f in enumerate(keep.frame.astype(int))}
    rows = {int(r.frame): r for r in keep.itertuples(index=False)}

    tmp = out_mp4.parent / f".tmp_{out_mp4.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    cap = cv2.VideoCapture(str(scen / "frames_mesh.mkv"))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i in position:
            r = rows[i]
            _draw_ellipse(img, r.center_x, r.center_y, r.width, r.height, r.phi, (0, 200, 0))
            _draw_ellipse(img, r.r_center_x, r.r_center_y, r.r_width, r.r_height, r.r_phi, (255, 0, 255))
            labels = (f"yaw {r.x_angle:+.0f}  pitch {r.y_angle:+.0f}",
                      "green = true pupil   magenta = fitted")
            for y, text in zip((20, 40), labels):
                for col, th in (((20, 20, 20), 2), ((245, 245, 245), 1)):
                    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, th, cv2.LINE_AA)
            cv2.imwrite(str(tmp / f"o_{position[i]:05d}.png"), img)
        i += 1
    cap.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "20",
                    "-i", str(tmp / "o_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", str(out_mp4)], check=True)
    shutil.rmtree(tmp)
    return len(position)


def plate(out: Path, args) -> Path:
    fig, axes = plt.subplots(len(PLATE_ROWS), len(args.sides), figsize=(5.25 * len(args.sides), 17.5),
                             dpi=150, squeeze=False)
    for r, (ev, method, label) in enumerate(PLATE_ROWS):
        for c, side in enumerate(args.sides):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            path = _scenario_dir(out, side, args.pivot, args.distance_mm) / ev / f"{method}_heatmap_arrows.png"
            if path.is_file():
                ax.imshow(np.asarray(Image.open(path)))
            if r == 0:
                ax.set_title(f"{side} eye", fontsize=11)
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle(f"Pogona MRI eye · pivot {args.pivot.replace('_', ' ')} · camera {args.distance_mm:g} mm · "
                 f"{args.step_deg:g}° grid · sub-pixel pupil fit", fontsize=12, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    png = out / "heatmaps_plate.png"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return png


def collect_summary(out: Path, args) -> pd.DataFrame:
    rows = []
    for side in args.sides:
        scen = _scenario_dir(out, side, args.pivot, args.distance_mm)
        for ev, source in (("eval_analytic", "exact ellipses"),
                           ("eval_rendered_pupil_only", "rendered pupil only"),
                           ("eval_rendered_mesh", "rendered MRI eye")):
            s = pd.read_csv(scen / ev / "summary.csv")
            for r in s.itertuples(index=False):
                rows.append({"side": side, "source": source, "method": r.method,
                             "median_within_30_deg": r.median_within_30, "median_deg": r.median_deg,
                             "p90_deg": r.p90_deg, "frames_kept": r.frac_finite})
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    return df


def _rng(df, source, method, col, fmt):
    v = df[(df.source == source) & (df.method == method)][col]
    lo, hi = v.min(), v.max()
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f"{a}–{b}"


def write_readme(out: Path, args, df: pd.DataFrame) -> Path:
    def cell(source, method, col, fmt="{:.2f}°"):
        return _rng(df, source, method, col, fmt)

    table = "\n".join(
        f"| {method} | {source} | {cell(source, method, 'median_within_30_deg')} | "
        f"{cell(source, method, 'median_deg')} | {cell(source, method, 'p90_deg')} | "
        f"{cell(source, method, 'frames_kept', '{:.1%}')} |"
        for source in ("exact ellipses", "rendered pupil only", "rendered MRI eye")
        for method in ("Swirski", "Kerr")
    )
    span = 60
    sides = " and ".join(args.sides)
    text = f"""# Pogona MRI-eye simulation: Kerr vs Swirski

Run {date.today().isoformat()} with `python -m physical_eye_simulation.mri_example`
(pivot **{args.pivot.replace('_', ' ')}**, camera **{args.distance_mm:g} mm** from the pupil,
**{args.step_deg:g}°** grid over ±{span}° yaw × ±{span}° pitch, {sides} eye).

## What was simulated

1. **The eye.** The real Pogona eye from MRI (one mesh per eye), with landmarks placed by hand:
   the fovea, the lens centre (the optical axis runs fovea → lens), the pupil disc (r = 1.5 mm),
   and a sphere fitted to the outer sclera. The eye rotates about the chosen pivot.
2. **The camera.** The PETS camera: 3.7 mm lens on an OV5647 sensor at 640×480 (f ≈ 652.6 px),
   looking straight at the resting pupil.
3. **Ground truth.** For every yaw/pitch on the grid the true gaze direction is known exactly.
4. **Three ways to get the pupil ellipse in each frame:**
   - *exact ellipses*: the pupil circle projected mathematically (no image at all). This isolates
     the gaze method itself;
   - *rendered pupil only*: Blender renders the black pupil disc, and the ellipse is fitted to the
     image with a sub-pixel edge. This adds the cost of imaging and fitting;
   - *rendered MRI eye*: the same, with the MRI eye rendered around the pupil, so the eye's own
     rim can hide part of the pupil.
5. **Two ways to turn ellipses into gaze:** **Kerr** (the nested-angle method used in the PLOS
   paper) and **Swirski** (the conicoid / pupil-on-sphere fit across all frames).
6. **The score** for every frame is the **3D angle between the true and the recovered gaze
   direction**, in degrees. Angle pairs are never subtracted.

## Results

| method | ellipses | median within ±30° | median over ±{span}° | 90th percentile | frames kept |
|---|---|---|---|---|---|
{table}

Ranges are across the two eyes. Per-eye numbers are in `summary.csv`.
±30° is about the range the animals use (eye span ≈ 35° along the main axis in the paper).

## How to read the heatmaps (`heatmaps_plate.png`)

- Each map is one eye × one row. The x-axis is the commanded yaw and the y-axis the commanded
  pitch, both in degrees from rest. **Colour is the 3D gaze error** (each map has its own scale,
  so read the colour bar).
- **Arrows** point from the true direction to the recovered one (a yaw/pitch chart of the error).
  Their length is magnified when errors are tiny (the title says by how much).
  The colour, not the arrow, is the error.
- **Grey cells** are frames where a method gave no answer (the fit failed or the ellipse was
  degenerate). They count against "frames kept".
- **Kerr's maps** show a radial pattern: Kerr is right at rest and its error grows with
  eccentricity, because its nested-angle chart and its single length scale do not invert the
  perspective projection of a rotating pupil.
- **Swirski's maps** stay near zero on exact ellipses (any error is numerical). On rendered
  images the error comes from fitting a few-hundred-pixel ellipse to pixels, and grows towards the
  edges where the pupil is seen very obliquely.
- **The small blank disc at the centre of the rendered Swirski maps** (within ~±7°): there the pupil
  image is nearly a circle, so its tilt direction is undefined and those frames are dropped. This
  is a known property of the conicoid method, not a rendering fault.
- **Pupil only vs MRI eye:** the difference between rows 3 and 4 is what the eye's own anatomy
  costs. The MRI eye has no eyelids, so occlusion by the lids in real video is **not** modelled here.

## Videos (`videos/`)

- `<side>_showcase.mp4`: the MRI eye, shaded and lit by two IR "LEDs" beside the camera, moving on a
  smooth gaze path. For looking at only; nothing is scored from it.
- `<side>_overlay_fit.mp4`: the analysis frames (MRI eye condition) along a snake path through the
  grid every {args.overlay_step_deg}°, with the true pupil ellipse (green) and the fitted one
  (magenta). Where the two separate, the fit is wrong.

## Files per eye (`<side>/{args.pivot}/d{args.distance_mm:g}mm/`)

| file | content |
|---|---|
| `scenario.blend` | the rendered scene (open it in Blender to inspect the geometry) |
| `frames_pupil_only.mkv`, `frames_mesh.mkv` | lossless (FFV1) analysis videos, one frame per grid point, in grid order |
| `ground_truth_analytic.csv` | per frame: commanded yaw/pitch, true gaze, exact ellipse |
| `ground_truth_<condition>.csv` | the same plus the ellipse fitted to the rendered frame (`r_*` columns) |
| `eval_*/summary.csv`, `eval_*/<method>_errors.csv` | scores per method; per-frame errors |
| `eval_*/<method>_heatmap[_arrows].png` | the individual maps that make up the plate |

Regenerate everything with `python -m physical_eye_simulation.mri_example`. To re-fit and re-score
without rendering again, add `--skip-render`.
"""
    path = out / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None) -> int:
    args = _parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(exist_ok=True)
    for side in args.sides:
        print(f"== {side} eye")
        scen = _scenario_dir(out, side, args.pivot, args.distance_mm)
        if not args.skip_render:
            render_side(args, out, side)
        fit_and_score(args, scen, side)
        n = overlay_video(scen, out / "videos" / f"{side}_overlay_fit.mp4", args.overlay_step_deg)
        print(f"   overlay video: {n} frames")
    df = collect_summary(out, args)
    print(f"plate: {plate(out, args)}")
    print(f"readme: {write_readme(out, args, df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
