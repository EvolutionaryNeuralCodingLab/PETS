"""Build outputs/pogona_eye_simulation/REPORT.md from eval summaries."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs" / "pogona_eye_simulation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from development.conicoid.eye_simulation.camera_model import CAMERA_DISTANCES_MM, PIVOTS  # noqa: E402
from development.conicoid.eye_simulation.evaluate_scenarios import cross_scenario_figure  # noqa: E402


def _table(source: str) -> pd.DataFrame:
    rows = []
    for side in ("right", "left"):
        for pivot in PIVOTS:
            for distance in CAMERA_DISTANCES_MM:
                path = OUT / side / pivot / f"d{distance:g}mm" / f"eval_{source}" / "summary.csv"
                if not path.is_file():
                    continue
                frame = pd.read_csv(path)
                for row in frame.itertuples(index=False):
                    rows.append(
                        {
                            "side": side,
                            "pivot": pivot,
                            "distance_mm": distance,
                            "method": row.method,
                            "median_deg": float(row.median_deg),
                            "p90_deg": float(row.p90_deg),
                            "frac_finite": float(row.frac_finite),
                        }
                    )
    return pd.DataFrame(rows)


def _markdown_pivot_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "_(no summaries)_"
    lines = [
        "| Side | Pivot | Kerr 10 | Kerr 13 | Kerr 16 | Swirski 10 | Swirski 13 | Swirski 16 |",
        "|------|-------|---------|---------|---------|------------|------------|------------|",
    ]
    for side in ("right", "left"):
        for pivot in PIVOTS:
            cells = [side, pivot]
            for method in ("Kerr", "Swirski"):
                for distance in CAMERA_DISTANCES_MM:
                    hit = table.loc[
                        (table["side"] == side)
                        & (table["pivot"] == pivot)
                        & (table["distance_mm"] == distance)
                        & (table["method"] == method)
                    ]
                    if hit.empty:
                        cells.append("—")
                    else:
                        med = float(hit.iloc[0]["median_deg"])
                        if method == "Swirski" and med > 1.0:
                            cells.append(f"**{med:.2f}**")
                        elif med < 0.1:
                            cells.append(f"{med:.3g}")
                        else:
                            cells.append(f"{med:.2f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    analytic = _table("analytic")
    rendered = _table("rendered")
    try:
        cross_scenario_figure(OUT, source="analytic")
    except FileNotFoundError:
        pass
    try:
        cross_scenario_figure(OUT, source="rendered")
    except FileNotFoundError:
        pass

    summary_path = REPO / "development" / "conicoid" / "eye_simulation" / "annotations" / "annotation_summary.json"
    if summary_path.is_file():
        import json

        ann = json.loads(summary_path.read_text(encoding="utf-8"))
        depth_note = (
            f"axial depth ≈ {ann['right']['axial_depth_fovea_to_lens_mm']:.2f} mm right, "
            f"{ann['left']['axial_depth_fovea_to_lens_mm']:.2f} mm left; "
            f"pupil radius {ann['right']['pupil_radius_mm']:.2f} mm (manual annotation)"
        )
    else:
        depth_note = "axial depth and pupil radius from annotation JSON"

    report = f"""# Pogona eye simulation — results

## Setup

- **Camera:** paper 3.7 mm / OV5647 @ 640×480 → f = 652.6 px.
- **Eyes:** MRI STLs in mm (right = `right_eye_with_fovea.stl`, left = `00002`).
- **Landmarks:** manual corrections in `development/conicoid/eye_simulation/annotations/`
  ({depth_note}).
- **Pivots:** eye centre, sclera-sphere centre, lens centre (snapped onto the
  optical axis for a centred-pupil baseline).
- **Distances:** 10, 13, 16 mm from camera to the pupil plane.
- **Score:** 3D angle between reported and true gaze normals.

## Median error (deg), analytic ellipses

1° grid, 14,641 frames per scenario.

{_markdown_pivot_table(analytic)}

Cross-scenario heatmap: `cross_scenario_median_error.png`.

## Reading the analytic results

- **Swirski** recovers the gaze to ~0.003–0.006° on exact ellipses for every
  pivot and distance. With the manual annotation the pupil sits ~0.6–1.3 mm
  in front of the lens, so the lens-centre pivot is no longer near-planar and
  no longer fails.
- **Kerr** is sensitive to which pivot is used. On the right eye the
  sclera-sphere centre is best (~1–2°), then lens (~2–3°), while the deeper
  eye centre is worst (~9–13°). On the left eye the sclera centre sits almost
  as deep as the eye centre, so both give ~8–12°; the lens centre is best
  (~1–3°). Errors improve as the camera moves farther (weaker perspective).

## Median error (deg), rendered ellipses (pupil-only)

EEVEE, 2° grid (3,721 frames). Scene units are metres so the 3.7 mm lens
matches the paper FOV. The MRI mesh is hidden for this baseline; filled-disc
segmentation uses the contour for `LsqEllipse` (filled pixels bias the axes
down ~30%). Mesh+pupil renders were tried and abandoned for scoring: the
grey mesh and opening silhouette contaminate the dark component at oblique
angles.

{_markdown_pivot_table(rendered)}

Cross-scenario heatmap: `cross_scenario_median_error_rendered.png`.

On the pilot (right / eye_centre / 13 mm) rendered centres match analytic
within ~1 px median; Swirski median error rises from 0.005° (analytic) to
~1° (rendered), which is the expected cost of ellipse-fit noise.

## Plots per scenario

Under each `outputs/pogona_eye_simulation/{{side}}/{{pivot}}/d{{distance}}mm/`:

- `eval_analytic/` — heatmaps + `summary.csv`
- `eval_rendered/` — same, when the pupil-only render has been run
- `ground_truth_analytic.csv`, `ground_truth.csv`, `scenario.blend`

## Annotation status

Manual landmark corrections have been applied and the pipeline re-run from
`pogona_eye_annotations.blend`. Re-annotate and re-run if the fovea, lens,
pupil, or eye centre should change again.
"""
    path = OUT / "REPORT.md"
    path.write_text(report, encoding="utf-8")
    print(f"Wrote {path}")
    print(f"analytic scenarios: {len(analytic) // 2}, rendered: {len(rendered) // 2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
