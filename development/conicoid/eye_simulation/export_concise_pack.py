"""Assemble ``eye_simulation_concise`` verification pack + heatmap comparison PDF."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "outputs" / "eye_simulation_concise"
ANN = REPO / "development" / "conicoid" / "eye_simulation" / "annotations"
CODE = REPO / "development" / "conicoid" / "eye_simulation"
PACK = REPO / "eye_simulation_concise"

SIDES = ("right", "left")
PIVOT = "sclera_sphere_centre"
DIST = 16


def _draw_ellipse(img, cx, cy, w, h, phi, color, thickness=1):
    if not all(np.isfinite(v) for v in (cx, cy, w, h, phi)):
        return
    axes = (max(1, int(round(abs(w)))), max(1, int(round(abs(h)))))
    angle_deg = float(np.degrees(phi)) % 180.0
    center = (int(round(cx)), int(round(cy)))
    cv2.ellipse(img, center, axes, angle_deg, 0, 360, color, thickness, lineType=cv2.LINE_AA)
    cv2.drawMarker(img, center, color, markerType=cv2.MARKER_CROSS, markerSize=6, thickness=1)


def _frame_path(frames_dir: Path, i: int) -> Path | None:
    for name in (f"frame_{i:04d}.png", f"frame_{i:05d}.png"):
        p = frames_dir / name
        if p.is_file():
            return p
    return None


def write_overlay_video(scenario_dir: Path, out_mp4: Path, *, fps: int = 30) -> Path:
    gt = pd.read_csv(scenario_dir / "ground_truth.csv")
    frames_dir = scenario_dir / "frames_mesh"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp4.parent / f".tmp_{out_mp4.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    written = 0
    n = len(gt)
    for i, row in enumerate(gt.itertuples(index=False)):
        idx = int(row.frame) if hasattr(row, "frame") else i
        src = _frame_path(frames_dir, idx) or _frame_path(frames_dir, i)
        if src is None:
            continue
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if hasattr(row, "center_x"):
            _draw_ellipse(img, row.center_x, row.center_y, row.width, row.height,
                          row.phi if np.isfinite(getattr(row, "phi", np.nan)) else 0.0,
                          (0, 200, 0), 1)
        if hasattr(row, "r_center_x"):
            _draw_ellipse(img, row.r_center_x, row.r_center_y, row.r_width, row.r_height,
                          row.r_phi if np.isfinite(getattr(row, "r_phi", np.nan)) else 0.0,
                          (255, 0, 255), 1)
        vis = float(getattr(row, "r_visible_frac", float("nan")))
        label = f"yaw={float(row.x_angle):+.0f}  pitch={float(row.y_angle):+.0f}  vis={vis:.3f}"
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(img, "green=analytic  magenta=fitted  mesh+pupil", (8, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "green=analytic  magenta=fitted  mesh+pupil", (8, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.imwrite(str(tmp_dir / f"ov_{written:05d}.png"), img)
        written += 1
        if (i + 1) % 2000 == 0:
            print(f"  overlays {i + 1}/{n}")

    if written == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FileNotFoundError(f"No frames in {frames_dir}")

    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(tmp_dir / "ov_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"wrote {out_mp4} ({written} frames)")
    return out_mp4


def heatmap_comparison_figure(pack: Path) -> Path:
    """Grid PDF/PNG of Kerr & Swirski heatmaps (analytic + rendered × both eyes)."""
    # Rows: analytic Swirski, analytic Kerr, rendered Swirski, rendered Kerr
    # Cols: right, left
    specs = [
        ("analytic", "swirski_heatmap_arrows.png", "Analytic · Swirski"),
        ("analytic", "kerr_heatmap_arrows.png", "Analytic · Kerr"),
        ("rendered", "swirski_heatmap_arrows.png", "Rendered (mesh) · Swirski"),
        ("rendered", "kerr_heatmap_arrows.png", "Rendered (mesh) · Kerr"),
    ]
    fig, axes = plt.subplots(len(specs), len(SIDES), figsize=(10.5, 14.0), dpi=150)
    for r, (source, fname, title) in enumerate(specs):
        for c, side in enumerate(SIDES):
            ax = axes[r, c]
            path = (
                SRC / side / PIVOT / f"d{DIST:g}mm" / f"eval_{source}" / fname
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if path.is_file():
                ax.imshow(np.asarray(Image.open(path)))
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            if r == 0:
                ax.set_title(f"{side} eye", fontsize=11)
            if c == 0:
                ax.set_ylabel(title, fontsize=9)
    fig.suptitle(
        f"Concise run · {PIVOT} · d={DIST} mm · 1° grid · mesh+pupil render",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_dir = pack / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "heatmap_comparison_grid.png"
    pdf = out_dir / "heatmap_comparison_grid.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png} and {pdf}")
    return pdf


def write_readme(pack: Path, notes: dict) -> None:
    rows = []
    for side in SIDES:
        for source in ("analytic", "rendered"):
            s = SRC / side / PIVOT / f"d{DIST:g}mm" / f"eval_{source}" / "summary.csv"
            if not s.is_file():
                continue
            df = pd.read_csv(s)
            for row in df.itertuples(index=False):
                rows.append(
                    {
                        "side": side,
                        "source": source,
                        "method": row.method,
                        "median_deg": row.median_deg,
                        "p90_deg": row.p90_deg,
                        "frac_finite": row.frac_finite,
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        table_md = "_(no summaries)_"
    else:
        lines = [
            "| side | source | method | median_deg | p90_deg | frac_finite |",
            "|------|--------|--------|------------|---------|-------------|",
        ]
        for row in table.itertuples(index=False):
            lines.append(
                f"| {row.side} | {row.source} | {row.method} | "
                f"{row.median_deg:.3g} | {row.p90_deg:.3g} | {row.frac_finite:.3f} |"
            )
        table_md = "\n".join(lines)

    text = f"""# Eye simulation — concise pack

Focused verification run (not the full 18-scenario matrix).

## Scope

| Setting | Value |
|---------|-------|
| Eyes | right, left |
| Pivot | `{PIVOT}` |
| Camera distance | **{DIST} mm** (farthest) |
| Angle grid | **1°** (±60° → 14 641 frames / eye) |
| Render | **mesh + pupil** (occlusion visible) |
| Camera | paper 3.7 mm / OV5647 @ 640×480, f ≈ 652.6 px |

## Folder layout

```
eye_simulation_concise/
  README.md
  blender/                  # annotation + scenario.blend per eye
  videos/                   # mesh+pupil MP4 with ellipse overlays
  heatmaps/                 # per-eye Kerr/Swirski + comparison grid PDF
  geometry/                 # eye_geometry JSON
  results/                  # summaries + ground-truth CSVs
  code/                     # scripts used for this pack
```

Video legend: **green** = analytic ellipse, **magenta** = fitted from the
rendered mesh+pupil frame. `vis=` is the fitted pupil area fraction.

## What this run tests

1. **Analytic GT** — exact pinhole pupil ellipse (no occlusion).
2. **Rendered mesh+pupil** — EEVEE with MRI sclera visible; pupil may be
   partially hidden at oblique angles; ellipse fit uses a dark threshold
   against the mid-grey mesh.
3. **Kerr / Swirski** scoring on both tracks → heatmaps and the comparison
   grid (`heatmaps/heatmap_comparison_grid.pdf`).

## Results (median gaze error, deg)

{table_md}

## Status notes

- **Worked:** {notes.get('worked', '—')}
- **Needs attention:** {notes.get('needs_attention', '—')}

## Reproduce

```bash
bash development/conicoid/eye_simulation/run_concise.sh
PYTHONPATH=.:src python -m development.conicoid.eye_simulation.export_concise_pack
```
"""
    (pack / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    if PACK.exists():
        for sub in ("blender", "heatmaps", "geometry", "results", "code", "videos"):
            p = PACK / sub
            if p.exists():
                shutil.rmtree(p)
    PACK.mkdir(parents=True, exist_ok=True)

    # Geometry + annotation blend
    gdir = PACK / "geometry"
    gdir.mkdir(parents=True)
    for name in ("eye_geometry_right.json", "eye_geometry_left.json", "annotation_summary.json"):
        src = ANN / name
        if src.is_file():
            shutil.copy2(src, gdir / name)
    bdir = PACK / "blender"
    bdir.mkdir(parents=True)
    ann = ANN / "pogona_eye_annotations.blend"
    if ann.is_file():
        shutil.copy2(ann, bdir / "pogona_eye_annotations.blend")

    # Per-eye assets
    for side in SIDES:
        scen = SRC / side / PIVOT / f"d{DIST:g}mm"
        dst_b = bdir / side
        dst_b.mkdir(parents=True, exist_ok=True)
        for name in ("scenario.blend", "scenario_render.json", "scenario_analytic.json", "scenario.json"):
            f = scen / name
            if f.is_file():
                shutil.copy2(f, dst_b / name)
        for source in ("analytic", "rendered"):
            src_h = scen / f"eval_{source}"
            dst_h = PACK / "heatmaps" / source / side
            dst_h.mkdir(parents=True, exist_ok=True)
            if src_h.is_dir():
                for name in (
                    "swirski_heatmap.png",
                    "swirski_heatmap_arrows.png",
                    "kerr_heatmap.png",
                    "kerr_heatmap_arrows.png",
                    "summary.csv",
                ):
                    f = src_h / name
                    if f.is_file():
                        shutil.copy2(f, dst_h / name)
        dst_r = PACK / "results" / side
        dst_r.mkdir(parents=True, exist_ok=True)
        for name in ("ground_truth.csv", "ground_truth_analytic.csv"):
            f = scen / name
            if f.is_file():
                shutil.copy2(f, dst_r / name)

    # Code snapshot
    cdir = PACK / "code"
    cdir.mkdir(parents=True)
    for name in (
        "analytic_projection.py",
        "blender_build_scenario.py",
        "blender_render_frames.py",
        "render_and_fit.py",
        "evaluate_scenarios.py",
        "run_concise.sh",
        "export_concise_pack.py",
        "camera_model.py",
        "read_annotations.py",
    ):
        f = CODE / name
        if f.is_file():
            shutil.copy2(f, cdir / name)

    # Videos
    print("Building overlay videos …")
    for side in SIDES:
        scen = SRC / side / PIVOT / f"d{DIST:g}mm"
        write_overlay_video(scen, PACK / "videos" / f"{side}_{PIVOT}_d{DIST:g}mm.mp4")

    heatmap_comparison_figure(PACK)

    # Diagnostics for README notes
    notes = {"worked": [], "needs_attention": []}
    for side in SIDES:
        gt = pd.read_csv(SRC / side / PIVOT / f"d{DIST:g}mm" / "ground_truth.csv")
        finite = gt["r_center_x"].notna().mean()
        vis = gt["r_visible_frac"]
        dx = (gt["r_center_x"] - gt["center_x"]).abs()
        notes["worked"].append(
            f"{side}: {finite*100:.1f}% fitted frames; median |Δcentre|={dx.median():.2f}px; "
            f"median vis={vis.median():.3f}"
        )
        low_vis = float((vis < 0.005).mean())
        if low_vis > 0.05:
            notes["needs_attention"].append(
                f"{side}: {low_vis*100:.1f}% frames with very low visible pupil fraction "
                "(strong occlusion / failed segment)"
            )
        if finite < 0.9:
            notes["needs_attention"].append(f"{side}: only {finite*100:.1f}% finite ellipse fits")
    if not notes["needs_attention"]:
        notes["needs_attention"].append(
            "Mesh topology still a raw MRI shell (not a closed cosmetic eyeball); "
            "oblique views show the hollow opening. Lens body / refraction not yet included."
        )
    notes_fmt = {
        "worked": "; ".join(notes["worked"]),
        "needs_attention": "; ".join(notes["needs_attention"]),
    }
    write_readme(PACK, notes_fmt)
    print(f"Pack ready: {PACK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
