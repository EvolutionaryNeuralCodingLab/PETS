#!/usr/bin/env bash
# Concise run: both eyes, sclera_sphere_centre, 16 mm, 1° grid, mesh+pupil.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"
PY="${PY:-/Users/nimi/miniforge3/envs/eye_repo_mac/bin/python}"
export PYTHONPATH=.:src
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-pets}"

OUT_ROOT="outputs/eye_simulation_concise"
PIVOT="sclera_sphere_centre"
DIST=16
STEP=1

mkdir -p "$OUT_ROOT"

echo "=== Analytic GT (1°) ==="
"$PY" - <<PY
from pathlib import Path
from development.conicoid.eye_simulation.analytic_projection import run_scenario
out_root = Path("$OUT_ROOT")
for side in ("right", "left"):
    out = out_root / side / "$PIVOT" / f"d${DIST}mm"
    print(f"analytic {side} …")
    run_scenario(side, "$PIVOT", float($DIST), step_deg=float($STEP), out_dir=out)
PY

for side in right left; do
  scen="${OUT_ROOT}/${side}/${PIVOT}/d${DIST}mm"
  echo "======== build ${side} ========"
  "$BLENDER" -b --python development/conicoid/eye_simulation/blender_build_scenario.py -- \
    --side "$side" --pivot "$PIVOT" --distance "$DIST" --step "$STEP" \
    --out-root "$OUT_ROOT"
  rm -rf "${scen}/frames_mesh"
  mkdir -p "${scen}/frames_mesh"
  echo "======== render mesh+pupil ${side} ========"
  "$BLENDER" -b "${scen}/scenario.blend" \
    --python development/conicoid/eye_simulation/blender_render_frames.py -- \
    --out-subdir frames_mesh --show-mesh
  echo "======== fit ${side} ========"
  "$PY" -m development.conicoid.eye_simulation.render_and_fit \
    --scenario "$scen" \
    --frames-subdir frames_mesh \
    --out-csv ground_truth.csv \
    --eval-tag rendered_mesh \
    --dark-threshold 40
  echo "======== eval ${side} ========"
  "$PY" -m development.conicoid.eye_simulation.evaluate_scenarios \
    --scenario "$scen" --source both
done

echo "Concise run done → $OUT_ROOT"
