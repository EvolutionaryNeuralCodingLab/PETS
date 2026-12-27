#!/usr/bin/env bash
# Build, pupil-only render, fit, and evaluate all 18 render scenarios (2° grid).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"
PY="${PY:-/Users/nimi/miniforge3/envs/eye_repo_mac/bin/python}"
export PYTHONPATH=.:src
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-pets}"

SIDES=(right left)
PIVOTS=(eye_centre sclera_sphere_centre lens_centre)
DISTANCES=(10 13 16)

for side in "${SIDES[@]}"; do
  for pivot in "${PIVOTS[@]}"; do
    for dist in "${DISTANCES[@]}"; do
      scen="outputs/pogona_eye_simulation/${side}/${pivot}/d${dist}mm"
      echo "======== ${side} ${pivot} d=${dist} ========"
      "$BLENDER" -b --python development/conicoid/eye_simulation/blender_build_scenario.py -- \
        --side "$side" --pivot "$pivot" --distance "$dist" --step 2
      rm -rf "${scen}/frames_pupil_only"
      mkdir -p "${scen}/frames_pupil_only"
      "$BLENDER" -b "${scen}/scenario.blend" \
        --python development/conicoid/eye_simulation/blender_render_pupil_only.py -- \
        --out-subdir frames_pupil_only
      "$PY" -m development.conicoid.eye_simulation.render_and_fit \
        --scenario "$scen" \
        --frames-subdir frames_pupil_only \
        --out-csv ground_truth.csv \
        --eval-tag rendered_pupil_only
      "$PY" -m development.conicoid.eye_simulation.evaluate_scenarios \
        --scenario "$scen" --source rendered
    done
  done
done
echo "All rendered scenarios done."
