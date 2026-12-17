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
