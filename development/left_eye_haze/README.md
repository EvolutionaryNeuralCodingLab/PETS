# Left eye on hazy videos

**Status:** in progress. **Branch:** the working line (`ephys_analysis`) until this piece gets its own branch from main.

On hazy videos the left eye's DLC points are lost and its ellipses flicker. The plan is `left_eye_haze_plan_2026-12-09.md`.

## Already in `src/` (graduates with step 5/7 of the consolidation plan)

Per-eye DLC cutoff, `preprocessing/batch/rerun_from_dlc.py`, eye position QC, the QC review in the Block Annotator, and the DLC one-section check.

## Still to do

Retrain DLC for hazy left-eye videos, then update the processed blocks.
