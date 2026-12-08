#!/usr/bin/env python3
"""Gather the final spectral-state figures and tables into one report folder.

Copies (never recomputes) from ``outputs/talk_2026_12_07/spectral/`` into
``outputs/talk_2026_12_07/spectral/report/``. ``caption.md`` and ``recipes.md`` in that folder are
written by hand and are left untouched. Run the analysis scripts first (see recipes.md).
"""
import shutil
from pathlib import Path

SPEC = Path(__file__).resolve().parents[2] / "outputs/talk_2026_12_07/spectral"
REPORT = SPEC / "report"
FILES = {
    "fig1_state_definition_block016.png": "states_timeline_block016.png",
    "fig2_saccade_states_ch17.png": "psd_saccade_ch17.png",
    "fig3_pupil_states_ch17.png": "psd_pupil_ch17.png",
    "fig4_saccade_states_controls_ch17_CAR.png": "head_check_car/head_saccade_ch17.png",
    "fig5_saccade_states_controls_all_channels_CAR.png": "head_check_car/head_saccade_all_channels.png",
    "fig6_pupil_states_controls_ch17_CAR.png": "head_check_car/head_pupil_ch17.png",
    "figS1_saccade_states_controls_ch17_raw_reference.png": "head_check/head_saccade_ch17.png",
    "figS2_saccade_states_all_channels_2s_windows.png": "psd_saccade_all_channels.png",
    "table_epochs_per_block.csv": "epochs_summary.csv",
    "table_bands_2s_windows.csv": "bands.csv",
    "table_bands_controls_ch17_CAR.csv": "head_check_car/bands_ch17.csv",
    "table_bands_controls_ch17_raw_reference.csv": "head_check/bands_ch17.csv",
}

if __name__ == "__main__":
    REPORT.mkdir(parents=True, exist_ok=True)
    for dst, src in FILES.items():
        shutil.copy2(SPEC / src, REPORT / dst)
        print(f"{dst}  <-  {src}")
