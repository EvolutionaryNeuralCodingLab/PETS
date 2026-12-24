# Notebook front ends

**Status:** record. These were the way to run the analysis tools before the GUIs. The GUIs are used now; these stay as a record and as a developer's way in.

| Notebook | What it drove |
|---|---|
| `jitter_mount_pipeline.ipynb` | Jitter by mount: browse, tag, epochs, histograms (`analysis.jitter_*`) |
| `eye_span_pipeline.ipynb` | Eye-movement span per block (`analysis.span_gui`, `eye_movement_span`) |
| `data_yield_report_tool.ipynb` | Data yield: browse, load, QC, pool (`analysis.data_yield*`) |
| `flexible_paper_figures_tool.ipynb` | Paper figures from a chosen set of blocks; writes `configs/paper_blocks_custom.yaml` |
| `compile_block_saccades.ipynb` | Finalized per-block saccades (`analysis.saccade_export`) |
| `analysis_figure_suite.ipynb` | The analysis figure suite (`analysis.pipeline`) |
| `parameter_visualization_tool.ipynb` | Velocity and threshold tuning (`analysis.param_tune_gui`) |
| `rotation_correction_pipeline.ipynb` | Ellipse rotation-angle correction: tune, YAML, batch (`preprocessing.conicoid.batch_rotation`) |
| `dlc_pupil_qc_validation.ipynb` | DLC pupil tracking QC (`analysis.dlc_validation`) |

Each notebook finds the repository root by looking upward, so it still runs from here.
