# development/ as it was on 2026-12-16, before the reorganization (step 3)

A record, for finding things later. Every tracked file below is in git at commit `b612e05` (branch `ephys_analysis`) and at tag `snapshot/2026-12-16/ephys_analysis`. To get one back:

```bash
git show snapshot/2026-12-16/ephys_analysis:development/<path> > <file>
git log --follow -- development/<new path>   # where a moved file came from
```

## Tracked in git (215 files)

```
FORWARD_FACING_SPLIT.md
PREPROCESSING_GUI_ACCEPTANCE.md
README.md
Rev_3_Q6_nystagmus_like/
    README.md
    captions.md
    metadata/LOGIC.md
    metadata/block_diagnostics.csv
    metadata/captions.md
    metadata/cohort.yaml
    metadata/event_cache/7f648b1977bfa79e77e475f438169b8546fddc25.meta.yaml
    metadata/event_cache/7f648b1977bfa79e77e475f438169b8546fddc25.pkl
    metadata/params.yaml
    metadata/qualifying_events.csv
    metadata/secondary_after_saccade.pkl
    metadata/secondary_after_saccade.pkl.meta.yaml
    metadata/secondary_events.csv
    metadata/stationary_onset_events.csv
    metadata/summary.yaml
    plots/amplitude_distribution.pdf
    plots/amplitude_distribution.png
    plots/event_browser.pdf
    plots/example_gallery.pdf
    plots/example_gallery.png
    plots/final_position.pdf
    plots/final_position.png
    plots/head_association.pdf
    plots/head_association.png
    plots/population_traces.pdf
    plots/population_traces.png
    plots/population_traces_by_head.pdf
    plots/population_traces_by_head.png
    plots/secondary_fractions.pdf
    plots/secondary_fractions.png
    plots/secondary_latency_amp.pdf
    plots/secondary_latency_amp.png
    replot.py
analysis_figure_suite.ipynb
arena_brightness/
    arena_led_trace.py
    arena_sync_check.py
compile_block_saccades.ipynb
conicoid_relative_error/
    README.md
data_yield_report_tool.ipynb
dlc_pupil_qc_validation.ipynb
eye_simulation/
    README.md
eye_span_pipeline.ipynb
flexible_paper_figures_tool.ipynb
jitter_mount_pipeline.ipynb
kerr_relative_error/
    README.md
    ellipse_angle_mapping_correct_diameter_08mm_distance_13mm.csv
    kerr_accuracy_report_clean.ipynb
    kerr_relative_error.ipynb
    outputs/cohort_block_readiness.csv
    outputs/cohort_component_error_across_animals.csv
    outputs/cohort_component_error_across_animals.pdf
    outputs/cohort_component_error_hist.pdf
    outputs/cohort_component_error_per_animal.csv
    outputs/cohort_component_error_per_block.csv
    outputs/figure_2b_component_error.csv
    outputs/figure_2b_component_error_2d.pdf
    outputs/figure_2b_component_error_hist.pdf
    outputs/figure_2b_kerr_correction.pdf
    outputs/figure_2b_relative_residual.csv
    outputs/figure_2b_relative_residual.pdf
    outputs/figure_2b_travel_path.pdf
    outputs/figure_2b_travel_steps.pdf
    outputs/kerr_error_heatmap.pdf
movement_associated_nystagmus/
    README.md
    captions.md
    double_steps_rev_verbatim/README.md
    double_steps_rev_verbatim/captions.md
    double_steps_rev_verbatim/metadata/LOGIC.md
    double_steps_rev_verbatim/metadata/block_diagnostics.csv
    double_steps_rev_verbatim/metadata/captions.md
    double_steps_rev_verbatim/metadata/cohort.yaml
    double_steps_rev_verbatim/metadata/double_steps_rev_verbatim.pkl
    double_steps_rev_verbatim/metadata/double_steps_rev_verbatim.pkl.meta.yaml
    double_steps_rev_verbatim/metadata/large_saccades.csv
    double_steps_rev_verbatim/metadata/params.yaml
    double_steps_rev_verbatim/metadata/reviewer_response.md
    double_steps_rev_verbatim/metadata/summary.yaml
    double_steps_rev_verbatim/move_only/README.md
    double_steps_rev_verbatim/move_only/captions.md
    double_steps_rev_verbatim/move_only/metadata/LOGIC.md
    double_steps_rev_verbatim/move_only/metadata/block_diagnostics.csv
    double_steps_rev_verbatim/move_only/metadata/captions.md
    double_steps_rev_verbatim/move_only/metadata/cohort.yaml
    double_steps_rev_verbatim/move_only/metadata/double_steps_move_only.pkl
    double_steps_rev_verbatim/move_only/metadata/double_steps_move_only.pkl.meta.yaml
    double_steps_rev_verbatim/move_only/metadata/large_saccades.csv
    double_steps_rev_verbatim/move_only/metadata/params.yaml
    double_steps_rev_verbatim/move_only/metadata/reviewer_response.md
    double_steps_rev_verbatim/move_only/metadata/summary.yaml
    double_steps_rev_verbatim/move_only/plots/amplitude_distribution.pdf
    double_steps_rev_verbatim/move_only/plots/amplitude_distribution.png
    double_steps_rev_verbatim/move_only/plots/back_and_forth_by_animal.pdf
    double_steps_rev_verbatim/move_only/plots/back_and_forth_by_animal.png
    double_steps_rev_verbatim/move_only/plots/back_and_forth_overall.pdf
    double_steps_rev_verbatim/move_only/plots/back_and_forth_overall.png
    double_steps_rev_verbatim/move_only/replot.py
    double_steps_rev_verbatim/move_only/reviewer_response.md
    double_steps_rev_verbatim/plots/amplitude_distribution.pdf
    double_steps_rev_verbatim/plots/amplitude_distribution.png
    double_steps_rev_verbatim/plots/back_and_forth_by_head.pdf
    double_steps_rev_verbatim/plots/back_and_forth_by_head.png
    double_steps_rev_verbatim/plots/back_and_forth_by_head_animal.pdf
    double_steps_rev_verbatim/plots/back_and_forth_by_head_animal.png
    double_steps_rev_verbatim/plots/back_and_forth_overall.pdf
    double_steps_rev_verbatim/plots/back_and_forth_overall.png
    double_steps_rev_verbatim/replot.py
    double_steps_rev_verbatim/reviewer_response.md
    metadata/LOGIC.md
    metadata/block_diagnostics.csv
    metadata/captions.md
    metadata/cohort.yaml
    metadata/large_saccades.csv
    metadata/movement_associated_nystagmus.pkl
    metadata/movement_associated_nystagmus.pkl.meta.yaml
    metadata/params.yaml
    metadata/reviewer_response.md
    metadata/summary.yaml
    plots/amplitude_distribution.pdf
    plots/amplitude_distribution.png
    plots/reverse_followup_by_head.pdf
    plots/reverse_followup_by_head.png
    plots/reverse_followup_by_head_animal.pdf
    plots/reverse_followup_by_head_animal.png
    plots/reverse_followup_overall.pdf
    plots/reverse_followup_overall.png
    replot.py
    reviewer_response.md
old_pipelines_for_ref/
    calculate_resting_position.ipynb
    inter_saccade_interval_clean.ipynb
    main_sequence_analysis.ipynb
    monocular_verification_video_creation.ipynb
    multiple_figures_pipeline_migration.ipynb
    polar_saccade_histogram_degrees_clean.ipynb
    pupil_diameter_state_clean.ipynb
    single_block_plots_clean.ipynb
    span_plot.ipynb
parameter_visualization_tool.ipynb
plans/
    BLOCK_ANNOTATOR_IMPLEMENTATION_PLAN.md
    EVENT_EXPLORER_IMPLEMENTATION_PLAN.md
    PHASE2_REPRODUCTION_BACKLOG.md
    PREPROCESSING_GUI_AGENT_PLAN.md
prompts/
    ANNOTATOR_PLOT_SCRIPTS_AGENT_CONTEXT.md
    CONICOID_GUI_MAIN_MERGE_INTERVIEW_PROMPT.md
    EVENT_EXPLORER_AGENT_INTERVIEW_PROMPT.md
    HANDOFF_REPRO_BASELINE_JITTER.md
    PREPROCESSING_GUI_HANDOFF.md
review_answers_analysis/
    2f_figure_edits.ipynb
    README.md
    corrective_head_timing.ipynb
    figure_2e_edits.ipynb
    monocular_species_compare.ipynb
    mouse_2c_prepeak.ipynb
    qc_reversals_noise_blinks.ipynb
    raw_interframe_delta.ipynb
    rayleigh_noise_core.ipynb
    s1_occupancy.ipynb
    saccade_robustness.ipynb
    species_traces.ipynb
    state_isi.ipynb
rotation_correction_pipeline.ipynb
s1a_kerr_simulation/
    ellipse_angle_mapping_correct_diameter_08mm_distance_13mm.csv
    figure_S1a.py
    plots/S1a.pdf
scratch/
    GUI_example.py
    _phase0_inspect.py
server_batch/
    README.md
    autosync_batch.py
    brightness_batch.py
    day_sort.py
    jitter_batch.py
    ks_pipeline.py
    mark_artifacts.py
    oe_parse_batch.py
    oe_to_kilosort_bin.py
    pick_jitter_rois.py
    run_kilosort4.py
talk_figures/
    README.md
    bug_appearance_lfp.py
    build_deck_2026_12_07.py
    build_deck_2026_12_07_v5.py
    diagrams_f_2026_12_07.py
    event_clips.py
    lfp_common.py
    make_spectral_deck.js
    make_spectral_report.py
    make_sync_flowchart.js
    make_sync_flowchart_simple.js
    population_psth.py
    recovered_2026-12-06/README.md
    recovered_2026-12-06/bad.py
    recovered_2026-12-06/bars.py
    recovered_2026-12-06/imu.py
    recovered_2026-12-06/imu2.py
    recovered_2026-12-06/lfp_io.py
    recovered_2026-12-06/peri.py
    recovered_2026-12-06/plot_sta.py
    recovered_2026-12-06/plot_strike.py
    recovered_2026-12-06/pool.py
    recovered_2026-12-06/runs_as_logged.txt
    recovered_2026-12-06/sta.py
    recovered_2026-12-06/strike_lfp.py
    recovered_2026-12-06/survey.py
    recovered_2026-12-06/synccheck.py
    saccade_lfp_tuning.py
    saccade_lfp_types.py
    spectral_report/caption.md
    spectral_report/recipes.md
    state_spectra.py
    state_spectra_clean.py
    state_spectra_head.py
    strike_montage.py
    useful_figures_2026_12_15.py
```

## On this computer only, not in git

Untracked or git-ignored, so not in the snapshot. Sizes as of 2026-12-16.

```
untracked  4.0K  eye_simulation/__init__.py
untracked   16K  eye_simulation/analytic_projection.py
untracked   27M  eye_simulation/annotations/
untracked   12K  eye_simulation/blender_build_annotation.py
untracked   12K  eye_simulation/blender_build_scenario.py
untracked  4.0K  eye_simulation/blender_render_frames.py
untracked  4.0K  eye_simulation/blender_render_pupil_only.py
untracked  4.0K  eye_simulation/camera_model.py
untracked   16K  eye_simulation/evaluate_scenarios.py
untracked   16K  eye_simulation/export_concise_pack.py
untracked   16K  eye_simulation/export_physical_eye_pack.py
untracked   20K  eye_simulation/mesh_tools.py
untracked  8.0K  eye_simulation/read_annotations.py
untracked  8.0K  eye_simulation/render_and_fit.py
untracked  4.0K  eye_simulation/run_concise.sh
untracked  4.0K  eye_simulation/run_render_all.sh
untracked  8.0K  eye_simulation/write_report.py
ignored  2.1G  Lizard_MRI/
ignored  6.6M  eye_simulation/annotations/pogona_eye_annotations.blend
ignored  6.6M  eye_simulation/annotations/pogona_eye_annotations.blend1
ignored  6.6M  eye_simulation/annotations/pogona_eye_annotations_manually_verified.blend
ignored  6.6M  eye_simulation/annotations/pogona_eye_annotations_manually_verified_sclera_fixed.blend
ignored   17M  eye_simulation/cache/
```
