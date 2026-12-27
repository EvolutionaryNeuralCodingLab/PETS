"""Behaviour-locked electrophysiology analyses for PETS blocks.

Saccade- and event-triggered LFP, saccade-triggered population spike rate, eye-defined states in
the LFP spectrum, all driven by one YAML config. Nothing here names an animal, a day, a block or a
channel: those come from the config (``configs/ephys_analysis_PV_210.yaml`` is the template).

Run::

    python -m eye_tracking_system_tools.ephys_analysis --config configs/ephys_analysis_PV_210.yaml
    python -m eye_tracking_system_tools.ephys_analysis --config ... --only saccade_lfp spectral_states

Where things go (never into the raw data, never overwritten):

* per-block caches: ``<block>/analysis/ephys_analysis/`` (the 1 kHz LFP)
* runs: ``<experiments>/<animal>/_analysis/ephys_analysis/<analysis>/<YYYY-MM-DD>_<tag>/``,
  each with ``run_manifest.json`` (git commit, config, inputs, counts, versions) and ``README.md``

Modules: ``blocks`` (paths), ``config``, ``events`` (saccades, arena trials and strikes), ``imu``
(head speed), ``lfp`` (1 kHz cache, filters), ``spikes`` (curated units), ``peri_event`` (epochs,
rejection, PSTH, event rate), ``spectral`` (states, window spectra, bands), ``figures``,
``manifest``, ``run`` (the analyses). The procedure and every parameter's reason:
``docs/ephys_analysis.md``.

On ``main`` only ``blocks``, ``events`` and ``imu`` are here so far, for Block Annotator's
suggestions. The rest is on the working branch ``ephys_analysis`` until it graduates.
"""
