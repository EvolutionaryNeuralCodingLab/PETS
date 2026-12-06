"""Electrophysiology: Open Ephys recordings -> Kilosort 4 -> one Phy curation per day -> per-block units.

Modules: ``oe_binary`` (convert), ``artifacts`` (LED and jolt stretches), ``kilosort_run`` (presets),
``day_sort`` (join / columns / split), ``publish`` (copy out, clean), ``batch`` (the day driver),
``probes`` (probe files). Command line: ``python -m eye_tracking_system_tools.ephys --help``.
Guide: docs/ephys_spike_sorting.md.
"""
