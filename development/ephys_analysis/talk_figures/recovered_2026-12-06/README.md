# Recovered scratch scripts (2026-12-06)

These scripts made some of the figures and numbers for the 2026-12-07 progress report. They were written in a session's temporary scratch folder (`/private/tmp/claude-501/s/238741220207/scratchpad/`), and that folder has since been cleared. On 2026-12-08 they were recovered word for word from that session's transcript: the last version of each file, with the one in-place edit it received (`survey.py`: skip blocks with no saccade table).

They are kept **as they ran**: day 3, the block lists and paths are written into the code, and the intermediate files (`sta/sta_<block>.npz`, `strike_lfp.npz`, `sta_summary_*.npy`) went to that scratch folder. To rerun one, change `S` / the scratch path at its top. `runs_as_logged.txt` holds the commands as they were run (heredoc bodies cut out).

They are superseded by the generalized analysis in PETS (see `docs/progress_report_2026-12-07.md`). Kept as the record of what was shown.

| Script | Made | Notes |
|---|---|---|
| `survey.py` | per-block saccade rate with bugs on / off, conjugate fraction, largest saccades (printed) | the numbers behind `bars.py` |
| `peri.py` | `figures/peri_event_saccade_rate_d3.png/.pdf`: saccade rate around bug onset and around strikes | right eye, `saccade_synced.csv`, 250 ms bins, ±5 s; blocks 013, 015–019 |
| `bars.py` | `figures/saccade_rate_bugs_on_off_d3.png` | the numbers are typed in from `survey.py`'s output |
| `synccheck.py`, `bad.py` | strike → arena frame → OE timing check; the late last frame (printed) | numbers in Channels `data-analysis/drafts/pv210-d3-lfp-and-sync-2026-12-06.md` §1 |
| `imu.py`, `imu2.py` | IMU as a witness of strike timing (gyro peak vs touch; printed) | `imu2.py` maps IMU row k = arena frame k |
| `lfp_io.py` | windowed LFP reader (`OERecording.get_data`, LP 200 Hz order 4, ÷20 → 1 kHz) | used by `sta.py`, `strike_lfp.py` |
| `sta.py` → `plot_sta.py` → `pool.py` | `lfp/saccade_lfp_block_0NN.png`, `saccade_lfp_per_block_overlay.png`, `saccade_lfp_pooled_heatmap.png` | right-eye onsets, random-time control, ±600 ms, baseline −300..−100 ms, trials with sd > 5× median dropped |
| `strike_lfp.py` → `plot_strike.py` | `lfp/strike_lfp_ch27.png/.pdf`, `strike_lfp_all_channels.png` | ±20 s, 15 strikes (012 included), baseline median −20..−5 s |
