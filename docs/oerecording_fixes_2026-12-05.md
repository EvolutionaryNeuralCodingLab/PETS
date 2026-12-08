# OERecording fixes (2026-12-05)

Fixes to `src/eye_tracking_system_tools/preprocessing/OERecording.py` (plus one line each in
`BlockSync_class.py` and `utility_functions.py`). Each fix was checked on PV_210's Open Ephys
recordings (GUI 0.6.7, legacy `.continuous` format, 32 channels, 20 kHz) against an independent reader
of the raw files.

## Part 1: reading continuous data (`get_data`, `get_analog_data`, `get_accel_data`)

The three functions now share one reader (`_read_windows`) that works in whole sample numbers.
Start times are converted to samples once on the way in (`round(t_ms / sample_ms)`) and timestamps are
converted back once on the way out. Each requested sample is taken from the record that holds it, at
its own position inside that record. The call signatures, the output shape
`[n_channels, n_windows, n_samples]`, the units and the returned timestamps are unchanged
(`repress_output` was added to the analog and accel functions).

| # | What was wrong | How it was fixed |
|---|---|---|
| 1 | Window edges were found by comparing float milliseconds (e.g. `16142.900000000001`) with record times. 1–8% of windows (depending on length) got one sample too many or too few. | Everything is computed in int64 sample numbers. Every window has exactly `round(window_ms / sample_ms)` samples by construction. |
| 2 | All windows were concatenated, then reshaped. A window one sample short moved **every later window** by one sample, and the shifts accumulated: 1975 of 2000 random 3 ms windows were wrong. | Each window is filled in place by its own sample numbers. A window can never move another. |
| 3 | When a window had one sample too many, the code dropped the first sample of a record, which is in the middle of the window, not the extra sample. When the window lay inside one record this raised `IndexError`. | Removed. Fix 1 makes the extra sample impossible. |
| 4 | A window past the end returned `(None, None)` (the analog/accel versions raised an error instead). Zero padding was added at the end of the concatenated vector, so it shifted other windows. | Samples that no record holds (before the start, after the end, or in a gap between records) are 0, in their true place, with a message unless `repress_output=True`. |
| 5 | `get_accel_data` scaled AUX data by the **ADC** scale (`MicrovoltsPerADAnalog[-1]`, 152.588 µV/bit) instead of the AUX scale (37.4 µV/bit). Results were 4.08× too large, and it crashed on recordings without ADC files. | Each AUX file's own header `bitVolts` is used (output still in mV). On PV_210 the AUX values only fit the MATLAB default accelerometer calibration (zero-g ≈ 0.47 V) with this scale. **Movement results made through `get_accel_data` change by a factor of 0.245.** |
| 6 | `get_analog_data` scaled every channel by the last ADC channel's factor. | Per-channel factors, with the old single-value fallback for `.mat` metadata. |
| 7 | Only `[1, N]` start times worked: a 1-D array, a list or an `[N, 1]` column raised `IndexError`. `channels=None` raised `TypeError` (the checks were in the wrong order). | Any shape of start times is accepted. `None` or `[]` means all channels. A missing channel gets an error that names it. |
| 8 | The record layout was assumed. | It is built from `blkCont` and must match `bytesPerRecCont`, and record times must increase; otherwise the function refuses to read. |
| 9 | "Error!!! Some blocks are missing in recording!!!" was printed for every block. Consecutive record times were compared in float ms against 51.2, and 51.2000000002 counted as a gap. | The load-time check is in whole samples, and it names each irregular record. All 19 PV_210 blocks are continuous; 7 have a last record stamped 256 samples late that holds only zeros. |

## Part 2: smaller fixes

| # | What was wrong | How it was fixed |
|---|---|---|
| 10 | **Event file name.** `_parse_xml_metadata` reads `structure.openephys` only for versions it parses as `> 0.6`, and `"0.6.7"` parses as `0.6`. So the event file defaulted to `all_channels.events`, but OE 0.6.x names it `104_RhythmData.events`. `nRecordsEvnt` was 0 and `read_events_to_dataframe` raised `FileNotFoundError`. | New `_find_event_file_name`, which looks in this order: the XML parser's name if the file exists; the `EVENTS` filename in `structure.openephys`; `all_channels.events`; the only `*.events` file other than `messages.events`. The version logic itself is unchanged, because changing it would also change how channels are classified for other recordings. |
| 11 | **Zeroth sample truncated.** `int(globalStartTime_ms * fs / 1000)`: the ms value is a float, and converting back can land just below the whole number, so `int()` gives one sample too few. This happens for about 8% of possible start samples. In `OERecording.read_events_to_dataframe` and `BlockSync.get_zeroth_sample_number`. | `int(np.rint(...))` in both places. |
| 12 | **`utility_functions.py:95`** called `get_data(..., convert_to_mv=True)`, a keyword that doesn't exist, so the call always raised `TypeError`. | `convert_microvolts=True` (the output is in µV). Its 1-D start times now work too (fix 7). |

## Checks (PV_210)

- `get_data`: 2000 random windows each of 3, 2.05, 10, 51.2 and 100 ms; multiple channels; 60 s × 32 channels; odd and negative start times; windows past the end; every start-time shape. All windows are identical to the raw files and the timestamps are exact. On 200 single 10 ms windows the old code was wrong on 17 and the new code on 0; where the old code was right, outputs are identical. 2000 windows now take about 8 s instead of 30.
- `get_analog_data` (ADC 1/4/8) and `get_accel_data` (AUX 1–3): 2000 windows each, identical to raw. Unit factors were checked.
- Event reader: on block_012 and block_003 the new `read_events_to_dataframe` gives the same rows, states and sample numbers as `events.csv` (written by open-ephys-python-tools). Its `line` is 0-based where `events.csv` is 1-based, as documented.
- Zeroth sample: block_003 is the one PV_210 block where truncation bites (59392511 instead of 59392512). Its existing `events.csv` sample numbers are one sample (50 µs) late. The data files were not changed.

## Not changed

- The 0-based vs 1-based TTL line convention between `read_events_to_dataframe` and open-ephys-python-tools.
- `read_events_to_dataframe` and the timestamp extraction still read one record at a time in Python. They are correct but slow over the network (about 80 s to load a block).
