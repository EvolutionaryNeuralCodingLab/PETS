# Plan: package the 2026-12-06 spike-sorting work into PETS (ephys)

Status: draft for Nimrod's review. Nothing here is committed yet.

## What we built today (and where it is now)

| Piece | Now | What it does |
|---|---|---|
| `oe_to_kilosort_bin.py` | `development/ephys_analysis/server_batch/` (untracked) | Open Ephys legacy `.continuous` -> Kilosort binary (raw int16, interleaved CH1..CH32). Identical to the old MATLAB `ch1_32.bin` (checked on PV_106). Places records by timestamp, drops the late all-zero last record, optional LED-edge bridging, `.json` with `first_timestamp` |
| `run_kilosort4.py` | same | Kilosort 4.1.0 with the GUI backup of 2025-12-28 + `--set` changes; writes `run_settings.json` |
| `mark_artifacts.py` | same | LED (TTL) stretches + whole-probe jolts -> `artifact_intervals.tsv`, `spikes_in_artifact.npy`, `artifact_by_unit.tsv` |
| `ks_pipeline.py` | same | per-block batch: convert -> sort -> mark -> README -> copy into `Record Node/spikeSorting/` |
| `day_sort.py` | same | join a day's blocks -> one sort -> Phy columns -> publish to lab drive -> split curated units back per block |
| probe files | `frm illustratorPC/kilosortLoop/` on the lab drive | `Flex_Linear_new.prb` (PV_210), `Flex_16X2_Nitzan.prb` |
| Kilosort env | server `/media/E/NimrodL/envs/kilosort4` | Python 3.11, torch 2.14.1+cu126, kilosort 4.1.0 |
| Phy | Mac, miniforge env `phy` | phy 2.1.0, Python 3.12 |
| results | lab drive | per block `Record Node 106/spikeSorting/`; day `PV_210/2026_12_03/spikeSorting_day/` |

Decisions made today, with the evidence (block_012), so they don't get re-argued:
- `min_template_size` 2 -> 10: at 25 um spacing, 2 made every template single-channel (19 units on CH8).
- `nt` 41 -> 61 (3 ms at 20 kHz): room for wider reptile spikes.
- LED driver (TTL 1, 32 ms pulse every 60 s): ~410 uV jolt at both edges on 8-15 channels. Bridged (straight line, -1..+5 ms) before sorting. Without it the main units split (fix1 vs fix3 below). Zeroing instead of bridging leaves a 290 uV filter artifact.
- Whole-probe jolts (700-1400 uV, all channels, sign flip mid-probe): `artifact_threshold` 3600 counts (~700 uV) zeroes the 3 s batch; ~1-2% of a block.
- Everything else is also marked after sorting (`spikes_in_artifact.npy`).

| block_012 | fix1: LED bridged + threshold | fix3: threshold only | fix2: neither |
|---|---|---|---|
| units / good | 64 / 9 | 74 / 7 | 92 / 4 |
| CH8 unit | one, 40 Hz, 2.1% contam | 25 Hz + pieces, 42% | 4 pieces |

- One sort per day, split back per block exactly (day manifest; checked byte-for-byte and against the raw `.continuous` at the OE sample).

## Target layout in PETS

```
src/eye_tracking_system_tools/ephys/
    __init__.py
    oe_binary.py        # from oe_to_kilosort_bin.py: read headers/records, convert, bridge, ttl_edges
    artifacts.py        # from mark_artifacts.py
    kilosort_run.py     # from run_kilosort4.py; settings come from a preset file, not a constant
    day_sort.py         # join / columns / publish / split
    batch.py            # from ks_pipeline.py: per-block and per-day drivers
    cli.py              # one entry point:  python -m eye_tracking_system_tools.ephys <command>
    probes/
        Flex_Linear_new.prb
        Flex_16X2_Nitzan.prb
        README.md       # index 0 = CH1 (adapter mapping is inside the file), which animals use which
src/eye_tracking_system_tools/organize/
    __init__.py
    sources.py          # time signature readers per data kind (see "Organizer" below)
    organize_blocks.py  # dry run -> review table -> apply (moves, with a move log)
configs/
    ephys_lizard_linear.yaml     # Kilosort preset: GUI backup + the 3 changes, each with its reason
    ephys_animals.yaml           # per animal: probe file, LED TTL line, channels, lab-drive root
    organize_PV_210.yaml         # example organizer config (names of the unsorted folders per kind)
docs/
    ephys_spike_sorting.md       # the procedure, decisions and evidence above; Phy setup and curation
    organize_blocks.md
    oerecording_fixes_2026-12-05.md  (exists)
tests/
    test_ephys_oe_binary.py      # tiny synthetic .continuous: exact conversion, late zero record, gap fill, bridge
    test_ephys_day_sort.py       # join -> fake spikes -> split round trip, counts, junction drop
    test_organize_blocks.py      # fake unsorted trees: matching, and every problem it must flag
```

Constraints:
- The ephys modules import only numpy/scipy (and kilosort inside `kilosort_run`), so they run in the server's Kilosort env without the rest of PETS. On the server PETS would be installed into that env with `pip install --no-deps -e <checkout>` (a server checkout of PETS; that install is a server write, on your yes).
- `development/ephys_analysis/server_batch/*.py` of today stay as thin wrappers (or are removed) once the package works, so nothing that ran today breaks.

## Workflow helper (one command per stage)

```
# 1. organize: unsorted -> block folders (dry run first, then --apply after you read the table)
python -m eye_tracking_system_tools.organize --config configs/organize_PV_210.yaml            # dry run
python -m eye_tracking_system_tools.organize --config configs/organize_PV_210.yaml --apply

# 2. on the server: sort a day (per-block sorts optional)
python -m eye_tracking_system_tools.ephys day --animal PV_210 --date 2026_12_03 [--per-block]
    convert each block (LED bridged) -> [per-block sort + copy] -> join -> sort -> Phy columns
    -> publish to <date>/spikeSorting_day/ -> verify -> list scratch files that may now be cleared

# 3. on the Mac: copy the day folder, curate in Phy (docs/ephys_spike_sorting.md)

# 4. split the curated day sort back into the blocks
python -m eye_tracking_system_tools.ephys split --day-dir <date>/spikeSorting_day --tag <curation date>

# 5. clear the server scratch for that day (verify every file has its lab-drive copy, then delete on your yes)
python -m eye_tracking_system_tools.ephys clean --day-dir ... --dry-run
```

Every stage: never overwrites, writes to `.partial` then renames, checks sizes/bytes, and writes a README with that run's numbers.

## Organizer (new script): unsorted -> blocks

Config names the unsorted folders per kind; the animal, the lab-drive root, and which kinds are required:

```yaml
animal: PV_210
root: /Volumes/Data/Nimrod/experiments/PV_210
unsorted: Unsorted
kinds:
  left_eye:  {folder: RPI_53, dest: eye_videos/LE}
  right_eye: {folder: RPI_54, dest: eye_videos/RE}
  ep:        {folder: EP, dest: oe_files}
  imu:       {folder: IMU, dest: imu, optional: true}
  arena:     {folder: PreyTouch_Arena, dest: arena_videos, optional: true}
min_minutes: 2          # shorter recordings are tests and stay in Unsorted (like t0)
```

How it works:
1. **Read a time span for every item**, by kind:
   - EP: start from the session folder name (`..._YYYY-MM-DD_HH-MM-SS`), length from the `.continuous` size and sample rate.
   - IMU: start from `Recording_YY_MM_DD_HH_MM_SS.csv`, end from its last row.
   - eye videos (RPI): start/end from the timestamps file in the trial folder (to be confirmed: I need to look at what an RPI trial folder holds when the lab drive is mounted), trial id from the folder name (`PV_210_d3t1`).
   - arena (PreyTouch `YYYYMMDD/blockN`): start/end from its video timestamps / frame files (also to be confirmed).
2. **Group by overlap**: items whose spans overlap the same EP session form one block. Date folder = EP start date; block numbers continue after the highest existing `block_NNN`.
3. **Flag, never guess**: a block missing a required kind; an item overlapping two EP sessions or none; overlap below a threshold (e.g. eye video covers < 90% of EP); trial ids that disagree with the time grouping (e.g. `d3t2` grouped with `d3t1`); clock offsets (an item consistently shifted by about an hour suggests a time-zone or clock error); duplicate items; leftovers.
4. **Dry run** writes `organize_review_<date>.md` (and .csv): one row per proposed block, each item, its span, overlap, and every flag. Nothing moves.
5. **Apply** (only after you read it): moves within the same volume (rename), with the same move-log format as today (`[src, dst, [files, bytes] before, after, ok]`), refuses to overwrite, and stops at the first problem.
6. After apply: optionally run the TTL parse (`oe_parse_batch.py`) as today.

Today the day-3 mapping relied on your notebook (PreyTouch block = trial number on day 3, not on days 1-2). The time cross-check would have found that mapping automatically, and would flag if the notebook and the clocks disagree.

## Data safety and the server scratch

- Source data never lived on `/media/E`: Kilosort read the recordings from the lab drive (`/media/sil1/Data`, read only). `/media/E/NimrodL/ks/PV_210/` holds only derived copies and tests.
- Clear it only after a check that every result has its lab-drive copy (size + sampled bytes, full hash for the binaries), with the exact list shown first.
- Test-only results (block_012 `kilosort_backup_settings`, `kilosort_fix2`, `kilosort_fix3`, `block_012_trial5min`, `day_test_012_013`) are not on the lab drive. Their numbers are kept in this plan / the docs; the files themselves can go, or the small ones (`run_settings.json`, `cluster_*.tsv`, plots) can be kept in `spikeSorting_day/tests_2026-12-06/` if you want the evidence next to the data.
- The tape copy of the source data (in about a week) is yours; the per-block `spikeSorting/` and `spikeSorting_day/` are derived and can be remade from the source + these scripts.

## Order of work

1. (now, waiting for the lab drive and SSH) copy `spikeSorting_day` to `~/phy_work`; verify and list the server scratch; clear on your yes.
2. Move today's scripts into `src/.../ephys/` + presets + probes + tests; keep wrappers in `development/ephys_analysis/server_batch/`. You read the diff.
3. Write `docs/ephys_spike_sorting.md` (procedure, decisions, evidence, Phy setup, curation guide, split).
4. Look at the RPI and PreyTouch folders on the lab drive, then write the organizer + its tests; dry-run it on PV_210's already-sorted blocks: it must reproduce today's mapping (a free test).
5. You review; then commit to `saccade_lfp_gui` (only these files: the other untracked files in `development/ephys_analysis/server_batch/` belong to other work). Push when you say.
6. Channels: update `channels/data-analysis/data/where.md` (spike-sorting locations, day sort, Phy, the Kilosort env) and, if you want, a moment for today.

## Decisions (Nimrod, 2026-12-06)

1. Package names: `eye_tracking_system_tools/ephys/` and `eye_tracking_system_tools/organize/`.
2. The day sort is the standard; per-block sorts only with `--per-block`.
3. Server: a git checkout of PETS at `/media/E/NimrodL/PETS`, installed into the Kilosort env with `pip install --no-deps -e` (each setup step on Nimrod's yes); `git pull` to update.
4. Test-only results: keep the small evidence (Kilosort output, settings, logs; no binaries) in `<date>/spikeSorting_day/tests_<date>/` with a README, then clear the server. Done this way for PV_210 day 3.
5. Organizer: a block needs EP + both eye videos; IMU and arena are optional (flagged when missing). Recordings shorter than `min_minutes` (default 2, in the config) stay in Unsorted.
   **Re-runs must work on a half-organized animal**: the organizer reads the existing block folders as well as Unsorted, so a later run can
   - complete an existing block (e.g. its IMU or arena files arrive later: they are matched to the block by time and moved in),
   - add new blocks after the highest existing number,
   - and flag an Unsorted item that overlaps a block that already has that kind (a duplicate or a mix-up), instead of moving it.
   Existing block contents are never moved or renamed by a re-run.
