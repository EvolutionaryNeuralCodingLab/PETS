# Spike sorting: Open Ephys → Kilosort 4 → one Phy curation per day

Code: `src/eye_tracking_system_tools/ephys/`. Command line: `python -m eye_tracking_system_tools.ephys --help`.
Settings per animal: `configs/ephys_<animal>.yaml` (PV_210: `configs/ephys_PV_210.yaml`).
Worked out on PV_210, 2026-12-03 (day 3, blocks 012–019), in December 2026.

## The usual run (on the compute server)

```bash
cd ~/PETS && git pull
/media/E/NimrodL/envs/kilosort4/bin/python -m eye_tracking_system_tools.ephys day \
    --config configs/ephys_PV_210.yaml --date 2026_12_03
```

For each `block_NNN` of the day that has one Record Node under `oe_files/`:

1. **Binary.** `ch1_32.bin` holds raw int16 counts, CH1..CH32, interleaved. It matches the old MATLAB output
   sample for sample. Every record is placed by its own timestamp: bin sample i is OE sample
   `first_timestamp + i`, gaps are zero-filled, and the all-zero last record that OE writes late is dropped.
   The **LED edges are bridged** (see below).
2. **Artifact table.** `artifact_intervals.tsv` sits beside the binary. It lists every LED edge window
   (`ttl1`) and every whole-probe jolt, in bin samples, OE samples and seconds.
3. **Published** to `<Record Node>/spikeSorting/`: `ch1_32.bin`, `ch1_32.json`, `artifact_intervals.tsv`
   and `README.txt`. With `--per-block-sort`, also that block's own `kilosort/`.

Then for the day:

4. **Join.** The blocks are joined end to end into `day.bin`, with a 100 ms straight-line junction between
   blocks. This writes `day_manifest.json`, which says where each block sits.
5. **Kilosort 4** runs on `day.bin` with the preset from the config.
6. **Phy columns.** These add `artifact_pct` and `n_bNNN` (spikes per block) for each unit, plus
   `spikes_in_artifact.npy`.
7. **Published** to `<lab_root>/<animal>/<date>/spikeSorting_day/` (day.bin, json files, the artifact table,
   README, kilosort/ with `dat_path = ['../day.bin']`).

The work area is `<work_root>/<animal>/<date>/` on the fast disk. A step whose output is already there is
skipped, so you can start a stopped run again. Nothing published is overwritten. A block whose
`spikeSorting/` already holds the same binary is left alone; one that differs stops the run.

**Then clear the work area** (it holds ~2× the day's data). This is a dry run until you add `--yes`:

```bash
python -m eye_tracking_system_tools.ephys clean --work /media/E/NimrodL/ks/PV_210/2026_12_03 \
    --evidence-dir <lab>/PV_210/2026_12_03/spikeSorting_day/work_evidence_<date>
```

`clean` does the following:
- checks every published copy by md5;
- lists everything that was never published;
- copies the small unpublished files (logs, test sorts) to the evidence folder;
- deletes the work area only when every check passed. Unpublished binaries are not kept, since they can be remade.

## Curation in Phy (on the Mac)

Phy 2.1.0 runs natively on Apple silicon and needs no Nvidia card. It lives in the conda env `phy`:

```bash
~/miniforge3/bin/conda create -y -n phy python=3.12
~/miniforge3/envs/phy/bin/pip install phy==2.1.0     # brings phylib, PyQt5 5.15
```

Copy the day folder locally first, because Phy over SMB is slow: `spikeSorting_day/` (~17 GB for 3.8 h).
Then open it:

```bash
cd ~/phy_work/PV_210/2026_12_03/spikeSorting_day/kilosort
~/miniforge3/envs/phy/bin/phy template-gui params.py
```

Phy writes `cluster_group.tsv` and `.phy/` into that folder.

- **Columns to sort by:**
  - `artifact_pct`: a unit with most of its spikes inside LED or jolt stretches is noise.
  - `n_b012` … `n_b019`: a real unit is present across the day; a unit in only one block is suspect.
  - `KSLabel`, `ContamPct`, `Amplitude`.
- **Mark good/mua/noise.** Merge a unit split by drift. Label units, never spikes: artifact spikes are flagged
  per spike (`spikes_in_artifact.npy`) and dropped in analysis.
- `TemplateFeatureView` is unavailable (Kilosort 4 writes no template features). This is harmless.

## Back to the blocks

```bash
python -m eye_tracking_system_tools.ephys split --day-dir <...>/spikeSorting_day --tag 2026-12-10
```

This writes `<Record Node>/spikeSorting/day_units_<tag>/` for each block:
- `spike_times.npy` (block samples), `spike_times_oe.npy` (OE samples, the block's TTL clock);
- `spike_clusters.npy` (the same id is the same unit in every block), `amplitudes.npy`, `spikes_in_artifact.npy`;
- the day's labels, `units_in_block.tsv` and a README.

Spikes inside a junction are dropped and counted. The split checks that the counts add up, and that the raw
signal at random spike positions is identical in the block binary and the day binary. A curation done again
goes to a new tag; an existing folder is never overwritten.

Rule: **block sample = day sample − day_start; OE sample = block sample + first_timestamp** (from
`day_manifest.json`). Each block keeps its own synchronization; nothing about the blocks' clocks changes.

If Phy curated a local copy, run `split` on that copy. `--results` points at the curated `kilosort/`, and the
manifest's Record Node paths must be reachable. Otherwise copy `cluster_group.tsv` back to the published folder first.

## Decisions and their evidence

All the test sorts are kept in `PV_210/2026_12_03/spikeSorting_day/tests_2026-12-06/` on the lab drive.

**Settings preset `lizard_linear_v1`** is the Kilosort GUI backup of 2025-12-28 with three changes:

| Setting | Backup | Now | Why |
|---|---|---|---|
| `min_template_size` | 2 µm | 10 µm | Universal templates are 1–5× this size. At 2 µm with 25 µm spacing every template was single-channel: 19 units sat on CH8 and many were junk. |
| `nt` | 41 | 61 | 3 ms gives room for wider reptile spikes. |
| `artifact_threshold` | inf | 3600 counts (~700 µV) | Kilosort zeroes each 3 s batch that holds a whole-probe jolt. Those batches then show a drift estimate of about −676 µm, which is harmless but inflates "mean abs. drift". |

On block_012:

| Run | Units | Good | CH8 unit |
|---|---|---|---|
| Backup settings | 91 | 4 | split |
| `lizard_linear_v1` + LED bridged | 64 | 9 | one unit, 40 Hz, 2.1% contamination |
| No bridging, no threshold | 92 | 4 | split into 4 |
| Threshold only | 74 | 7 | 25 Hz plus pieces |

The other presets are listed by `python -m eye_tracking_system_tools.ephys presets`. Changes go in the
config's `changes:`, and each run records them in `run_settings.json`.

**LED driver (TTL line 1).** A 32 ms pulse every 60.03 s gives a ~410 µV jolt on 8–15 channels at each edge.
Left in, it split the strongest units. Zeroing the window left a 290 µV high-pass ringing, so instead all
channels from −1 to +5 ms around each edge are replaced by a straight line between the samples just outside
(about 0.4 s per hour). The raw `.continuous` files are never changed.

**Jolts** are left in the data and only marked: at least 12 channels above 8× their own noise (MAD) at the
same sample after a 300 Hz high-pass, merged within 10 ms and padded by 5 ms. A neuron reaches about 100 µm,
so a hit across the whole probe is not a spike.

**Day sort as the standard.** One curation per day gives the same unit ids in every block. On day 3 (8
blocks, 3.8 h, 33 min to sort) it found 38 units, 17 of them present all day. Drift stayed within −5 to
+12.5 µm, so one sort over the day is safe. Per-block sorts are optional (`--per-block-sort`).

## Probe files

These ship in `ephys/probes/`. Index k is CH(k+1); the adapter wiring is already in the geometry.

- `Flex_Linear_new.prb`: PV_210, one column, 25 µm apart.
- `Flex_16X2_Nitzan.prb`: PV_106, PV_208, PV_126.

## Server setup (once)

- **Kilosort env:** `/media/E/NimrodL/envs/kilosort4` (Python 3.11, torch 2.14.1+cu126, kilosort 4.1.0, RTX 4090).
- **PETS checkout:** `git clone` into the home folder, then `pip install -e ~/PETS --no-deps` into that env.
  numpy and scipy come from Kilosort's own install; this package needs only numpy, scipy and pyyaml.
- **Lab drive:** `/media/sil1/Data`.

## Troubleshooting

- **`... already exists; not overwriting`:** an earlier output is there. Look at it. Move it aside only if it
  is wrong; it is never deleted for you.
- **`holds an unfinished sort`:** Kilosort stopped half-way. Move that `kilosort/` aside and run again.
- **`expected one Record Node`:** the block has none, or several (two recordings in one block). The block is
  listed and skipped. Sort it by hand with `convert` / `artifacts` / `sort`.
- **`channels have different record counts` / `timestamps differ`:** a broken recording. Look at it before
  going on; do not force it.
- **Waiting on a long job over ssh:** wait on its PID (`while kill -0 PID; do sleep 60; done`), never on
  `pgrep -f <pattern>`, which matches its own shell.
