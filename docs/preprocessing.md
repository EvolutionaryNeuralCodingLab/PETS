# Preprocessing GUI

The Preprocessing GUI is the way to process an acquired block. It is a tabbed PyQt6 app on a `block_xxx/` folder.

```bash
conda activate eye_repo_mac   # or eye_repo_win / eye_repo_linux
python -m eye_tracking_system_tools.annotation.preprocessing_gui
```

Or run `pets` (the front door), choose the block folder and press **Preprocess**. Add `--dialog` to pick experiment, animal, and blocks interactively. To open one block without that dialog, pass the folder that contains the animal folder, the animal, and the block:

```bash
python -m eye_tracking_system_tools.annotation.preprocessing_gui \
  --experiment-path /path/to/folder_that_contains_PV_106 \
  --animal PV_106 \
  --block 015
```

`--experiment-path` is the parent of `PV_106`. Session prefs (`preproc_gui_config.yaml`) default to the repository `configs/` folder and are updated on close. Override with `--output /path/to/gui_output` or `PETS_PREPROC_OUTPUT` if you need a different location.

Worked example (shortest analyzed block): **`PV_106 / 2025_09_04 / block_015`**. It is not stored in this software repository. Download `PV_106.zip` from the associated dataset ([record](https://zenodo.org/records/23016364), DOI [10.5281/zenodo.23016364](https://doi.org/10.5281/zenodo.23016364)) and unzip it. That zip contains the example block, including the videos and Open Ephys files. The example already includes `lizMov.mat`, so the Behavior tab can load it. It does not include an accelerometer calibration file, so **Compute lizMov (Python)** uses built-in defaults and says so in the terminal. If the last Open Ephys record is a few samples short, that command prints whether only record padding was missing or whether the end of the accelerometer window was left as zeros, and what that means for eye/arena synchronization versus head-movement timing.

## Recommended tab order

| Step | Tab | Result |
|------|-----|--------|
| 1 | **Sync** | `analysis/final_sync_df.csv`, then `left_eye_data.csv` / `right_eye_data.csv` |
| 2 | **Verify** | overlays, Kerr refs (`self_kerr_refs.csv`), corrected eye CSVs |
| 3 | **Kerr** | `left/right_kerr_angle_<tag>.csv` and merged eye CSVs |
| 4 | **Calibration** | `analysis/LR_pix_size.csv` (needed for pupil / jitter) |
| 5 | **Behavior** (optional) | `block_<NNN>_behavior_state.csv` from accelerometer / `lizMov.mat` |
| 6 | **Saccades** | `analysis/saccades/` (`saccade_events.csv` and related files) |
| 7 | **Data Exploration** | browse traces and videos on the finalized timeline |
| — | **Sync-free** (optional) | ellipse + Kerr next to the eye video, independent of `final_sync_df` |

After Kerr you have what Block Annotator and Event Explorer need (`final_sync_df.csv` + Kerr-annotated eye data). Kerr is the gaze method; Saccades and Data Exploration read its `k_phi` / `k_theta`.

Press **F1** (Help → Manual) inside the GUI for a short manual, opened at the tab you are on.

**Experimental tabs.** On a working branch the GUI may show more tabs (today: Refine and Conicoid), listed in `tabs/experimental.py`, which exists only on working branches. Without that file the GUI shows the stable tabs above.

## Timing: which file to use

| File in `analysis/` | One row per | Use it for |
|---|---|---|
| `final_sync_df.csv` | tick of a 60 Hz grid | viewing, comparing the two eyes, all later tabs |
| `frame_times/left_eye_frames.csv`, `right_eye_frames.csv` | frame of that eye video | exact times: `frame`, `oe_sample`, `ms_axis`, `brightness` |
| `frame_times/arena_frames.csv` | frame of the arena videos | exact times: `frame`, `oe_sample`, `ms_axis` |
| `frame_times/alignment.json` | | how each eye was aligned, how the arena pictures were timed, and their check |

The eye cameras run at about 62.5 frames per second, so the 60 Hz grid skips about 4% of their frames and rounds the others by up to 8 ms. The frame-time files hold every frame.

An eye picture reaches Open Ephys about 28 ms after it was taken. **Build simple sync** measures this delay from the LED blinks and removes it (`preprocessing/frame_times.py`). It assumes that the light goes off together with its signal. A block with fewer than 5 usable blinks gets the usual 28 ms, and `alignment.json` says so.

An arena picture is taken after its signal starts: the cameras open the shutter when the pulse ends (about 12 ms later) and keep it open for the exposure in `arena_videos/config.yaml`. PETS gives each picture the middle of that time, in `arena_frames.csv` and in the `Arena_frame` column of the grid (`preprocessing/arena_times.py`). The gaps between the pictures, matched to the gaps between the pulses, show which pulse made the first picture; the clocks of the two computers need not agree. The times are those of the top camera; a camera with another exposure differs by half the difference. At export the head LEDs check the result, and `alignment.json` records both.

## Block folder layout

```
path_to_animal_folder/
└── PV_106/
    └── 2025_09_04/
        └── block_015/
            ├── arena_videos/
            ├── eye_videos/
            │   ├── LE/   # video, timestamps.csv, DeepLabCut CSV
            │   └── RE/
            ├── oe_files/ # Open Ephys recording, or parsed_events.csv
            └── analysis/ # written by the GUI
```

This repository does not ship a pupil annotation model. Provide DeepLabCut-format `.csv` files (one per eye video), or convert your annotations to that format.

Custom sync: put `parsed_events.csv` under `oe_files/<recording>/` with timestamp columns (`Arena_TTL`, `L_eye_TTL`, `R_eye_TTL`) and matching `*_frame` columns.