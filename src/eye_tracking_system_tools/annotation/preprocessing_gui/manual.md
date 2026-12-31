# Preprocessing GUI manual

<!-- Each "## " heading is one topic in Help → Manual. Keep topics short. -->

## Start here

The Preprocessing GUI turns one recorded block into synchronized, annotated eye data. Each tab is one stage of that work, and every stage writes its results into the block's `analysis/` folder.

**Opening it**

```
conda activate eye_repo_mac      (or eye_repo_win / eye_repo_linux)
pets
```

`pets` opens the front door: choose the block folder there and press **Preprocess**. To open this GUI directly instead:

```
python -m eye_tracking_system_tools.annotation.preprocessing_gui
```

A setup dialog asks for the experiment folder, the animal and the blocks. To skip it, give them on the command line:

```
python -m eye_tracking_system_tools.annotation.preprocessing_gui \
  --experiment-path /path/to/folder_that_contains_PV_106 \
  --animal PV_106 --block 015
```

Several blocks at once: `--block 015,016,017`. Add `--dialog` to see the dialog anyway.

**The window**

- **Top bar:** the block you are working on. Switch blocks there, add more with **Add block(s)…**, or drop one with **Release block**.
- **Tabs:** one per stage. Work from left to right (see *The order of work*).
- **Dot on each tab:** ○ grey = not started, ◐ yellow = partly done, ● green = done, ● red = out of date because an earlier stage changed. Re-run the stage with the red dot.
- **Load prev analysis**, at the top of every tab: loads what an earlier session already saved for that tab, so you don't redo it. The list under it shows which files are there ([x]) and which are missing.
- **Status line** at the bottom: what the GUI is doing now.

Long steps run in the background, so the window stays usable. Wait for the status line before pressing the next button.

## The order of work

| Step | Tab | What you get in `analysis/` |
|---|---|---|
| 1 | **Sync** | `final_sync_df.csv`, then `left_eye_data.csv` / `right_eye_data.csv` |
| 2 | **Verify** | checked ellipses, Kerr references (`self_kerr_refs.csv`) |
| 3 | **Kerr** | eye angles: `left/right_kerr_angle_<tag>.csv` and merged eye data |
| 4 | **Calibration** | `LR_pix_size.csv` (pixel size at the eye) |
| 5 | **Behavior** (optional) | `block_<NNN>_behavior_state.csv` |
| 6 | **Saccades** | `saccades/saccade_events.csv` and related files |
| 7 | **Data Exploration** | nothing; browse traces and video |
| — | **Sync-free** (optional) | ellipses and Kerr angles without the sync |

After **Kerr** the block is ready for Block Annotator and Event Explorer.

## Sync

Lines up the eye cameras, the arena camera and the Open Ephys recording on one timeline. The tab has five pages, listed on its left; go through them in order.

**1. Setup + Prepare**

- **Prepare data (eye + arena):** checks the videos and their timestamps. **Convert arena videos to .mp4…** if they are not .mp4 yet.
- **Parse OE events:** reads the TTL events from Open Ephys (or `parsed_events.csv`). **Manual TTL mapping…** if channels are unusual.
- **Extract brightness:** brightness of each eye video over time, used to find LED blinks. **Preview eye brightness traces** to check it.

**2. Arena grid + simple sync**

- **Build arena grid:** the 60 Hz master timeline.
- **Build simple sync:** gives every eye frame its Open Ephys time and aligns both eyes automatically. It measures each eye camera's delay from the LED blinks and removes it. It stops if the left and right camera signals are crossed; exchange them in **Manual TTL mapping…** and build again.

**3. Shift correction + insertion**

- The box shows what was measured for each eye: the delay in ms, how many blinks it rests on, and how well they agree. Lines with **!** need your attention.
- **Check in the plot (browser):** the dark dips should sit on the green bands (LEDs off). A few ms beside is normal, because the camera reads the picture from top to bottom.
- If they do not fit, move the sliders in the plot until they do, type the same numbers into **Move left/right eye by** and press **Apply shifts by hand**. Positive is later.
- **Align automatically** starts afresh and undoes what you did by hand.
- **Frame insertion (advanced)** adds duplicated frames where the camera dropped some. Use it only when you can trace a drift to dropped frames.

**4. Final merge + verify + export**

- **Build final sync df** → **Verify final df** (match percentages) → **Export final_sync_df.csv**.
- The export also writes `analysis/frame_times/`: every frame of each eye video and of the arena video with its own Open Ephys time, and `alignment.json` with how the eyes were aligned. An earlier folder is moved aside.
- The box also says how the arena pictures were timed (the end of each camera pulse plus half the exposure) and whether that fits the LED blinks seen by the top camera. Lines with **!** need your attention: look at them before using arena times.

**5. DLC + jitter + finalize**

1. **Read DLC + fit ellipses:** reads the DeepLabCut CSVs and fits a pupil ellipse per frame. **Likelihood histogram…** helps choose the confidence threshold.
2. **Compute jitter report:** measures camera drift (slow).
3. **Correct jitter & catalog LED blinks:** corrects drift and lists blink periods as noise (it does not delete data).
4. **Apply selected noise to eye data…:** blanks the noise categories you choose.
5. **Preview outliers** → **Apply removal:** blanks frames whose ellipse jumps.
6. **Finalize & export eye data:** writes `left_eye_data.csv` and `right_eye_data.csv`.

## Verify

Look at the fitted ellipses over the eye video before computing angles.

- **Play / Pause, Bwd / Fwd 1 min** and the slider move through the video. **Reset zoom** if you get lost.
- **Kerr reference:** click the eye's reference point. Kerr angles are measured from it, so set it for both eyes. It is saved to `self_kerr_refs.csv`.
- **Pupil perimeter (optional):** draw around frames with a bad fit and **Commit bad datapoints**; they become noise periods.
- **Image filters** (contrast, saturation, gamma) only change what you see, never the data. **Reset filters** to go back.
- **Measure ROI** gives a width and height in pixels.
- **Save & export (both eyes)** writes the corrected eye data. **Promote current version to main** makes the version you are viewing the one later tabs use.

## Kerr

Computes eye angles (`k_phi`, `k_theta`) from the ellipses and the Kerr reference.

1. Choose a **name_tag**: it is part of every file name, so runs with different settings don't overwrite each other.
2. Optional: **Exclude noise epochs** to blank the noise categories you tick. This happens in memory only; the eye data files are not changed.
3. **Calculate Kerr angles**, then **Export merged eye data**.

**Run calculate + export for all blocks** does both steps for every loaded block.

## Calibration

Finds the size of one pixel at the eye, in millimetres, for each eye: `LR_pix_size.csv`. Pupil size and jitter need it.

- **Launch landmark ROI tool:** mark a landmark of known size on the eye image.
- Or type known values and **Save manual calibration**.
- **Refresh** reloads what is saved.

## Behavior

Turns head movement (accelerometer) into behavioural states.

1. Optional: choose an **Accelerometer calibration** file with **Browse…**. Without it, built-in defaults are used and the terminal says so.
2. **Load lizMov.mat** if the block has one, or **Compute lizMov (Python)** from the Open Ephys recording.
3. **Compute rolling average**, adjust the thresholds and watch the plot.
4. **Export behavior state.**

## Saccades

Finds rapid eye movements in the Kerr angles. Needs Kerr first.

1. **Velocity trace & threshold:** **Load eye traces** and set the velocity threshold while looking at 100 s windows. **Open video window** shows the eye at the same moment.
2. **Detect & statistics:** **Run saccade detection** on the whole block, or **Load existing**.
3. **Finalize:** **Save saccades to analysis/saccades/**.

## Data Exploration

Browse every trace of the finished block on one timeline, next to the videos. **Open video window** to watch them. **Cache videos locally** copies videos from a network drive to this computer, so scrolling is smooth.

## Sync-free

An optional route that fits ellipses and Kerr angles straight from the eye video, without `final_sync_df.csv`. Useful for a quick look at a block before syncing it, or when sync isn't possible.

**Run ellipses (both eyes)** → correct what looks wrong → **Save draft corrections** → **Finalize (both eyes)**.

## Several blocks at once

Open the GUI with several blocks (`--block 015,016,017`, or **Add block(s)…** in the top bar). Then:

- **Sync tab → Run for all blocks** runs one long step on every block, one after another.
- **Kerr tab → Run calculate + export for all blocks** does the same for Kerr.

Each block must already have what that step needs (for example, DLC needs `final_sync_df.csv`). **Cancel batch** stops after the current block.

## Your settings

The GUI remembers the last experiment, animal, block and stage settings in `preproc_gui_config.yaml`. That file is in the repository's `configs/` folder, unless you chose another folder.

- **File → Open GUI config folder…** shows it.
- **File → Change GUI config folder…** uses another one (also `--output` or the `PETS_PREPROC_OUTPUT` variable).
- Settings are saved when you close the window.

## When something goes wrong

- **A tab has a red dot:** an earlier stage changed after this one ran. Re-run this tab.
- **"Discovery failed" or no blocks found:** the folders must be `animal/yyyy_mm_dd/block_NNN`, and `--experiment-path` is the folder that contains the animal folder.
- **A button says a file is missing:** run the earlier tab that makes it (see *The order of work*).
- **lizMov.mat not found:** use **Compute lizMov (Python)** in Behavior.
- **The window is busy:** watch the status line, and the terminal for details.
- **This help window:** close it with **Close** or Esc. You can resize it, and the GUI stays usable while it is open.

The full documentation is in the repository: `docs/preprocessing.md` (folder layout, file formats) and `README.md`.
