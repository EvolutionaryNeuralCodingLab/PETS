# PETS (Personalized Eye Tracking System)

This repository supplements research work under review.

## Overview

This repository contains the 3D models and Fusion360 environment we use to define camera-eye geometry and create printable personalized eye-tracking headstages for various animals.  
It also holds the associated Raspberry Pi code for eye cameras, and provides tools for synchronizing eye-tracking videos with arena videos and electrophysiology recordings, preprocessing eye-tracking data, and reproducing figures from our research. 
The synchronization pipeline is designed to work with various recording formats, with Open Ephys provided as a reference implementation.

## Setup

### Prerequisites

- Python 3.10 or higher
- Conda (recommended) or pip

### Installation (recommended)

Two conda environments cover the full repository (notebooks, preprocessing, all GUIs):

| Platform | File | Env name |
|----------|------|----------|
| **Windows** | `environment_win.yml` | `eye_repo_win` |
| **Linux** | `environment_linux.yml` | `eye_repo_linux` |
| **macOS** | `environment_mac.yml` | `eye_repo_mac` |

**Windows:**

```powershell
conda env create -f environment_win.yml
conda activate eye_repo_win
pip install -e .
```

Or: `powershell -ExecutionPolicy Bypass -File scripts\setup_eye_repo_windows.ps1`

**Linux:**

```bash
conda env create -f environment_linux.yml
conda activate eye_repo_linux
```

(`environment_linux.yml` installs the package editable via pip; no separate `pip install` needed.)

Or: `bash scripts/setup_eye_repo_linux.sh`

**macOS:**

```bash
conda env create -f environment_mac.yml
conda activate eye_repo_mac
```

Or: `bash scripts/setup_eye_repo_mac.sh`

GUI dependencies use **pip** PyQt6 + headless OpenCV on Windows and macOS (avoids conda/pip OpenCV clashes and Linux-only system libs). Linux uses conda-forge PyQt and OpenCV.

### Verification

Run the smoke test to verify imports:

```bash
python examples/smoke_preprocessing_imports.py
```

## Opening the tools: `pets`

PETS has three GUIs: **Preprocess** (the Preprocessing GUI), **Annotate** (Block Annotator) and **Explore** (Event Explorer). One small window, the front door, opens any of them:

```bash
conda activate eye_repo_mac      # or eye_repo_win / eye_repo_linux
pets
```

(`python -m eye_tracking_system_tools.annotation` does the same.) Choose a block folder (`…/<animal>/<date>/block_NNN`) and press a tool: it opens in its own window with that block filled in. The front door remembers the last block. Its **Help** button explains the three tools in one screen. A tool that is not in your version of PETS yet shows greyed out.

If `pets` is not found, the environment was installed before the front door existed: run `pip install -e .` once in the PETS folder. Each tool can still be opened directly, as described below.

All three GUIs are built on one shared base, `annotation/shared/` (block loading, the video player, the Open Ephys reader, the eye-data finder). A GUI uses the base and never another GUI; `tests/test_gui_layers.py` checks this.

## Block Annotator GUI

Standalone PyQt6 app for synchronized review of arena + eye videos, Open Ephys traces, and event annotations on blocks with `analysis/final_sync_df.csv`.

### Install and launch

Use **`eye_repo_win`** (Windows), **`eye_repo_linux`** (Linux), or **`eye_repo_mac`** (macOS) — see [Setup](#installation-recommended).

```powershell
conda activate eye_repo_win
python -m eye_tracking_system_tools.annotation.block_annotator --block "D:\path\to\block_015" --output "D:\path\to\annotator_output"
```

Add `--dialog` to show the setup dialog. Optional env vars: `PETS_ANNOTATOR_BLOCK`, `PETS_ANNOTATOR_OUTPUT`.

Headless check (reads frames + builds QPixmap):

```powershell
python scripts/validate_block_annotator_load.py --block "D:\path\to\block_015" --output "D:\path\to\annotator_output"
```

On first run (dialog mode), pick an **output folder** (required). If `annotator_config.yaml` is missing there, a template is created with the default event types: `Screen strike`, `Prey detection`, `Prey capture`, `Blink`, `Noise`. A folder that already has a config keeps its own types (**Events → Edit event types → Use the defaults** switches). Then select a **block folder** containing `analysis/final_sync_df.csv`.

### Config (`annotator_config.yaml`)

```yaml
event_types:
  - Screen strike
  - Prey detection
  - Prey capture
  - Blink
  - Noise
default_range_half_width_ms: 100.0
playback_fps: 60.0
step_rows: 1
suggestions: {}      # the limits set in Events → Suggestions; empty = the defaults
```

### Per-block output JSON

Saved under the output folder as `{animal}_{date}_block_{num}_annotations.json` (date segment omitted when unknown). Schema version 1; each event has `timepoint_ms`, `start_ms`, `end_ms`, `range_half_width_ms`, frame IDs, and optional `note`. `source` says who found it: `by hand`, or the detector whose suggestion you accepted; `detector` then holds what was suggested, the settings and the time of the decision. Files from before these fields load as marked by hand.

Beside it, `{animal}_{date}_block_{num}_suggestions.json` keeps what you rejected and what still waits. Only accepted suggestions are events, so Event Explorer and the analysis never read an undecided one. The file is written at your first decision, not by looking.

Every mark, edit, delete and undo is saved right away; the bottom right of the window says **Saved**, or **NOT SAVED** with the reason (for example, the drive is gone). A file from before this session, or one that something else changed meanwhile, is first copied to `_superseded_<time>_annotator/` in the output folder. Changing the output folder to one that already has annotations for the block shows those; it does not write over them. Moving an event's start or end also moves its video frames, which Event Explorer reads.

### Controls

- **Videos:** the left eye on the left and the right eye on the right, above the arena. **Swap eyes** exchanges the two eyes on screen only; the data stay with their eye. Choose the arena camera above its video. Drag the lines between the parts to resize them.
- **Eye plots:** sideways and up-down angle (`k_phi`, `k_theta`) and pupil diameter of both eyes around the current moment. The angles appear after the Kerr step; + is right and + is down in the unmirrored eye video; the plot titles follow the mirroring you see.
- **View menu:** swap eyes, tracked pupil, eye plots and the time they cover, mirroring (the eye videos start mirrored up-down), largest video size, the Open Ephys trace, and **Back to the standard layout**. These choices and the layout are remembered for you, on your computer.
- **Timeline:** lanes for your events, suggestions, trials and touches, lost pupil (each eye), head moves and the saccade rate. Click to jump, drag to scrub, scroll to zoom, scroll sideways to move along. A lane without data is left out, and the line below says why. The saccade rate is **uncorrected** (the present detector counts too many): use it to find busy stretches, not for numbers.
- **Playing:** play forwards or backwards, step and jump buttons; speed 0.05×–4× (slow motion shows every row; fast-forward may skip rows).
- **Marking keys:** 1 to 9 mark that event type at the current moment, M the chosen type; I / O set the start / end of the selected one; T and a number change its type; Ctrl+Z / Cmd+Z undoes the last change or decision.
- **Moving keys:** Space (play/pause), R (backwards), Left / Right or `[` / `]` (one frame), Shift+Left / Right or `{` / `}` (jump), N / P (next / previous in the list), L (loop the selected one in slow motion). After typing in a field, press Enter to use the keys for the video again.
- **Help → How to use** is a short manual, and **Help → Keyboard shortcuts** lists every key.

### Suggestions

The annotator reads the block in the background and suggests moments. A accepts the selected one, X rejects it, and both go on to the next.

| Suggestion | Suggested as | Read from |
|---|---|---|
| Screen touch, hit or miss | Screen strike | `arena_videos/screen_touches.csv` |
| First head move after a bug appears | Prey detection (a guess: the head also moves without a bug) | `arena_videos/trials_data.csv` and `imu/` |
| Pupil lost | you choose, for example Blink or Noise, after A | `analysis/{left,right}_eye_data.csv` |
| Other head moves | only if switched on | `imu/` |

**Events → Suggestions** changes the limits and shows at once how many each gives. A decision stays when the limits change. Prey capture is never suggested. The detectors are in `annotation/block_annotator/detect.py`, without window code.

### Position QC review

**File → Open position QC review** (or `--qc-review <folder>`) steps through short stretches where the tracked pupil centre jumps and comes back, to keep, correct or remove each one. The folders it opens are made by `rerun_from_dlc` (`preprocessing/batch/`). A version of PETS without that module can review such a folder but not make one.

### Tests

```bash
pytest tests/test_block_annotator.py tests/test_block_annotator_safety.py tests/test_block_annotator_window.py tests/test_block_annotator_review.py tests/test_position_qc_review.py -q
```

## Event Explorer GUI

Second-stage PyQt6 app for browsing Block Annotator `*_annotations.json` events, inspecting time-aligned eye and EP traces (±ms window around `timepoint_ms = 0`), multi-trial averages, and NPZ export. No video here: double-click an event (or **File → Open in Block Annotator**) to see it in Block Annotator, then **File → Read the annotation files again** to take in what you changed. The **Source** filter shows what was marked by hand or came from one detector.

### Install and launch

Same env as the Block Annotator (`eye_repo_win` / `eye_repo_linux`):

```powershell
conda activate eye_repo_win
python -m eye_tracking_system_tools.annotation.event_explorer --help
```

```powershell
python -m eye_tracking_system_tools.annotation.event_explorer --json _annotator_out\PV_106_2025_09_04_block_015_annotations.json
```

Optional CLI: `--json PATH` (repeatable), `--json-list PATH`, `--scan-dir ROOT` (repeatable). With no args, the app opens and prompts **Add sources…** (JSON files, folders, recursive scan).

### Session file (`*.explorer_session.json`)

Manual **File → Save session**. Stores catalog sources, block path remap table, visible columns, ±window ms, stream toggles, OE HS channel list, normalization mode, and optional column overrides (`pupil_column`, `l_degrees_column`, `r_degrees_column`). On exit, if the session changed, you are prompted to save.

### Export

**File → Export selection** writes `explorer_export_{timestamp}.npz` and a sidecar `.json` (provenance, alignment, load-log excerpt) to a folder you choose.

### Load log

The **Load log** dock and an auto-written `explorer_load_{timestamp}.log` record eye CSV candidate lists, newest-file choice, frame vs `ms_axis` fallback, stale-sync decisions, and remap actions.

### Tests

```bash
pytest tests/test_event_explorer.py -q
```

## Preprocessing GUI

Tabbed PyQt6 app that runs the five preprocessing notebooks (sync, verify, Kerr, behavior,
optional sync-free) on a `block_xxx/` folder. Replaces interactive notebook cells with native
widgets (pyqtgraph plots, ellipse verifier, manual TTL dialog).

### Launch

```powershell
conda activate eye_repo_win
python -m eye_tracking_system_tools.annotation.preprocessing_gui `
  --experiment-path D:\path\to\experiment --animal PV_106 --block 015
```

Add `--dialog` to pick experiment/animal/blocks interactively. Config persists as
`preproc_gui_config.yaml` in your chosen output folder.

### Tutorial — full block preprocessing for downstream analysis

**Prerequisites:** a `block_xxx/` folder with arena + eye videos, `oe_files/` (or
`parsed_events.csv`), and DeepLabCut CSVs in each eye folder (`eye_videos/LE/...`,
`eye_videos/RE/...`). See [Required Data Structure](#required-data-structure) below.

| Step | Tab | Action | You get |
|------|-----|--------|---------|
| 1 | **Sync** | Prepare data → parse OE events → extract brightness → build arena grid → simple sync → (optional Bokeh shift plot) apply shifts → build final sync → verify → export | `final_sync_df.csv` |
| 2 | **Sync** | Read DLC + fit ellipses → jitter report → correct jitter & LED blinks → preview/remove outliers → finalize eye data | `left_eye_data.csv`, `right_eye_data.csv` |
| 3 | **Verify** | Review ellipses on both videos, click Kerr refs, **Save & export (both eyes)** | `self_kerr_refs.csv`, corrected eye CSVs |
| 4 | **Kerr** | Set `name_tag` (e.g. `raw_verified`) → Calculate → Export merged | `left/right_kerr_angle_<tag>.csv`, `left/right_eye_data_<tag>.csv` |
| 5 | **Behavior** *(optional)* | Requires `lizMov.mat` from MATLAB `getLizMovement` | `block_<NNN>_behavior_state.csv` |
| 6 | **Sync-free** *(optional alternate path)* | Run ellipses → verify → **Finalize** | Per eye: `*_eye_data.csv`, `*_kerr_refs.csv`, `*_meta.json`; optional `analysis/*_timeline.csv` |

After step 4 you typically have everything needed for **Block Annotator** and **Event Explorer**
(`final_sync_df.csv` + Kerr-annotated eye data). Behavior adds movement state segments.
Sync-free is an alternate ellipse/Kerr path tied to raw eye videos.

**Reference sample blocks:**

- Sync / verify / Kerr: `PV_106 / 2025_09_04 / block_015`
- Behavior (`lizMov.mat`): `PV_126 / 2024_07_18 / block_006`

### Tests

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
pytest tests/test_preprocessing_gui_*.py -q
python scripts/validate_preprocessing_gui_load.py `
  --experiment-path D:\sample_data_for_eye_repo --animal PV_106 --block 015
```

## Project Structure

```
src/eye_tracking_system_tools/
├── annotation/          # The GUIs: launcher.py (the front door, `pets`), shared/ (their common base),
│                        # preprocessing_gui/, block_annotator/, event_explorer/
├── ephys_analysis/      # Readers for arena events and the head sensor (Block Annotator's suggestions use them)
├── preprocessing/       # Data synchronization and preprocessing
│   ├── block_synchronization.ipynb
│   ├── data_verification.ipynb
│   ├── kerr_degree_conversion.ipynb
│   ├── add_accelerometer_state_annotations.ipynb
│   ├── lfp_led_validation.ipynb   # LED-based LFP alignment verification
│   ├── BlockSync_class.py
│   ├── OERecording.py             # Open Ephys continuous data access (standalone)
│   └── ...
├── analysis_pipelines/   # Downstream analysis (electrophysiology under development)
│   ├── saccade_collection_pipeline.ipynb
│   └── saccade_lfp_average_pipeline.ipynb
├── figures/             # Figure reproduction scripts
├── raspberry_pi/        # Raspberry Pi video capture utilities
└── utils/               # General utilities
    ├── 3D_printing_files/  # 3D printing files and virtual fitting guide
    └── meshroom_pipeline_template.mg
```

## Electrophysiology (under development)

Open Ephys integration and LFP-related workflows are **still under development**. The following are available on feature branches but APIs and pipelines may change:

- **Standalone Open Ephys access**: `OERecording` in `preprocessing/OERecording.py` reads `.continuous` and events without MATLAB; `get_data(..., convert_microvolts=True)` returns data in µV.
- **LED-based LFP verification**: `preprocessing/lfp_led_validation.ipynb` checks temporal alignment of LFP to LED events.
- **Analysis pipelines**: `analysis_pipelines/saccade_collection_pipeline.ipynb` and `saccade_lfp_average_pipeline.ipynb` for saccade collection and saccade-triggered LFP averages.

See `src/eye_tracking_system_tools/preprocessing/README.md` for preprocessing details and `src/eye_tracking_system_tools/analysis_pipelines/` for pipeline notebooks.

## Usage

### Figure Reproduction

The figure reproduction scripts are straightforward to use. Each script in `src/eye_tracking_system_tools/figures/reproduction/main_figures/` can be run directly to reproduce the corresponding paper figure.

**Example:**
```bash
cd src/eye_tracking_system_tools/figures/reproduction/main_figures/Fig_1_e
python figure_1e.py
```

### Data Preprocessing and Synchronization

The preprocessing module requires data organized in a specific folder structure that matches the `BlockSync` class expectations.

#### Required Data Structure

The `BlockSync` class expects the following folder structure:

```
path_to_animal_folder/
└── animal_call/
    └── experiment_date/  (format: yyyy_mm_dd, or None for no date paradigm)
        └── block_xxx/
            ├── arena_videos/          # External arena video outputs
            ├── eye_videos/
            │   ├── LE/                 # Left eye videos
            │   │   └── video_folder/
            │   │       ├── video.h264  # Video file
            │   │       ├── video.mp4   # Video file (optional)
            │   │       ├── DLC_analysis_file.csv  # DeepLabCut pupil annotations
            │   │       └── timestamps.csv         # Video timestamps
            │   └── RE/                 # Right eye videos
            │       └── video_folder/
            │           ├── video.h264
            │           ├── video.mp4
            │           ├── DLC_analysis_file.csv
            │           └── timestamps.csv
            ├── oe_files/               # Open Ephys recordings (or custom format)
            │   └── experiment_datetime/  # e.g., "PV106_IMU_trial4_prey_2025-09-04_13-24-17"
            │       ├── Record Node XXX/   # e.g., "Record Node 106" (contains actual recording files)
            │       │   ├── settings.xml    # Recording settings
            │       │   ├── structure.openephys  # Structure file (Open Ephys 0.6+)
            │       │   ├── *.continuous    # Continuous channel files (e.g., 104_RhythmData_CH1.continuous)
            │       │   ├── *.events        # Event files (e.g., all_channels.events, 104_RhythmData.events)
            │       │   └── *.timestamps    # Timestamp files (if present)
            │       ├── events.csv         # Event data (auto-generated by BlockSync from .events file)
            │       └── parsed_events.csv   # Parsed TTL events (auto-generated by BlockSync)
            └── analysis/               # Output directory (initially empty)
```

#### Pupil Annotations

**Important:** This repository does not provide the pupil annotation model. Users must provide their own pupil annotations that adhere to the DeepLabCut `.csv` export format, with one annotation file per eye video.

If you use a different pupil annotation method, you can work around this requirement by converting your annotations to match the DeepLabCut format, or by modifying the preprocessing code to accept your format.

#### Synchronization Pipeline

**Basic Usage:**

```python
from eye_tracking_system_tools.preprocessing import BlockSync

# Initialize block synchronization
block = BlockSync(
    animal_call="animal_name",
    experiment_date="yyyy_mm_dd",  # or None for no date paradigm
    block_num="001",
    path_to_animal_folder="/path/to/data",
    channeldict=None  # Optional: custom channel mapping
)

# Parse synchronization events
block.parse_open_ephys_events()

# Run synchronization
block.synchronize_block()
```

**Open Ephys Integration:**

The `OERecording` class can work in two modes:
1. **Standalone mode (default)**: Automatically extracts metadata directly from Open Ephys recording files (`.continuous`, `.events`, `settings.xml`). No external dependencies required.
2. **Legacy mode**: Can load metadata from MATLAB-generated `.mat` files for backward compatibility with existing workflows.

The standalone mode eliminates the need for MATLAB preprocessing, making the pipeline fully self-contained within this repository.

**Custom Synchronization Paradigms:**

The synchronization pipeline is not limited to Open Ephys recording formats. While Open Ephys is provided as a reference implementation, users can parse their own synchronization paradigm by creating a `parsed_events.csv` file that matches the expected format.

The `parsed_events.csv` file should be a pandas DataFrame (saved as CSV) with the following structure:

- **Timestamp columns:** One column per synchronization channel containing timestamps (e.g., `Arena_TTL`, `L_eye_TTL`, `R_eye_TTL`)
- **Frame columns:** Corresponding frame number columns with `_frame` suffix (e.g., `Arena_TTL_frame`, `L_eye_TTL_frame`, `R_eye_TTL_frame`)

To use a custom synchronization paradigm:

1. Create your `parsed_events.csv` file in the `oe_files/experiment_datetime/` directory
2. Ensure it follows the format described above
3. The `BlockSync` class will automatically detect and use this file if it exists

For detailed examples and usage, see `src/eye_tracking_system_tools/preprocessing/block_synchronization.ipynb`.


