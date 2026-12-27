# New saccade detector

A new detector, beside the old one, that finds every eye movement in a block, names its kind and says why. Built in stages on the branch `new-saccade-detector`. The old detector is never changed. In progress.

## Stage 1: safe start (2026-12-27)
`tests/test_old_saccade_detector_unchanged.py` checks that the old detector gives exactly what it gave before this work: every value of every column on the two sample blocks (2,889 and 1,186 events), and a made-up trace that needs no data.

- `tests/data/old_saccade_detector_fingerprint.json` holds counts and hashes only, because this repository is public. The full tables are saved beside it in `outputs/old_detector_baseline/`, which git ignores; `tests/old_detector_fingerprint.py` makes both.
- The hashes are exact, and were made on a Mac. Another kind of computer may round the last digit differently and fail without a real change.

## Stage 2: finding movements (2026-12-27)
`src/eye_tracking_system_tools/analysis/eye_movements.py`, with its settings in `configs/eye_movements.yaml`. It finds and measures; it does not yet judge bad data or name kinds, so its counts include movements beside lost frames.

- **Real video time.** The eye cameras run at about 62.4 frames a second and the synced table has 60 rows a second, so one row in 25 steps over a video frame. Speed is therefore in degrees per second, with the frame time measured from each trace. The threshold is 48 deg/s (0.8 deg per 60 Hz frame).
- **Roles beyond the plan:** `dip`, the one slow frame a movement was joined over, and `slow`, a frame of a movement that never crosses the threshold.
- **Slow movements** are found on the net movement over 5 frames. Known drifts of 1.5 to 4 deg are found whole from 12 deg/s up on PV_288 and from 6 deg/s up on PV_143; slower ones are found in part or not at all.
- **An ending has no fixed length** (Nimrod, 2026-12-27): it lasts while the eye clearly keeps moving the same way. The start still looks back 2 frames at most. When one noisy frame breaks an ending, the rest is a slow movement of its own, marked `continues_last` (7 to 8% of fast movements).

## Stage 3: setting aside bad data (2026-12-27)
`set_aside` in the same file works on the finished table, so a limit can change without finding the movements again. Every movement gets a `quality` (`good`, `small`, `suspect`, `artifact`), a `reason`, and `counted`. Nothing is removed.

- **Bridged:** a single lost frame, crossed fast and within 60 deg of every moving frame beside it, stays inside its movement. The lost frame has role `missing` and no speed.
- **Near a gap is not the same as not real.** On PV_288 the video confirms 83 to 92% of fast movements set aside for a gap, about as many as of the good ones (92 to 94%); on PV_143's left eye 39% against 91%. The rule also takes about a quarter of the movements over 20 deg on PV_288.

## Stage 4: naming the kinds (2026-12-27)
`analysis/eye_movement_kinds.py` names each movement and says why; `analysis/head_turn.py` learns, for each eye, what the eye does to make up for a head turn. The link is learned only from slow eye movement, and each movement is judged with a link learned from other parts of the block. `find_and_name(left, right, head)` runs everything.

- Two limits the plan did not have: the head must turn at least 0.5 deg, and must explain at least a quarter of the movement's size. The second moves many movements between `compensation`, `unclear` and `slow drift`, so it is reported with every run of `name_kinds.py`.
- The link gets the direction right far above chance, but predicts only 27% of the slow movement it was not learned from. Trust the direction, not the size.

## Files
| File | What it does |
|---|---|
| `tests/test_eye_movements.py` | made-up traces with exact answers, and known movements in the quiet parts of the sample blocks |
| `tests/known_movements.py` | the longer table of the same, for any setting |
| `run_block.py` | both tables for a block, counts, the Kerr reference moved by 10 and 20 pixels, the check against the video |
| `examples.py` | three examples with every frame's role |
| `set_aside.py` | what is set aside and why, saccades broken on purpose, the check against the video |
| `bridged.py` | bridged saccades with their video frames |
| `name_kinds.py`, `kind_examples.py` | the kinds on one block with their checks; two examples of each |
| `kerr.py` | the angles with the Kerr reference moved |

## Running it
PETS may be installed from another folder, so point Python at this one:

```bash
PYTHONPATH=$PWD:$PWD/src python -m pytest -q tests/test_old_saccade_detector_unchanged.py tests/test_eye_movements.py tests/test_eye_movement_kinds.py
```

The sample blocks are read from `~/sample_data`, or from `PETS_SAMPLE_DATA`.
