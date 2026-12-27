# New saccade detector

A new detector, beside the old one, that finds every eye movement in a block, names its kind and says why. Built in stages on the branch `new-saccade-detector`. The old detector is never changed. In progress.

## Stage 1: safe start (2026-12-27)
`tests/test_old_saccade_detector_unchanged.py` checks that the old detector gives exactly what it gave before this work: every value of every column on the two sample blocks (2,889 and 1,186 events), and a made-up trace that needs no data.

- `tests/data/old_saccade_detector_fingerprint.json` holds counts and hashes only, because this repository is public. The full tables are saved beside it in `outputs/old_detector_baseline/`, which git ignores; `tests/old_detector_fingerprint.py` makes both.
- The hashes are exact, and were made on a Mac. Another kind of computer may round the last digit differently and fail without a real change.

## Running it
PETS may be installed from another folder, so point Python at this one:

```bash
PYTHONPATH=$PWD:$PWD/src python -m pytest -q tests/test_old_saccade_detector_unchanged.py
```

The sample blocks are read from `~/sample_data`, or from `PETS_SAMPLE_DATA`.
