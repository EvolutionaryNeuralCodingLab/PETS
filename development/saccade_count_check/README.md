# saccade_count_check

Why the angular saccade detector reports so many events (2026-12-24). In progress, on `ephys_analysis`. The detector itself is unchanged; the findings are in the lab's Data analysis channel (`drafts/saccade-count-check-2026-12-24.md`).

Run from this folder, after `mkdir -p out`, on the local sample blocks (`~/sample_data`, PV_288 block 011 and PV_143 block 001):

1. `dark_pupil.py <animal> <L|R>`: pupil and skin movement straight from the video, without DLC (about 80 s per eye).
2. `event_causes.py <animal>`: sorts every event by cause; needs step 1 for both eyes.
3. `one_eye_share.py`: one-eye events against the other eye, with a chance control; also on the paper's table. Needs step 2.
4. `size_first_step.py`, `head_lag.py` and `head_model.py` (PV_288 only), `figure.py`.
