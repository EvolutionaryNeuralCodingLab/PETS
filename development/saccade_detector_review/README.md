# How the saccade detector works, how it breaks, and what to do about it

2026-12-24. Sample blocks PV_288 block 011 (13 min) and PV_143 block 001 (20 min), settings from `configs/analysis_params.yaml`. **The PETS detector is unchanged**; everything here is a prototype. All counts are saccades per minute **per eye**.

> **Corrected 2026-12-27.** Nimrod objected that the drift back is a real eye movement, and the data agrees. On PV_288 the jump goes *with* the head and the drift back goes *against* it, and head rotation predicts 68 to 87% of the drift back (`drift_back.py`, `head_link.py`). It is not a false count. "Inflated" below holds only if "saccade" means the jump alone. What is wrong with the count is bad tracking, missing sizes and lost jumps; the rest is several kinds of movement under one name. The way forward is a detector that finds and names every kind: `live/data-analysis/drafts/eye-movement-detector/` in Nimrod's Channels.

## The answer
Yes, the count is inflated. With the rules proposed below:

| | Now | Proposed | Proposed, reasonable settings | Too high by |
|---|---|---|---|---|
| PV_288 | 111 | 48 | 40 to 55 | 2.3 times (2.0 to 2.8) |
| PV_143 | 29 | 17 | 15 to 18 | 1.7 times (1.6 to 2.0) |

- **Certain (code faults).** About 10% of marks on PV_288 and 8% on PV_143 are wrong under any definition: no size, or an extra mark holding only the slow frame after a jump. The same faults also **drop** jumps: 15 and 5 fast stretches a minute get no mark (1.3 and 0.9 of them are 2° or larger). Repairing only the faults makes the count go **up**, to 134 and 35.
- **Strongly supported (the return is not a new saccade).** This is the main cause. Alone, with no tracking checks, it brings the count to 67 and 21.
- **Tracking.** The rest, down to 48 and 17, is set aside because tracking was lost or jumped. Those may include real saccades we cannot measure.
- **Depends on your definition.** Of the proposed events, the eye clearly *stays* at a new position in 18 and 8 a minute, goes more than half way back in 21 and 6, and cannot be judged in 10 and 3. If only a lasting change of gaze is a saccade, the count is 18 to 27 and 8 to 11.

## How the detector works (`analysis/saccade_events.py`)
1. Eye angle per frame (`k_phi`, `k_theta`), about 60 frames a second.
2. Speed = distance moved since the previous frame. A frame is fast above 0.8° per frame (about 48°/s).
3. Fast frames in a row form a stretch. **The first slow frame after it is added.**
4. Wherever direction turns by more than 90°, the stretch is cut, and each piece becomes its own event.
5. A piece is dropped if it has under 2 rows, or moved under 0.5° from its first row to its last.
6. Each eye is done alone. Left and right events are then paired if they start within 34 ms.

`param_tune.detect_eye` and `saccade_export.detect_block_saccades` only pass settings in, and add head movement and the pairing. A copy of the rule written from scratch (`recheck.py`) gives the same 4,075 events.

**Was there not a minimum gap of 2 samples?** No. `min_subsaccade_samples: 2` is a minimum *length*. Pieces of a cut stretch touch each other, and two stretches can be one frame apart. The length rule never rejects a stretch either, because of the slow frame added in step 3.

## How it breaks
| When | What happens | How often per minute (PV_288, PV_143) | Example |
|---|---|---|---|
| The eye jumps and drifts back | The way back is a second event, sometimes a third | 37, 8 returns | 2, 3 |
| Speed dips below 0.8 for one frame | One movement becomes two | 10, 1.4 | |
| The jump lasts one frame | Size is measured from *after* it, so only the next slow step counts. If that is under 0.5° the jump is lost | 15, 5 lost, mostly small | 4 |
| Any jump | The first fast step is missing from the size | every event | 5 |
| Tracking is lost right after | Size is empty (NaN), and empty passes the size check | 6, 1.3 | 6 |
| Lids, squinting, tracker jumps | Tracker movement counts as eye movement | 37, 8 pieces set aside | 6, 7 |

![examples](examples.png)

## Why the return is not a new saccade
![evidence](evidence.png)

- **Left:** straight after a movement, the next one goes back and is slower 64 to 70% of the time. From about 150 ms on, this falls to roughly 10 to 35%, the level of unrelated movements. Both animals give about **100 ms**. That number comes from the traces, not from me.
- **Middle:** after an isolated jump the eye drifts smoothly back, and settles in 200 to 300 ms, keeping about 40% (PV_288) or 60% (PV_143) of the jump.
- **Right:** the count falls steeply up to 50 to 100 ms, then flattens.

The return is real eye movement: on PV_288 the pupil found straight from the video agrees in 96 to 97% of returns. What causes it is not settled. Pulling the eye into the socket shifts the pupil in the image and would look like rotation; it is known from blinks in other animals ([Kirchner et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8751851)). I did not test this.

Whether small movements right after a saccade belong to it is a known problem in human work too; [Nyström and Holmqvist 2010](https://lup.lub.lu.se/record/1552596) say to decide it openly, because it changes the results. I found no published rate for lizards to compare with.

## Can false events be detected automatically?
Yes, by type, with a reason attached and nothing deleted:

| Flag | Test | How sure |
|---|---|---|
| No size | position missing at either end | certain |
| Lost tracking | missing frame beside it, or in the 100 ms before | certain that it cannot be measured |
| Pupil size jump | diameter changes over 8% in one frame | likely |
| One-frame spike | over half undone in the next frame | likely |
| Return | goes back, slower, within 100 ms | sound for the total; any single one may be a real saccade |
| Same movement | weaker, touching or within 100 ms | as above |

## The fixes, ranked
Each is added alone to the corrected size rule (134 and 35), so the effects overlap and do not add up.

1. **Measure from the frame before the jump to the last fast frame, and require a real size.** A plain bug fix. Recovers lost jumps and corrects every size. Count: 111 to 134, 29 to 35. **Only sensible together with 2.**
2. **One saccade per speed peak:** within 100 ms the strongest movement is the saccade, and weaker ones belong to it. Count: 134 to 73, 35 to 22. The largest effect.
3. **Tracking checks** (the flags above, plus speed per *video* frame, since about 1 video frame in 25 is skipped). Count: 134 to 95, 35 to 26.
4. **Label each saccade "held" or "went back".** Does not change the count; lets each analysis choose.
5. **Pair the eyes on all movements, including those set aside.** With today's pairing the stricter detector would find *more* one-eye events (44% and 30%). Asking instead whether the other eye was tracked and truly had no overlapping movement gives 16% and 11%.

Recommendation: 1 to 5 together, as a new method beside the old one, so the paper still reproduces.

## How much the settings matter
Proposed count when one setting changes:

| Setting (proposed) | Range tried | PV_288 | PV_143 |
|---|---|---|---|
| Speed threshold (0.8°/frame) | 0.6 to 1.5 | 66 to 39 | 19 to 14 |
| Settling time (100 ms) | 50 to 200 | 53 to 43 | 18 to 15 |
| Smallest size (0.5°) | 0.5 to 2 | 48 to 37 | 17 to 13 |
| Turn angle (90°) | 45 to 150 | 52 to 43 | 18 to 16 |
| Pupil size jump (8%) | 3% to off | 46 to 49 | 16 to 17 |
| Frames checked beside a gap (1) | 0 to 5 | 50 to 46 | 17 to 16 |
| "Held" means keeping (50%) | 25 to 75% | 25 to 12 held | 10 to 5 held |

The speed threshold matters most. 0.8 is above six times the tracking noise in both animals (0.56 and 0.69 on PV_288, 0.27 and 0.23 on PV_143), so noise is not the reason for the count. PV_143 could take a lower threshold, but the two animals would then not be comparable.

## What each check can and cannot prove
- **Known jumps added to quiet real recordings** (`simulate.py`, 400 per case). A jump that stays: the current detector misses about 1 in 10 and reports 64 to 67% of its size. A jump that returns fully: it counts 1.7 to 1.8. Proposed: 1.00 each time, 97 to 98% of the size. *Proves* the faults and that the repair works for jumps of that shape. *Cannot prove* real movements have that shape, or say how it does in busy stretches.
- **Two real jumps close together:** 100 ms apart, the proposal counts 1.6 to 1.7 instead of 2; from 150 ms, 2.0. This is the cost of rule 2.
- **Pupil straight from the video:** 94 to 99% agreement for kept events (PV_288 both eyes, PV_143 left). *Proves* the pupil moved in the image, not that it was a saccade. It fails on PV_143's right eye, so that eye is unchecked.
- **Size against peak speed:** a true saccade's speed should follow its size. The match rises from 0.76 to 0.94 and 0.68 to 0.85. Good sign for the sizes; partly expected, since both now use the same frames.
- **The other eye:** 56 to 70% of kept events start with one in the other eye (chance 2 to 5%). Supports real movement; a shared head jolt would do the same.

## Corrections to the earlier note
- "One per fast stretch: 68 and 23" counted only stretches that got a mark. All stretches: 83 and 28.
- "The minimum of 2 samples lets one fast frame pass" is half right: it passes only if the next slow step is 0.5° or more. Otherwise the jump is **lost**.
- "34 and 14 per movement" joined chains of any length, so it merges real saccades in busy stretches. 48 and 17 are better estimates.
- **The paper:** "28,146 events are 16,136 movements, 1.7 marks each" was too harsh. Rule 2 on its event table gives 18,500 to 22,200 (1.3 to 1.5 marks each). Its lost jumps, sizes and tracking need the raw blocks.
- PV_143's video check was called unusable. It works on the left eye and fails only on the right.

Confirmed: 111 and 29 per minute, events without size, the missing first step, and that noise is not the cause.

## Open
- Only two animals, one block each. The 100 ms should be checked on more blocks before it is fixed.
- Example 8 shows the hard case: in fast back-and-forth movement, the rule sets aside a 5° movement that may be its own saccade.

## Files
`noise.py`, `gaps3.py`, `kerr_ref.py` noise against the video, movements near gaps, and the effect of the Kerr reference point (results in the channel note `decisions.md`); `recheck.py` the current rule rebuilt; `pieces.py` time scale and drift; `proposed.py` the prototype; `compare.py` fixes and settings; `simulate.py` known jumps; `checks.py` eyes, video, paper table; `cases.py` finds examples; `figures.py` the two figures; `drift_back.py` and `head_link.py` the drift back against the head; `slow.py` and `slow2.py` the frames before a jump, slow movements, lost data (`slow2.py` was inconclusive: tracking jitter undoes itself, so shuffled steps are not a fair noise level); `classify.py` a trial sorting; `triage_page.html` and `page_data.py` make the triage page. Run from this folder; `checks.py` needs `../saccade_count_check/out/`. `out/` is ignored by git.
