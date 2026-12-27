#!/usr/bin/env python3
"""The figures shown at the 2026-12-07 progress report (slides 34-41), made 'useful' (docs/figures.md).

1. Redraw: runs the talk scripts unchanged, with the talk's commands, into a new scratch folder
   (``outputs/talk_2026_12_07_rerun_2026-12-15/``; refuses if it exists). Text is Arial embedded
   as Type 42, and every PNG is also saved as a PDF. Nothing in the talk's own outputs, the lab
   drive's record or the blocks is written.
2. Check: the counts and tables of the redraw must equal the record of the talk
   (``PV_210/_analysis/progress_report_2026-12-07/``). If any differ, nothing is published.
3. Publish: the nine deck figures go to ``PV_210/_analysis/figures/<figure_id>/`` as useful
   figures (PDF + PNG preview + log.md), with an index ``figures/README.md``. The record gets
   ``figure_states.md`` (a new file): which of its figures are useful, the rest provisional.

usage: python useful_figures_2026_12_15.py
"""
from __future__ import annotations

import csv
import json
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
from eye_tracking_system_tools.analysis import figure_state as FS  # noqa: E402

EXP = Path("/Volumes/Data/Nimrod/experiments/PV_210/_analysis")
REC = EXP / "progress_report_2026-12-07"
FIGS = EXP / "figures"
SCRATCH = REPO / "outputs/talk_2026_12_07_rerun_2026-12-15"
BLOCKS = ["013", "015", "016", "017", "018", "019"]
PY = "~/miniforge3/envs/eye_repo_mac/bin/python"

# ----------------------------------------------------------------------------- 1. redraw
SCRATCH.mkdir(parents=True, exist_ok=False)
FS.use_editable_fonts()
_savefig = Figure.savefig


def savefig_png_and_pdf(fig, path, *args, **kwargs):
    _savefig(fig, path, *args, **kwargs)
    path = Path(path)
    if path.suffix != ".png":
        return
    _savefig(fig, path.with_suffix(".pdf"), *args, **kwargs)
    for ax in fig.axes:  # the "difference" panel alone, as sent to Mark
        if ax.get_title().startswith("difference (mean"):
            fig.canvas.draw()
            box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
                fig.dpi_scale_trans.inverted()).padded(0.05)
            _savefig(fig, path.with_name(path.stem + "_difference.pdf"), bbox_inches=box)


Figure.savefig = savefig_png_and_pdf
import lfp_common as L  # noqa: E402

L.OUT = SCRATCH  # every talk script derives its output folder from this; the caches stay as they are

RUNS = [  # as in docs/progress_report_2026-12-07.md
    ("population_psth.py", [str(SCRATCH / "spikes"), "1"]),
    ("population_psth.py", [str(SCRATCH / "spikes"), "5"]),
    ("saccade_lfp_types.py", ["--channels", "17", "18", "--all-sizes"]),
    ("bug_appearance_lfp.py", ["--ch", "17"]),
    ("state_spectra.py", ["--ch", "17", "18"]),  # from the cached spectra, no --force
]
(SCRATCH / "spikes").mkdir()
for script, args in RUNS:
    print(f"== {script} {' '.join(args)}", flush=True)
    sys.argv = [script, *args]
    runpy.run_path(str(HERE / script), run_name="__main__")
Figure.savefig = _savefig

# ----------------------------------------------------------------------------- 2. check
CHECKS = ["spikes/summary_pm1s.json", "spikes/summary_pm5s.json",
          "lfp/saccade_types_bp1_40/summary_all.json",
          "bug_appearance_lfp/events_used_ch17.csv", "bug_appearance_lfp/catch_trials_events_ch17.csv",
          "spectral/epochs_summary.csv", "spectral/bands.csv"]


def same(a: Path, b: Path) -> bool:
    if a.suffix == ".json":
        return json.loads(a.read_text()) == json.loads(b.read_text())
    return a.read_text().strip().splitlines() == b.read_text().strip().splitlines()


bad = [c for c in CHECKS if not same(SCRATCH / c, REC / c)]
for c in CHECKS:
    print(f"{'same' if c not in bad else 'DIFFERENT'}: {c}")
if bad:
    sys.exit("The redraw does not match the record of the talk: nothing published.")

# ----------------------------------------------------------------------------- 3. publish
pm1 = json.loads((SCRATCH / "spikes/summary_pm1s.json").read_text())
pm5 = json.loads((SCRATCH / "spikes/summary_pm5s.json").read_text())
lfp_all = json.loads((SCRATCH / "lfp/saccade_types_bp1_40/summary_all.json").read_text())
n_bug = sum(1 for _ in open(SCRATCH / "bug_appearance_lfp/events_used_ch17.csv")) - 1
ep = list(csv.DictReader(open(SCRATCH / "spectral/epochs_summary.csv")))
bands = [r for r in csv.DictReader(open(SCRATCH / "spectral/bands.csv")) if r["ch"] == "17"]


def minutes(key, state):
    return round(sum(float(r["seconds"]) for r in ep
                     if r["state_def"] == key and r["state"] == state) / 60, 1)


def band_line(key):
    return "; ".join(f"{r['band']} {float(r['mean_db']):+.2f} dB (p={r['p']})"
                     for r in bands if r["state"] == key)


DATA = (
    "PV_210, day 3 (`2026_12_03`), blocks 013, 015, 016, 017, 018, 019 on the lab drive "
    "(`/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03/block_*`). 012 left out (no saccade "
    "table then); 014 left out (3.4 min, IMU malfunction).\n\n"
    "- time axis: `analysis/final_sync_df.csv` (`ms_axis` = Open Ephys sample / 20)\n"
    "- saccades: `analysis/saccades/saccade_events.csv`, bad detections dropped; a concurrent "
    "pair is one binocular event, L-only and R-only are their own groups\n")
LFP_SRC = ("- LFP: legacy `.continuous`, 32 channels, 20 kHz → 1 kHz (FIR anti-alias, "
           "`resample_poly`), cached in PETS `outputs/talk_2026_12_07/cache/lfp1k_<block>.npz`; "
           "channel numbers are Open Ephys numbers, not probe positions\n")
BUG_SRC = ("- bugs and strikes: `arena_videos/trials_data.csv`, `screen_touches.csv` → arena frame "
           "→ `ms_axis` (`event_clips.load_block_events`)\n")
SPK_SRC = ("- spikes: day-3 Kilosort 4 sort curated in Phy, `<Record Node>/spikeSorting/"
           "day_units_2026-12-07/`; the 7 units labelled `mua`, pooled\n")
EYE_SRC = ("- pupil: right eye `major_ax` (the left eye is on the old DLC model and noisier)\n")


def remake(cmd):
    return (f"As shown at the talk: `{cmd}` (PETS tag `progress-report-2026-12-07`; repo root, "
            f"`PY={PY}`).\n\nThis PDF: `$PY development/ephys_analysis/talk_figures/useful_figures_2026_12_15.py`, "
            "which reruns that command into a scratch folder with Arial text, checks the counts "
            "against the talk's record, and publishes here.\n")


def meta(slide, record, counts):
    return {"animal": "PV_210", "days": ["2026_12_03"], "blocks": BLOCKS,
            "shown": f"progress report 2026-12-07, slide {slide}",
            "record": str(REC / record), "counts": counts}


BUG = ("Bug appearance = `trial_start` in `trials_data.csv`. Per trial, the first saccade whose "
       "size is in its block's top 30% (all events of the block, a binocular pair counted once), "
       "with onset between the trial's start and end; trials without one are skipped.\n\n"
       "LFP: Butterworth 0.5–40 Hz, order 3, zero phase, on the whole block; each trial minus its "
       "mean from −5 to −1 s. Mean ± SEM over trials.\n")
PSTH = ("All saccades of the six blocks, bad detections dropped. Spikes flagged as LED / jolt "
        "artifacts (`spikes_in_artifact.npy`) dropped. 10 ms bins, Gaussian smoothing σ = 20 ms "
        "(2 bins), mean ± SEM over saccades.\n")
SPEC = ("States per block on a 100 ms grid. Saccade rate: events smoothed with a Gaussian "
        "σ = 1 s; quiet ≤ the block's 30th percentile, active ≥ its 70th, held > 3 s. Pupil: right "
        "`major_ax`, gaps ≤ 0.5 s filled, Gaussian σ = 0.5 s, z per block; small ≤ 30th, large ≥ "
        "70th, held > 3 s. Excluded: ±10 s around strikes, LFP gaps, and (saccade rate) stretches "
        "where either eye was not tracked (smoothed tracked fraction ≤ 0.9).\n\n"
        "Spectra: 2 s Hann windows, 1 s step, inside the epochs; a window is dropped when its peak "
        "exceeds 8 × the channel's robust SD. Per block the windows of a state are averaged; "
        "blocks are the n (6). Band tests: Wilcoxon over blocks.\n")

FIGURES = [
    ("pv210_d3_bug_first_large_saccade_lfp_ch17",
     "LFP ch 17 around the first large saccade after the bug appears",
     {"": "bug_appearance_lfp/bug_first_large_saccade_ch17"}, 35,
     "bug_appearance_lfp/bug_first_large_saccade_ch17.png", {"trials": n_bug},
     "Mean LFP of ch 17 from −5 to +20 s around the first large saccade after each bug appeared "
     "(top), and the mean spectrogram over trials in dB relative to each trial's 5 s before the bug "
     "(bottom). A strip marks, per trial, when the bug appeared and when the trial ended.",
     DATA + LFP_SRC + BUG_SRC,
     BUG + "\nSpectrogram: 1 s Hann windows, 0.1 s step, 2–150 Hz; each trial's log power in dB "
     "re its 5 s before the bug appeared (inter-trial interval).",
     "bug_appearance_lfp.py --ch 17"),
    ("pv210_d3_bug_first_large_saccade_lfp_ch17_spectrogram_of_mean",
     "LFP ch 17 after the bug appears: spectrogram of the mean",
     {"": "bug_appearance_lfp/bug_first_large_saccade_ch17_spectrogram_of_mean"}, 34,
     "bug_appearance_lfp/bug_first_large_saccade_ch17_spectrogram_of_mean.png", {"trials": n_bug},
     "As the figure above, but the spectrogram is of the mean LFP, in dB re −5 to −1 s.\n\n"
     "The deck (slide 34) showed an earlier render of this script (164 trials, before the 03:07 "
     "rerun on Dec 7); its picture is `as_shown_in_deck/slide34_image64.png` in the record. This "
     "PDF is the current script's version, the same as the record's PNG.",
     DATA + LFP_SRC + BUG_SRC,
     BUG + "\nSpectrogram of the mean LFP: 1 s Hann windows, 0.1 s step, 2–150 Hz.",
     "bug_appearance_lfp.py --ch 17"),
    ("pv210_d3_bug_first_large_saccade_lfp_ch17_zoom_pre2s",
     "LFP ch 17 around the first large saccade after the bug: zoom −2 to +1 s",
     {"": "bug_appearance_lfp/bug_first_large_saccade_ch17_zoom_pre2s"}, 36,
     "bug_appearance_lfp/bug_first_large_saccade_ch17_zoom_pre2s.png", {"trials": n_bug},
     "The same trials, −2 to +1 s around the saccade, with short spectrogram windows so the value "
     "at time t holds only t ± 125 ms.",
     DATA + LFP_SRC + BUG_SRC,
     BUG + "\nSpectrogram: 0.25 s Hann windows, 10 ms step.",
     "bug_appearance_lfp.py --ch 17"),
    ("pv210_d3_saccade_lfp_types_ch17_pm1s_all",
     "Saccade-triggered LFP ch 17 by saccade type, all sizes, ±1 s",
     {"": "lfp/saccade_types_bp1_40/ch17_saccade_types_pm1s_all"}, 37,
     "lfp/saccade_types_bp1_40/ch17_saccade_types_pm1s_all.png",
     {k.split("_", 2)[2]: v for k, v in lfp_all.items() if k.startswith("ch17_pm1s")},
     "Mean LFP of ch 17 around saccade onset for binocular, left-only (contralateral) and "
     "right-only (ipsilateral) saccades, ±1 s.",
     DATA + LFP_SRC + BUG_SRC,
     "Every saccade (all sizes), none within 10 s of a strike. Butterworth BP 1–40 Hz, order 3, "
     "zero phase, on the whole block; baseline = mean of −300 to −100 ms per trial; trials with "
     "SD > 5 × the median trial SD dropped. Mean ± SEM.",
     "saccade_lfp_types.py --channels 17 18 --all-sizes"),
    ("pv210_d3_saccade_psth_types_pm1s",
     "Saccade-triggered population rate by saccade type, ±1 s",
     {"": "spikes/saccade_types_pm1s"}, 38, "spikes/saccade_types_pm1s.png", pm1["n_by_type"],
     "Summed rate of the 7 MUA units around saccade onset, for binocular, left-only "
     "(contralateral) and right-only (ipsilateral) saccades, ±1 s. Sent to Mark as PNG; this is "
     "the PDF he asked for (2026-12-15).",
     DATA + SPK_SRC, PSTH, "population_psth.py outputs/talk_2026_12_07/spikes 1"),
    ("pv210_d3_saccade_psth_types_pm5s",
     "Saccade-triggered population rate by saccade type, ±5 s",
     {"": "spikes/saccade_types_pm5s"}, 38, "spikes/saccade_types_pm5s.png", pm5["n_by_type"],
     "As the ±1 s figure, over ±5 s.", DATA + SPK_SRC, PSTH,
     "population_psth.py outputs/talk_2026_12_07/spikes 5"),
    ("pv210_d3_spectral_states_definition_block016",
     "How the eye-defined states are found (block 016)",
     {"": "spectral/states_timeline_block016"}, 39, "spectral/report/fig1_state_definition_block016.png",
     {}, "Block 016: smoothed saccade rate (top) and right-pupil z (bottom) over time, the 30th / "
     "70th percentile thresholds, the quiet / active and small / large epochs, and the excluded "
     "stretches (grey).", DATA + EYE_SRC, SPEC, "state_spectra.py --ch 17 18 --force"),
    ("pv210_d3_spectral_saccade_states_ch17",
     "LFP spectrum ch 17, active vs quiet saccade-rate states",
     {"": "spectral/psd_saccade_ch17", "difference": "spectral/psd_saccade_ch17_difference.pdf"},
     40, "spectral/report/fig2_saccade_states_ch17.png",
     {"quiet_min": minutes("saccade", "low"), "active_min": minutes("saccade", "high"),
      "blocks": len(BLOCKS)},
     "Left: the ch 17 spectrum per state (thin = blocks, thick = mean). Middle: active vs quiet in "
     "dB, mean ± SEM over blocks (thin = blocks). Right: per band, dots = blocks.\n\n"
     "`_difference.pdf` is the middle panel alone: the crop sent to Mark, as a PDF (2026-12-15).\n\n"
     "Bands, ch 17: " + band_line("saccade") + ".",
     DATA + LFP_SRC + BUG_SRC, SPEC, "state_spectra.py --ch 17 18 --force"),
    ("pv210_d3_spectral_pupil_states_ch17",
     "LFP spectrum ch 17, large vs small pupil states",
     {"": "spectral/psd_pupil_ch17"}, 41, "spectral/report/fig3_pupil_states_ch17.png",
     {"small_min": minutes("pupil", "low"), "large_min": minutes("pupil", "high"),
      "blocks": len(BLOCKS)},
     "As the saccade-rate figure, for pupil states.\n\nBands, ch 17: " + band_line("pupil") + ".",
     DATA + LFP_SRC + BUG_SRC + EYE_SRC, SPEC, "state_spectra.py --ch 17 18 --force"),
]

index = []
for fid, title, parts, slide, record, counts, what, data, sel, cmd in FIGURES:
    files = {}
    for part, stem in parts.items():
        p = SCRATCH / stem
        files[part] = p if p.suffix == ".pdf" else p.with_suffix(".pdf")
        if part == "":
            files["preview"] = p.with_suffix(".png")
    FS.publish_useful(
        files, FIGS, fid, title=title, change="made useful from the 2026-12-07 talk figure",
        meta=meta(slide, record, counts),
        sections={"what it shows": what, "data sources": data, "selection and filters": sel,
                  "how to remake it": remake(f"$PY development/ephys_analysis/talk_figures/{cmd}")})
    index.append((fid, title, slide))
    print(f"useful: {FIGS / fid}")

(FIGS / "README.md").write_text(
    "# PV_210 figures\n\nEach folder is one figure; its `log.md` says its state and how it was "
    "made. States and rules: PETS `docs/figures.md`.\n\n| Figure | State | What | First shown |\n"
    "|---|---|---|---|\n" + "".join(
        f"| `{fid}` | {FS.state_of(FIGS / fid)} | {title} | talk 2026-12-07, slide {s} |\n"
        for fid, title, s in index), encoding="utf-8")

useful_of = {}  # record file -> figure id (the talk folder and the report hold the same picture)
for f in FIGURES:
    useful_of[f[4]] = f[0]
    useful_of[f[2][""] + ".png"] = f[0]
rows = sorted(p.relative_to(REC).as_posix() for p in REC.rglob("*")
              if p.suffix in (".png", ".pdf") and not p.name.startswith("._")
              and p.parts[len(REC.parts)] not in ("as_shown_in_deck", "clips"))
states = REC / "figure_states.md"
if not states.exists():
    states.write_text(
        "# States of the figures in this record (rules: PETS `docs/figures.md`)\n\n"
        "Set 2026-12-15. The files here are not changed: they stay the record of the talk.\n\n"
        "**Useful**: the figures the deck showed (slides 34–41). Their PDFs and logs are in "
        "`../figures/<figure id>/`.\n\n" + "".join(
            f"- `{r}` → `{fid}`\n" for r, fid in sorted(useful_of.items()) if (REC / r).exists())
        + "\n**Provisional**: everything else in this folder.\n\n" + "".join(
            f"- `{r}`\n" for r in rows if r not in useful_of)
        + "\n`as_shown_in_deck/` holds the deck's own pictures, and `clips/` videos: records, not "
        "figures.\n", encoding="utf-8")
print("done")
