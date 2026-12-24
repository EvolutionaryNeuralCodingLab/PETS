# Figures: states, format and reproducibility

Figures from this lab often end up in published work. This page says how a figure is kept so that
it can always be traced and redrawn, while day-to-day work stays quick. It follows the method of the
PLOS Biology reproduction suite (branch `plos-biology`, `figures/reproduction/`,
`analysis/plot_bundle.py`, `analysis/paper_mpl_style.py`, `publication/`).

Code: `eye_tracking_system_tools.analysis.figure_state` (states, logs, the overwrite guard) and
`eye_tracking_system_tools.analysis.paper_mpl_style` (the house style).

## Every figure has a state

| State | What it is | Format | Record | Overwrite |
|---|---|---|---|---|
| **provisional** | day-to-day drafts while iterating | anything (PNG is fine) | none required | freely |
| **useful** | a preliminary scientific result worth exploring further | vector PDF, editable text | `log.md` beside it | yes, in place, when data is added or something changes; the log keeps the history |
| **finalized** | the figure as it will be used (paper, poster, grant) | the full bundle below | the full bundle | **never by code**; only Nimrod deletes it |

- A figure is provisional unless Nimrod calls it useful or finalized. The AI may propose a state;
  Nimrod decides it.
- A figure moves provisional → useful → finalized. A finalized figure is never changed: further work
  starts a new figure id (`<id>_v2`).
- While a figure is provisional or useful it may be drawn straight from the recordings. Drawing only
  from saved data is required at finalization, not before.

## Where figures live

- One animal: `<experiments>/<animal>/_analysis/figures/<figure_id>/`.
- Several animals: `<experiments>/_figures/<figure_id>/`.
- Provisional figures stay wherever the work happens (a run folder, `outputs/`, scratch).
- `figures/README.md` in each of those places lists its figures with their state.
- `<figure_id>` is lowercase, says the animal or cohort, the day if one, and what is shown:
  `pv210_d3_saccade_psth_types_pm1s`.

## Useful

A folder `<figure_id>/` holding:

- `<figure_id>.pdf`: vector, fonts embedded as Type 42 (TrueType), Arial. Extra panels or crops
  are `<figure_id>_<part>.pdf`. A `.png` preview is optional.
- `log.md`: a header (state, title, animal, days, blocks, code repository and commit, whether the
  tree was clean, script and command, counts, history) and plain sections: what it shows, data
  sources, selection and filters, parameters, how to remake it.

Overwriting in place is allowed. Each overwrite adds a line to the history (date, commit, what
changed, the new counts), so the folder does not fill with near-identical plots.

Made with `figure_state.save_useful(fig, …)` or, for PDFs a script already wrote,
`figure_state.publish_useful({...}, …)`. Call `figure_state.use_editable_fonts()` *before*
drawing, so the text is Arial (it leaves sizes alone; `paper_mpl_style.apply_paper_style()` also
sets the paper's font sizes).

## Finalized

Everything a useful figure has, plus the PLOS bundle:

| File | Holds |
|---|---|
| `plots/*.pdf` | the figure at its final printed size, in the paper style |
| `metadata/<payload>.npz` or `.csv` (+ `.meta.yaml`) | exactly the numbers the drawing needs; the sidecar gives time, entry point, commit and counts |
| `metadata/params.yaml` | every parameter used |
| `metadata/cohort.yaml` | the animals and blocks, and the rule that chose them |
| `metadata/LOGIC.md` | in plain words what the figure shows and how it was computed |
| `caption.md` | the caption as it will be published |
| `replot.py` | redraws `plots/` from `metadata/` alone: no PETS install, no recordings |

Prefer `.npz` / `.csv` for payloads; pickles break across Python versions.

### The finalization step (only on Nimrod's word, one figure at a time)

1. Export the payload: the analysis code writes `metadata/` (data, params, cohort, LOGIC).
2. Redraw from the payload alone with `replot.py`, in the paper style, at final size, into `plots/`.
3. Verify: the counts and statistics from the redraw equal the ones in `log.md`; the redraw and
   the useful PDF are put side by side and checked by eye.
4. Nimrod looks and says it is final.
5. `log.md` gets `state: finalized`, the files are made read-only, the index is updated.

From then on `figure_state` refuses to write into the folder.

## Paper style (`paper_mpl_style`)

- Text: Arial, embedded as Type 42 (`pdf.fonttype = 42`) so it stays editable in Illustrator.
  Check: the PDF's fonts are `ArialMT`, `CIDFontType2`, never `Type3` or `DejaVuSans`.
- Size: the final printed size in inches (single column about 3.4 in, full width at most 7.5 in);
  text at least 8 pt at that size.
- Spines: black, ticks out, top and right hidden; no grid.
- Colours: Okabe–Ito for categories; fixed colours per eye (`TRACE_L`, `TRACE_R`); colour-blind-safe
  maps for heatmaps.
- Heatmaps: rasterize only the mesh or image (`rasterize_heatmap_collections`); axes and text stay
  vector.
- Legends and colourbars as their own PDF when the panel is composed later.
- For submission: the journal's format (PLOS: TIFF or EPS, 300–600 dpi, RGB). Check the journal's
  current guidelines when submitting.

## At publication

As in `publication/` on `plos-biology`:

- a source-data workbook built only from the finalized bundles (lab paths removed);
- a validation file: every n and statistic in the text, checked against the bundles;
- statistics that appear only in the text, listed with the code that makes them;
- licences (code MIT, data CC BY 4.0), `CITATION.cff`, a release tag and a Zenodo DOI.

## What this does not change

- Results still live with the data, and cross-block analysis runs still go to
  `<animal>/_analysis/<analysis>/<date>_<tag>/` with their `run_manifest.json`.
- Recordings and blocks are never written to.
- Outside finalized figures, nothing that is data is deleted: what is replaced is moved aside first.
  A useful figure's PDF is a drawing, not data, so it may be replaced in place.
