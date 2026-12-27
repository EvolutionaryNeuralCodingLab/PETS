// 5-slide deck of the spectral-state report (PV_210 day 3), for the 2026-12-07 talk.
// Run (from the PETS repo): NODE_PATH=<folder with node_modules/pptxgenjs> SKILL=<pptx skill dir> REPORT=outputs/talk_2026_12_07/spectral/report node development/talk_figures/make_spectral_deck.js
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");
const sizeOf = (f) => {
  const b = require("fs").readFileSync(f);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
};

const R = process.env.REPORT;
const THEME = {
  name: "Spectral states",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "3A4A52", lt2: "EEF1F2",
    accent1: "D9822B", accent2: "5B8DB8", accent3: "7B3294", accent4: "2C5F2D",
    accent5: "8C8C8C", accent6: "B85042", hlink: "2B6CB0", folHlink: "6D2E46",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Eye-defined states in the LFP spectrum, PV_210 day 3";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Figure",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.33, h: 0.75,
        fontSize: 28, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.5, y: 1.08, w: 12.33, h: 0.5,
        fontSize: 16, color: C.text2, valign: "top", margin: 0 }, text: "" } },
    { text: { text: "PV_210, day 3 (2026-12-03), blocks 013, 015–019",
        options: { x: 0.5, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: "8C8C8C", margin: 0 } } },
  ],
  slideNumber: { x: 12.33, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: "8C8C8C", align: "right" },
});

const SLIDES = [
  {
    img: "fig1_state_definition_block016.png",
    title: "Defining states from the eyes alone",
    sub: "Bottom 30% vs top 30% of each block, held for more than 3 s",
    notes:
`What the plot shows: one whole block (016, 31 min).
Top: saccade rate (black), smoothed with a 1 s Gaussian; one grey tick per saccade event (a concurrent pair counts once). Dashed lines are the block's 30th percentile (blue) and 70th percentile (orange). Blue spans are QUIET epochs (rate at or below the 30th percentile), orange spans are ACTIVE epochs (at or above the 70th), each kept only if it lasts more than 3 s. Grey is excluded time: 10 s around each strike, and stretches where either eye lost tracking (otherwise lost tracking would look like "no saccades").
Bottom: the right-eye pupil diameter, z-scored per block and smoothed (0.5 s), with SMALL-pupil (blue) and LARGE-pupil (orange) epochs defined the same way. The right eye is used because the left pupil is noisy on the old DLC model.

How to say it: the states come only from the eyes; the LFP is never used to define them.

Numbers: over the 6 blocks, quiet 50 min, active 40 min, small pupil 48 min, large pupil 48 min. The 30th percentile of saccade rate is about zero in every block, so "quiet" means no saccade for several seconds.

Caveat: in this block active and large-pupil periods sit mostly in the second half, but that is not true in general (blocks 015, 017, 018 and 019 lean the other way), so the states are not one early-vs-late split.`,
  },
  {
    img: "fig2_saccade_states_ch17.png",
    title: "Active periods carry more fast LFP power",
    sub: "Saccade-rate states, ch 17, first pass (2 s windows, no controls)",
    notes:
`What the plot shows: channel 17 (the channel with the clearest saccade-triggered LFP).
Left: the LFP power spectrum in quiet (blue) and active (orange) periods. Thin lines are the 6 blocks, thick lines their (geometric) mean. 2 s Hann windows inside each epoch, 1 s step; windows with a peak above 8 robust SDs were dropped.
Middle: active vs quiet in dB, each block in grey, mean +/- sem in black.
Right: the same per band. Dots are blocks; the numbers are Wilcoxon signed-rank p over the 6 blocks.

Result: active periods have more power from about 8 Hz up, growing with frequency: alpha +0.4 dB, beta +0.7, gamma 30-80 Hz +1.5, high gamma 80-200 Hz +2.0 dB, and delta a little lower (-0.6 dB, not consistent).

How to read p: with 6 blocks the smallest possible p is 0.03, reached when all 6 blocks go the same way. So p = 0.03 means "every block agrees", nothing more. No correction across bands.

Why this is not yet the answer: active periods contain the saccades themselves (their evoked response, and any eye-muscle signal) and more head movement. The next slide removes both.`,
  },
  {
    img: "fig4_saccade_states_controls_ch17_CAR.png",
    title: "The difference survives without saccades or head movement",
    sub: "Theta down, gamma up, in all 6 blocks; head movement alone does something else",
    notes:
`This is the main result, with every control applied.

What changed from the previous slide:
1. Common-average reference: every channel minus the mean of all channels except 7, 8 and 25 (those carry a saccade-onset artifact). This removes what all channels share, including much of any muscle or reference noise.
2. Shorter windows (0.5 s, 0.25 s step), so stretches between saccades can be used. Frequency resolution is 2 Hz, so delta is not shown.
3. Grey: only windows with no saccade (either eye, onset to offset) within 300 ms.
4. Black: in addition, the head is still - angular speed from the head IMU below 5 deg/s from 300 ms before to 300 ms after the window.
5. Purple dashed (left): reference - what head movement alone does: windows with the head moving faster than 20 deg/s vs saccade-free, head-still windows.

Result (black, ch 17): theta 4-8 Hz -1.1 dB, alpha -0.3, beta +0.4, gamma 30-80 +1.0, high gamma 80-200 +1.4 dB. Theta, beta and both gamma bands go the same way in all 6 blocks. Removing head movement changes the numbers by about 0.1 dB.

Right panel: the head moves (>20 deg/s) in 20-37% of active windows and almost never in quiet ones - which is why the control matters.

Key point: head movement also raises gamma, but it RAISES theta (+0.9 dB), while the active state LOWERS theta. Different pattern, so the state difference is not head movement. Without re-referencing the result is the same (supplementary figure S1).

Limits: one animal, one day, blocks as the n. The saccade-evoked LFP lasts about 600 ms, longer than the 300 ms margin. Block 019's IMU file does not fit the block (result unchanged without it). Bugs on/off was not controlled.`,
  },
  {
    img: "fig5_saccade_states_controls_all_channels_CAR.png",
    title: "The same tilt appears across the probe",
    sub: "Active vs quiet on all 32 channels, next to head movement alone",
    notes:
`What the plot shows: active vs quiet in dB (mean over the 6 blocks) for every channel (rows, Open Ephys numbers - not mapped to probe position) and frequency (4-200 Hz, log axis), common-average reference.
Left: windows with no saccade within 300 ms. Middle: also head still. Right: the reference, head moving vs still.

Result: with saccades and head movement removed (middle), most channels show the same tilt - blue (less power) at 4-8 Hz and red (more power) above about 25 Hz. It is strongest on channels 9-13 and 17-18.

Channels 7, 8 and 25 behave differently (a large increase at low frequencies); these are the channels with a sharp artifact at saccade onset, and they are left out of the common average.

Head movement alone (right) looks different: it lights up channels 7-8, 14-16 and 25-27 across all frequencies and raises theta on nearly every channel - the opposite of the active state at 4-8 Hz.

Caveat: channel numbers are Open Ephys numbers, so this says nothing yet about depth or position on the probe.`,
  },
  {
    img: "fig6_pupil_states_controls_ch17_CAR.png",
    title: "Pupil size marks the state only weakly",
    sub: "Large vs small pupil, ch 17, same controls",
    notes:
`What the plot shows: the same analysis as the main result slide, with states defined from the right pupil instead of saccade rate: large pupil (top 30% of the block) vs small pupil (bottom 30%), each held for more than 3 s. Common-average reference, 0.5 s windows, no saccade within 300 ms (grey), and also head still (black); purple dashed is head movement alone.

Result (black, ch 17): theta -0.6 dB (all 6 blocks agree, p = 0.03), alpha -0.3, beta -0.1, gamma 30-80 +0.14, high gamma 80-200 +0.18 dB (p = 0.09 for both gamma bands). Same direction as the saccade-rate state - theta down, gamma up - but several times smaller, and only theta is consistent across blocks.

Right panel: the head moves a little more in large-pupil periods (6-15% of windows vs 2-10%, block 019 aside).

How to say it: saccade rate is a much better marker of the LFP state than pupil size in these data.

Caveats: right eye only; pupil also follows screen and arena brightness, which changes it without any change of state; one animal, one day.`,
  },
];

for (const s of SLIDES) {
  const slide = pres.addSlide({ masterName: "Figure" });
  slide.addText(s.title, { placeholder: "title" });
  slide.addText(s.sub, { placeholder: "body" });
  const { w, h } = sizeOf(`${R}/${s.img}`);
  const boxX = 0.5, boxY = 1.75, boxW = 12.33, boxH = 5.15;
  let iw = boxW, ih = (boxW * h) / w;
  if (ih > boxH) { ih = boxH; iw = (boxH * w) / h; }
  slide.addImage({ path: `${R}/${s.img}`, x: boxX + (boxW - iw) / 2, y: boxY + (boxH - ih) / 2,
    w: iw, h: ih, altText: `${s.title}. ${s.sub}.`, objectName: "figure" });
  slide.addNotes(s.notes);
}

(async () => {
  const out = `${R}/spectral_states_PV210_d3.pptx`;
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log(out);
})();
