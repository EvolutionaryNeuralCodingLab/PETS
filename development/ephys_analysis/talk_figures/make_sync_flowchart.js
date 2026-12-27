// One-slide flowchart: how the online system (eye cameras, arena, IMU, ephys) is recorded and
// brought onto one time axis, and the steps from raw files to analyzed data (PETS, PV_210 day 3).
// Run: NODE_PATH=<dir>/node_modules SKILL=<pptx skill dir> OUT=<folder> node make_sync_flowchart.js
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "PETS sync",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "4A5A62", lt2: "F2F4F5",
    accent1: "2166AC", accent2: "1B7837", accent3: "7B3294", accent4: "D9822B",
    accent5: "B8860B", accent6: "1F2A30", hlink: "2B6CB0", folHlink: "6D2E46",
  },
};
// hex copies of the theme colours (for lines, which take hex)
const HEX = { eye: "2166AC", arena: "1B7837", imu: "7B3294", ephys: "D9822B", led: "B8860B",
  clock: "1F2A30", grey: "8C8C8C" };
const TINT = { eye: "E8F0F8", arena: "E8F3EA", imu: "F2EAF5", ephys: "FBF0E4", led: "F8F1DC",
  clock: "E9ECEE", out: "F2F4F5" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Acquisition and synchronization, PETS";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Flowchart",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.35, y: 0.22, w: 12.65, h: 0.6,
        fontSize: 26, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.35, y: 0.82, w: 12.65, h: 0.4,
        fontSize: 14, color: C.text2, valign: "top", margin: 0 }, text: "" } },
    { text: { text: "Line numbers and settings as used for PV_210, day 3 (2026-12-03)",
        options: { x: 0.35, y: 7.08, w: 8, h: 0.28, fontSize: 9, color: "8C8C8C", margin: 0 } } },
  ],
});

const slide = pres.addSlide({ masterName: "Flowchart" });
slide.addText("From four recordings to one timeline", { placeholder: "title" });
slide.addText("Every stream is tied to the Open Ephys sample clock; everything after that runs on one ms axis",
  { placeholder: "body" });

let nObj = 0;
// box with a bold head line and smaller detail lines
function box(x, y, w, h, head, lines, kind, o = {}) {
  const runs = [{ text: head, options: { bold: true, fontSize: o.headSize || 11, color: HEX[kind] || HEX.clock,
    breakLine: lines.length > 0 } }];
  lines.forEach((t, i) => runs.push({ text: t, options: { fontSize: o.size || 9.5, color: "1F2A30",
    bullet: o.bullets ? { indent: 10 } : false, breakLine: i < lines.length - 1, paraSpaceBefore: 1 } }));
  slide.addText(runs, {
    x, y, w, h, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06,
    fill: { color: TINT[kind] || TINT.out }, line: { color: HEX[kind] || HEX.clock, width: o.lw || 1 },
    valign: o.valign || "middle", align: "left", margin: [3, 5, 3, 5], isTextBox: true,
    objectName: `box ${++nObj}: ${head}`,
  });
}
function arrow(x1, y1, x2, y2, color = HEX.grey, o = {}) {
  const flipH = x2 < x1, flipV = y2 < y1;
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.max(Math.abs(x2 - x1), 0.001),
    h: Math.max(Math.abs(y2 - y1), 0.001), flipH, flipV,
    line: { color, width: o.w || 1.25, dashType: o.dash || "solid", endArrowType: o.noHead ? undefined : "triangle" },
    objectName: `arrow ${++nObj}`,
  });
}
function label(x, y, w, t, color = HEX.grey, o = {}) {
  slide.addText(t, { x, y, w, h: 0.22, fontSize: o.size || 8.5, italic: true, color, margin: 0,
    align: o.align || "center", valign: "middle", isTextBox: true, objectName: `label ${++nObj}` });
}

// columns
const A = { x: 0.35, w: 1.95 }, B = { x: 2.62, w: 1.38 }, Cc = { x: 4.3, w: 2.6 },
  D = { x: 7.2, w: 3.9 }, E = { x: 11.4, w: 1.6 };
// rows
const R = { eye: { y: 1.62, h: 1.9 }, led: { y: 3.64, h: 0.55 }, arena: { y: 4.32, h: 0.8 },
  imu: { y: 5.27, h: 0.68 }, ephys: { y: 6.1, h: 0.82 } };
const mid = (r) => r.y + r.h / 2;

// column headers
[["RECORD", A], ["CLOCK", B], ["ALIGN", Cc], ["PROCESS", D], ["ANALYZE", E]].forEach(([t, c]) =>
  slide.addText(t, { x: c.x, y: 1.3, w: c.w, h: 0.25, fontSize: 10, bold: true, color: "8C8C8C",
    charSpacing: 2, margin: 0, align: "center", isTextBox: true, objectName: `header ${t}` }));

// A. devices
box(A.x, R.eye.y + 0.35, A.w, 1.2, "Eye cameras, L + R",
  ["Raspberry Pi cameras on the head", "TTL strobe on every frame", "+ frame timestamps"], "eye");
box(A.x, R.led.y, A.w, R.led.h, "IR LED driver", ["blinks; seen as dark eye frames"], "led");
box(A.x, R.arena.y, A.w, R.arena.h, "Arena cameras + PC",
  ["TTL per frame (60 Hz)", "logs trials, bug, screen touches"], "arena");
box(A.x, R.imu.y, A.w, R.imu.h, "Head IMU", ["one row per arena TTL"], "imu");
box(A.x, R.ephys.y, A.w, R.ephys.h, "Ephys probe",
  ["32 channels, 20 kHz", "legacy Open Ephys .continuous"], "ephys");

// B. the master clock
box(B.x, R.eye.y, B.w, R.ephys.y + R.ephys.h - R.eye.y, "Open Ephys board",
  ["Master clock", "20 kHz sample count", "", "Digital TTL lines:", "Arena  2", "L eye  8", "R eye  7",
   "LED  1", "", "+ 32 ephys channels", "", "ms = sample / 20"], "clock",
  { headSize: 12, size: 10, valign: "middle", lw: 2 });

// A -> B
arrow(A.x + A.w, mid({ y: R.eye.y + 0.35, h: 1.2 }), B.x, mid({ y: R.eye.y + 0.35, h: 1.2 }), HEX.eye);
label(A.x + A.w, mid({ y: R.eye.y + 0.35, h: 1.2 }) - 0.24, B.x - A.x - A.w, "TTL", HEX.eye);
arrow(A.x + A.w, mid(R.led), B.x, mid(R.led), HEX.led);
arrow(A.x + A.w, mid(R.arena), B.x, mid(R.arena), HEX.arena);
label(A.x + A.w, mid(R.arena) - 0.24, B.x - A.x - A.w, "TTL", HEX.arena);
arrow(A.x + A.w, mid(R.ephys), B.x, mid(R.ephys), HEX.ephys);
// LED light into the eye videos; arena TTL into the IMU
arrow(A.x + 0.35, R.led.y, A.x + 0.35, R.eye.y + 0.35 + 1.2, HEX.led, { dash: "dash" });
arrow(A.x + 0.35, R.arena.y + R.arena.h, A.x + 0.35, R.imu.y, HEX.arena, { dash: "dash" });

// C. align
box(Cc.x, R.eye.y, Cc.w, R.eye.h + 0.25, "Eye frames onto the OE clock", [
  "Parse TTL edges (verified line map); arena window = longest run between >1 s gaps",
  "Simple sync: eye frame 0 at the first eye TTL, then the camera's own clock",
  "LED blinks: eye brightness drop × OE OFF→ON window (cross-correlation) → one shift per eye; block flagged if lags spread or drift",
], "eye", { bullets: true, size: 9.5, valign: "top" });
box(Cc.x, R.arena.y, Cc.w, R.arena.h, "final_sync_df", [
  "one row per arena frame (60 Hz): L and R eye frame + ms; checked against the sources",
], "clock", { lw: 2 });
box(Cc.x, R.imu.y, Cc.w, R.imu.h, "IMU row k = arena frame k → ms",
  ["the IMU's own clock is not used"], "imu");
box(Cc.x, R.ephys.y, Cc.w, R.ephys.h, "Native", ["ms = OE sample / 20"], "ephys");

// B -> C
const eyeAlignBottom = R.eye.y + R.eye.h + 0.25;
arrow(B.x + B.w, mid(R.eye), Cc.x, mid(R.eye), HEX.eye);
arrow(B.x + B.w, mid(R.arena), Cc.x, mid(R.arena), HEX.arena);
arrow(B.x + B.w, mid(R.ephys), Cc.x, mid(R.ephys), HEX.ephys);
// eye shifts -> final_sync_df -> IMU
arrow(Cc.x + Cc.w / 2, eyeAlignBottom, Cc.x + Cc.w / 2, R.arena.y, HEX.eye);
arrow(Cc.x + Cc.w / 2, R.arena.y + R.arena.h, Cc.x + Cc.w / 2, R.imu.y, HEX.imu);

// D. process: eye chain, two rows of three
const gap = 0.22, bw = (D.w - 2 * gap) / 3, bh = 0.82, y1 = R.eye.y, y2 = R.eye.y + bh + 0.3;
const xs = [0, 1, 2].map((i) => D.x + i * (bw + gap));
box(xs[0], y1, bw, bh, "DeepLabCut", ["pupil edge points per frame"], "eye", { size: 9 });
box(xs[1], y1, bw, bh, "Ellipse fit", ["centre, axes, angle from confident points"], "eye", { size: 9 });
box(xs[2], y1, bw, bh, "Jitter correction", ["ROI cross-correlation; LED blinks, outliers out"], "eye", { size: 9 });
box(xs[0], y2, bw, bh, "Verify", ["ellipses over videos; eye-centre ref."], "eye", { size: 9 });
box(xs[1], y2, bw, bh, "Gaze angles", ["Kerr (φ, θ); conicoid fit as a check"], "eye", { size: 9 });
box(xs[2], y2, bw, bh, "Saccades", ["speed threshold per eye; L+R ≤ 34 ms = concurrent"], "eye", { size: 9 });
// row 1 arrows, turn, row 2 arrows
arrow(xs[0] + bw, y1 + bh / 2, xs[1], y1 + bh / 2, HEX.eye);
arrow(xs[1] + bw, y1 + bh / 2, xs[2], y1 + bh / 2, HEX.eye);
const turnY = y1 + bh + 0.15;
arrow(xs[2] + bw / 2, y1 + bh, xs[2] + bw / 2, turnY, HEX.eye, { noHead: true });
arrow(xs[2] + bw / 2, turnY, xs[0] + bw / 2, turnY, HEX.eye, { noHead: true });
arrow(xs[0] + bw / 2, turnY, xs[0] + bw / 2, y2, HEX.eye);
arrow(xs[0] + bw, y2 + bh / 2, xs[1], y2 + bh / 2, HEX.eye);
arrow(xs[1] + bw, y2 + bh / 2, xs[2], y2 + bh / 2, HEX.eye);
// eye frames (on the timeline) feed the chain
arrow(Cc.x + Cc.w, y1 + bh / 2, D.x, y1 + bh / 2, HEX.eye);
label(D.x, y2 + bh + 0.08, D.w, "pupil size in mm from the per-eye pixel calibration", HEX.eye, { size: 8.5 });

box(D.x, R.arena.y, D.w, R.arena.h, "Behaviour events",
  ["bug appears, strikes (hit / miss), bug path: arena-PC wall clock → arena frame → ms"], "arena");
box(D.x, R.imu.y, D.w, R.imu.h, "Head speed |gyro| (°/s)",
  ["head still < 5 °/s, moving > 20 °/s (controls)"], "imu");
box(D.x, R.ephys.y, D.w, R.ephys.h, "LFP and spikes", [
  "LFP: all channels to 1 kHz (anti-alias FIR)",
  "Spikes: Kilosort4; LED pulse artifact (~410 µV) blanked, artifacts marked",
], "ephys");
arrow(Cc.x + Cc.w, mid(R.arena), D.x, mid(R.arena), HEX.arena);
arrow(Cc.x + Cc.w, mid(R.imu), D.x, mid(R.imu), HEX.imu);
arrow(Cc.x + Cc.w, mid(R.ephys), D.x, mid(R.ephys), HEX.ephys);

// E. analyze
box(E.x, R.eye.y, E.w, R.ephys.y + R.ephys.h - R.eye.y, "One timeline (ms)", [
  "Saccade-triggered LFP", "LFP spectra in eye-defined states (saccade rate, pupil)",
  "Bug- and strike-locked LFP + spectrograms", "Head-movement controls",
], "clock", { bullets: true, size: 10, headSize: 12, valign: "middle", lw: 2 });
arrow(D.x + D.w, y2 + bh / 2, E.x, y2 + bh / 2, HEX.eye);
arrow(D.x + D.w, mid(R.arena), E.x, mid(R.arena), HEX.arena);
arrow(D.x + D.w, mid(R.imu), E.x, mid(R.imu), HEX.imu);
arrow(D.x + D.w, mid(R.ephys), E.x, mid(R.ephys), HEX.ephys);

slide.addNotes(
`How the recordings come together (PETS, as run for PV_210 day 3).

RECORD. Four things record at once. Two Raspberry Pi eye cameras on the head send a TTL pulse on every frame and keep their own frame timestamps. The arena cameras send a TTL per frame (60 Hz), and the arena PC logs the trials (bug appears), screen touches (strikes) and the bug's path on its own wall clock. The head IMU writes one row per arena TTL. The 32-channel probe records at 20 kHz. An IR LED driver blinks; each blink is a TTL line and also a dark frame in both eye videos.

CLOCK. Everything that has a TTL goes into the Open Ephys board, whose 20 kHz sample count is the master clock. For PV_210 the digital lines are arena 2, left eye 8, right eye 7, LED 1 (one verified line map, checked against each block's frame counts). Time in all analyses is ms = OE sample / 20.

ALIGN. (1) The TTL edges are parsed; the arena recording window is the longest stretch between gaps of more than 1 s. (2) Simple sync: eye frame 0 sits on the first eye TTL and later frames follow the camera's own clock. (3) The LED blinks fix any remaining offset: for every blink, the eye's brightness drop is cross-correlated with the OE OFF-to-ON window, and each eye gets one shift, the median lag. A block is flagged and not written if fewer than 90% of blinks agree within one frame, if the lag drifts across the block, or if there are fewer than 5 blinks. (4) final_sync_df: one row per arena frame with the matching left and right eye frames and the ms time, checked against the sources. The IMU needs no sync of its own: row k is arena frame k, so it gets its ms through final_sync_df; its own clock is 20-30 s off and is not used. The ephys is already on the master clock.

PROCESS. Eyes: DeepLabCut marks points on the pupil edge in every frame; an ellipse is fitted (low-likelihood points dropped). Jitter correction removes movement of the camera relative to the eye, measured by cross-correlating a fixed region of each frame with the first frame; LED-blink frames and outliers are removed. Verify: the ellipses are checked over both videos and the eye-centre reference is set. Gaze angles: Kerr angles (phi, theta), with the conicoid (pupil-on-sphere) fit as an independent check. Saccades: an angular-speed threshold tuned per block, per eye; a left and a right saccade within 34 ms are one concurrent saccade; wrong detections are marked by hand. Pupil size goes to mm with the per-eye pixel calibration.
Behaviour: arena wall-clock times go to arena frames by the frame timestamps, then to ms.
Head: |gyro| in deg/s; in the spectral controls, still is below 5 deg/s and moving above 20 deg/s.
Ephys: the LFP is every channel brought to 1 kHz with an anti-alias filter. Spikes are sorted with Kilosort4 after blanking the LED pulse artifact (about 410 uV on 8-15 channels), and remaining artifacts are marked.

ANALYZE. Because everything is on one ms axis, any event (a saccade, the bug appearing, a strike) can index the LFP, the eyes and the head at once.

Caveat: block 019's IMU file does not fit the block.`);

(async () => {
  const out = `${process.env.OUT}/acquisition_sync_flowchart.pptx`;
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log(out);
})();
