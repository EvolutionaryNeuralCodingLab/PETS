// Streamlined one-slide flowchart: the operational idea of how the online system is recorded and
// brought onto one timeline (PETS). The detailed version is make_sync_flowchart.js.
// Run: NODE_PATH=<dir>/node_modules SKILL=<pptx skill dir> OUT=<folder> node make_sync_flowchart_simple.js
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
const HEX = { eye: "2166AC", arena: "1B7837", imu: "7B3294", ephys: "D9822B", clock: "1F2A30", grey: "8C8C8C" };
const TINT = { eye: "E8F0F8", arena: "E8F3EA", imu: "F2EAF5", ephys: "FBF0E4", clock: "E9ECEE" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Acquisition and synchronization, PETS";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Flowchart",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.4, y: 0.25, w: 12.5, h: 0.65,
        fontSize: 28, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.4, y: 0.9, w: 12.5, h: 0.45,
        fontSize: 16, color: C.text2, valign: "top", margin: 0 }, text: "" } },
  ],
});

const slide = pres.addSlide({ masterName: "Flowchart" });
slide.addText("From four recordings to one timeline", { placeholder: "title" });
slide.addText("One master clock: every device marks its frames on it, so all data share one time axis",
  { placeholder: "body" });

let n = 0;
function box(x, y, w, h, text, kind, o = {}) {
  const runs = [{ text, options: { bold: true, fontSize: o.size || 14, color: HEX[kind],
    breakLine: !!o.sub } }];
  if (o.sub) runs.push({ text: o.sub, options: { fontSize: o.subSize || 11, color: "4A5A62" } });
  slide.addText(runs, {
    x, y, w, h, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08,
    fill: { color: o.fill || TINT[kind] }, line: { color: HEX[kind], width: o.lw || 1.25 },
    align: "center", valign: "middle", margin: 4, isTextBox: true, objectName: `box ${++n}: ${text}`,
  });
}
function arrow(x1, y1, x2, y2, color, o = {}) {
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.max(Math.abs(x2 - x1), 0.001),
    h: Math.max(Math.abs(y2 - y1), 0.001), flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width: 1.75, endArrowType: o.noHead ? undefined : "triangle" },
    objectName: `arrow ${++n}`,
  });
}

// columns and rows
const A = { x: 0.4, w: 2.0 }, B = { x: 2.85, w: 1.25 }, Cc = { x: 4.55, w: 2.1 },
  D = { x: 7.1, w: 4.0 }, E = { x: 11.45, w: 1.5 };
const R = { eye: { y: 1.95, h: 1.6 }, arena: { y: 3.95, h: 0.8 }, imu: { y: 5.0, h: 0.8 }, ephys: { y: 6.05, h: 0.8 } };
const mid = (r) => r.y + r.h / 2;
const top = R.eye.y, bottom = R.ephys.y + R.ephys.h;

[["RECORD", A], ["CLOCK", B], ["ALIGN", Cc], ["PROCESS", D], ["ANALYZE", E]].forEach(([t, c]) =>
  slide.addText(t, { x: c.x - 0.2, y: 1.5, w: c.w + 0.4, h: 0.3, fontSize: 11, bold: true, color: HEX.grey,
    charSpacing: 2, margin: 0, align: "center", isTextBox: true, objectName: `header ${t}` }));

// record
box(A.x, R.eye.y + 0.35, A.w, 0.9, "Eye cameras", "eye", { sub: "left + right, on the head" });
box(A.x, R.arena.y, A.w, R.arena.h, "Arena cameras", "arena", { sub: "+ behaviour log" });
box(A.x, R.imu.y, A.w, R.imu.h, "Head IMU", "imu");
box(A.x, R.ephys.y, A.w, R.ephys.h, "Brain recording", "ephys");

// clock
box(B.x, top, B.w, bottom - top, "Open Ephys", "clock", { sub: "master clock\n\nreceives a pulse\nfor every frame", lw: 2.25, size: 15, subSize: 12 });

const eyeDev = R.eye.y + 0.35 + 0.45;
arrow(A.x + A.w, eyeDev, B.x, eyeDev, HEX.eye);
arrow(A.x + A.w, mid(R.arena), B.x, mid(R.arena), HEX.arena);
arrow(A.x + A.w, mid(R.ephys), B.x, mid(R.ephys), HEX.ephys);
arrow(A.x + 0.5, R.arena.y + R.arena.h, A.x + 0.5, R.imu.y, HEX.arena);   // IMU logs on arena pulses

// align
box(Cc.x, R.eye.y + 0.2, Cc.w, 1.2, "Match frames to pulses", "eye", { sub: "fine-tuned by LED blinks" });
box(Cc.x, R.arena.y, Cc.w, R.arena.h, "Common timeline", "clock", { lw: 2.25, sub: "one row per arena frame" });
box(Cc.x, R.imu.y, Cc.w, R.imu.h, "Via arena frames", "imu");
box(Cc.x, R.ephys.y, Cc.w, R.ephys.h, "Already on the clock", "ephys", { size: 13 });
arrow(B.x + B.w, eyeDev, Cc.x, eyeDev, HEX.eye);
arrow(B.x + B.w, mid(R.arena), Cc.x, mid(R.arena), HEX.arena);
arrow(B.x + B.w, mid(R.ephys), Cc.x, mid(R.ephys), HEX.ephys);
arrow(Cc.x + Cc.w / 2, R.eye.y + 1.4, Cc.x + Cc.w / 2, R.arena.y, HEX.eye);
arrow(Cc.x + Cc.w / 2, R.arena.y + R.arena.h, Cc.x + Cc.w / 2, R.imu.y, HEX.imu);

// process: eye chain in two rows of three
const gap = 0.3, bw = (D.w - 2 * gap) / 3, bh = 0.62, y1 = R.eye.y, y2 = R.eye.y + R.eye.h - bh;
const xs = [0, 1, 2].map((i) => D.x + i * (bw + gap));
[["Pupil points", y1, 0], ["Ellipse fit", y1, 1], ["Jitter correction", y1, 2],
 ["Verify", y2, 0], ["Gaze angles", y2, 1], ["Saccades", y2, 2]].forEach(([t, y, i]) =>
  box(xs[i], y, bw, bh, t, "eye", { size: 13 }));
arrow(xs[0] + bw, y1 + bh / 2, xs[1], y1 + bh / 2, HEX.eye);
arrow(xs[1] + bw, y1 + bh / 2, xs[2], y1 + bh / 2, HEX.eye);
const turnY = (y1 + bh + y2) / 2;
arrow(xs[2] + bw / 2, y1 + bh, xs[2] + bw / 2, turnY, HEX.eye, { noHead: true });
arrow(xs[2] + bw / 2, turnY, xs[0] + bw / 2, turnY, HEX.eye, { noHead: true });
arrow(xs[0] + bw / 2, turnY, xs[0] + bw / 2, y2, HEX.eye);
arrow(xs[0] + bw, y2 + bh / 2, xs[1], y2 + bh / 2, HEX.eye);
arrow(xs[1] + bw, y2 + bh / 2, xs[2], y2 + bh / 2, HEX.eye);
arrow(Cc.x + Cc.w, y1 + bh / 2, D.x, y1 + bh / 2, HEX.eye);

box(D.x, R.arena.y, D.w, R.arena.h, "Bug appearances, strikes", "arena");
box(D.x, R.imu.y, D.w, R.imu.h, "Head movement", "imu");
box(D.x, R.ephys.y, D.w, R.ephys.h, "LFP and spikes", "ephys");
arrow(Cc.x + Cc.w, mid(R.arena), D.x, mid(R.arena), HEX.arena);
arrow(Cc.x + Cc.w, mid(R.imu), D.x, mid(R.imu), HEX.imu);
arrow(Cc.x + Cc.w, mid(R.ephys), D.x, mid(R.ephys), HEX.ephys);

// analyze
box(E.x, top, E.w, bottom - top, "Event-locked analysis", "clock",
  { sub: "eyes, head and brain on one time axis", lw: 2.25, size: 15, subSize: 12 });
arrow(D.x + D.w, y2 + bh / 2, E.x, y2 + bh / 2, HEX.eye);
arrow(D.x + D.w, mid(R.arena), E.x, mid(R.arena), HEX.arena);
arrow(D.x + D.w, mid(R.imu), E.x, mid(R.imu), HEX.imu);
arrow(D.x + D.w, mid(R.ephys), E.x, mid(R.ephys), HEX.ephys);

slide.addNotes(
`The idea: four things record at once, and one clock ties them together.

Record. Two small cameras on the head film the eyes; arena cameras film the animal and the screen, and the arena computer logs when the bug appears and when the lizard strikes; an IMU on the head measures head movement; and the probe records brain activity.

Clock. The Open Ephys system that records the brain is also the master clock. Every eye-camera frame and every arena-camera frame sends a pulse into it, so each frame is stamped on the brain recording's own clock.

Align. Eye frames are matched to their pulses, and the match is fine-tuned with an LED that blinks now and then: the blinks show up both as pulses and as dark frames in the eye videos. The result is one table, the common timeline, with one row per arena frame and the matching left and right eye frames. The IMU logs one sample per arena frame, so it joins through the arena frames. The brain data are already on the clock.

Process. For the eyes: a trained network (DeepLabCut) finds points on the pupil edge, an ellipse is fitted to them, camera jitter is removed, the fit is verified against the videos, gaze angles are computed, and saccades are detected (each eye, and concurrent when both eyes move together). From the arena log come bug appearances and strikes; from the IMU, head movement; from the probe, LFP and spikes.

Analyze. Because everything shares one time axis, any event (a saccade, the bug appearing, a strike) can be used to look at eyes, head and brain at the same moment.`);

(async () => {
  const out = `${process.env.OUT}/acquisition_sync_flowchart_simple.pptx`;
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log(out);
})();
