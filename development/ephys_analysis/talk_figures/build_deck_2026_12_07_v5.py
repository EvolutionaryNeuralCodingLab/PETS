"""Build the Dec 7 deck from the fifth outline (a working session on PV_210).

    python build_deck_2026_12_07_v5.py OUT.pptx TMP_DIR [F.pptx]

With F (the Feb 2026 deck) it reuses F's slides and hides the rest of F as backup.
Without F (or if the path is missing) it builds only the new slides on a blank 16:9 deck,
as a preview. Never touches F itself.
Outline: Channels/channels/eye-tracking-paper/drafts/progress-report-2026-12-07-v5.md
"""
import io
import subprocess
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

OUT = Path(sys.argv[1])
TMP = Path(sys.argv[2]); TMP.mkdir(parents=True, exist_ok=True)
SRC = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(
    "/Volumes/Data-1/Nimrod/Presentations/progress_report_2026_02_08_use_this.pptx")
HAVE_F = SRC.exists()

TALK = Path.home() / "Projects/PETS/outputs/talk_2026_12_07"
CLIPS, FIGS = TALK / "clips", TALK / "figures"
DIAG = Path("/Users/nimi/Channels/channels/eye-tracking-paper/drafts/figures/diagrams_f")
RED = RGBColor(0xC0, 0x00, 0x00)
GREY = RGBColor(0x55, 0x55, 0x55)

if HAVE_F:
    prs = Presentation(str(SRC))
    F = list(prs.slides)
    logo_pic = next(sh for sh in F[1].shapes if sh.name == "Picture 7")
    LOGO = (logo_pic.image.blob, (logo_pic.left, logo_pic.top, logo_pic.width, logo_pic.height))
    layout = next(l for l in prs.slide_layouts if l.name == "Title Only")
else:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    F, LOGO = [], None
    layout = prs.slide_layouts[5]  # Title Only
    print(f"[preview] {SRC} not found: building the new slides only")


# ------------------------------------------------------------------ helpers
def new_slide(title, notes=""):
    s = prs.slides.add_slide(layout)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.45), Inches(0.15), Inches(10.9), Inches(1.2)
    t.text = title
    for p in t.text_frame.paragraphs:
        p.alignment = 1  # left
        for r in p.runs:
            r.font.name, r.font.size = "Arial", Pt(34)
    if LOGO:
        s.shapes.add_picture(io.BytesIO(LOGO[0]), *LOGO[1])
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def fit(path, box):
    x, y, w, h = box
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    W, H = iw * sc, ih * sc
    return Inches(x + (w - W) / 2), Inches(y + (h - H) / 2), Inches(W), Inches(H)


def picture(s, path, box=(0.4, 1.35, 12.5, 5.9)):
    s.shapes.add_picture(str(path), *fit(path, box))


def movie(s, path, box, poster_s):
    poster = TMP / (path.stem + "_poster.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(poster_s), "-i", str(path),
                    "-frames:v", "1", str(poster)], check=True)
    s.shapes.add_movie(str(path), *fit(poster, box), poster_frame_image=str(poster),
                       mime_type="video/mp4")


def text(s, lines, box=(0.8, 1.6, 11.8, 5.4), size=22):
    """lines: str, ('...', 'open') in red for what is still yours to fill, ('...', 'grey')."""
    tb = s.shapes.add_textbox(*[Inches(v) for v in box])
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        kind = line[1] if isinstance(line, tuple) else None
        txt = line[0] if kind else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = txt
        r.font.name, r.font.size = "Arial", Pt(size)
        if kind == "open":
            r.font.color.rgb = RED
        elif kind == "grey":
            r.font.color.rgb = GREY
    return tb


def question(s, q, y=6.35):
    text(s, [q], box=(0.6, y, 12.1, 0.9), size=26)


def replace_text(slide, old, new):
    n = 0
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if old in r.text:
                        r.text = r.text.replace(old, new)
                        n += 1
    return n


def clip(name):
    p = CLIPS / name
    if not p.exists():
        raise FileNotFoundError(p)
    return p


# ------------------------------------------------------------------ edits to F
if HAVE_F:
    assert replace_text(F[0], "08.02.26", "07.12.26") == 1
    assert replace_text(F[23], "Under review", "Published in PLoS Biology (2026)") == 1

# ------------------------------------------------------------------ new slides
N = {}

s = new_slide("Today is a working session",
              "Say it in your own words: I'm choosing what the next paper claims, and I want your eyes "
              "on what the animal actually does. Interrupt me at every clip.")
text(s, ["I'll show you what PV_210 did, slowed down, and ask what you think is going on.",
         "Then: three things the next paper could claim. Which one is most plausible by March?",
         ("The method work since February (conicoid, MRI ground truth) is in the backup, if you ask.",
          "grey")], size=26)
N["session"] = s

s = new_slide("Published", "Thank the co-authors.")
text(s, ["Personalized eye-tracking reveals state-dependent visual sampling strategies in lizards",
         "Leberstein N, Remenick T, Becker M, Shein-Idelson M",
         "PLoS Biology 24(11): e3004066 (2026)",
         ("(?) Add Fig. 1 from the published PDF; check this is the final title", "open")],
     box=(0.8, 1.8, 11.8, 4.5), size=24)
N["pub"] = s

s = new_slide("What's open",
              "The paper measured eye-in-head, relative to rest. The next paper needs where the animal "
              "looks in the world and what is there, so the pallium can be asked about content.")
picture(s, DIAG / "s18_roadmap.png", box=(0.4, 1.5, 12.5, 2.9))
text(s, ["Where does the animal look in the world, and what is there?",
         "Then the pallium can be asked about content: prey vs not · dark vs light · "
         "gaze shift vs stabilisation."], box=(0.8, 4.6, 11.8, 2.2), size=22)
N["open"] = s

s = new_slide("PV_210: everything at once")
text(s, ["Both eyes (2 head cameras, ~60 Hz)",
         "The arena from four cameras, and the touchscreen: bugs and strikes",
         "Head IMU",
         "Pallial electrodes: 32 channels, 20 kHz (Open Ephys)",
         ("(?) A photo of the animal or the rig", "open")], box=(0.8, 1.6, 7.0, 5.4), size=22)
N["rig"] = s

s = new_slide("Four days, 19 blocks",
              "Each trial shows a light and a dark worm on a grey screen. Day 3 is the one shown today: "
              "synced, with saccades.")
text(s, ["Day 1 · 30 Nov · blocks 001–003",
         "Day 2 · 1 Dec · blocks 004–011",
         "Day 3 · 3 Dec · blocks 012–019 · ~240 bug trials, 15 strikes  ← today",
         "Day 4 · arriving",
         "Every trial: a light worm and a dark worm, on a grey screen, ~40 s"], size=24)
N["days"] = s

s = new_slide("Where it stands")
text(s, ["Day 3: synced, eye angles, saccades (blocks 013, 015–019)",
         "Days 1–2: being synced now",
         "DeepLabCut: the old model fails on the new camera angle; retraining (PyTorch) on the "
         "compute server. The left eye suffers most today",
         "Not merged yet: head IMU, LFP"], size=24)
N["stands"] = s

still = TMP / "how_to_read.png"
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "11.9", "-i",
                str(clip("PV_210_block_016_1135104ms_x4.mp4")), "-frames:v", "1", str(still)], check=True)
s = new_slide("How to read the clips",
              "Right eye left, arena (top camera) centre, left eye right. Below: horizontal (φ) and "
              "vertical (θ) eye angle and pupil, right eye orange, left eye blue. The red line is now. "
              "Green line: strike. Dashed: bugs appear. Triangles: saccades. Slowed down, no frames "
              "invented. 'disqualified': the tracker isn't confident in that frame.")
picture(s, still, box=(0.4, 1.3, 8.6, 5.9))
text(s, ["Right eye · arena · left eye",
         "φ, θ, pupil: right orange, left blue",
         "Red line: now",
         "Green: strike · dashed: bugs on · ▼ saccades",
         "4x slower; every frame is real"], box=(9.2, 1.6, 3.9, 5.4), size=18)
N["read"] = s

s = new_slide("A. The lead-up to a strike",
              "Let it play once without talking. Then ask. If nobody bites: the saccades build up over "
              "~3 s, then watch the right eye's slow drift in the last second.")
movie(s, clip("PV_210_block_016_1135104ms_x4.mp4"), (0.4, 1.3, 12.5, 4.95), poster_s=8)
question(s, "What is the animal doing in the last 3 seconds?")
N["strike1"] = s

s = new_slide("A. Another strike, another block",
              "Point at the slow drift ~1 s before the strike: right φ up ~15–20°, θ down, then it snaps "
              "back at the strike. Seen in 013, 016 and 018 strike 1. The eyes turning onto the "
              "target, or the eye compensating as the head pitches down? Only the IMU can tell.")
movie(s, clip("PV_210_block_018_937519ms_x4.mp4"), (0.4, 1.3, 12.5, 4.95), poster_s=8)
question(s, "Same thing? And the slow drift before the strike: eyes onto the target, or the head?")
N["strike2"] = s

s = new_slide("B. Dark worm, every time",
              "Before claiming a preference: check which side each worm was on, and how each moved.")
text(s, ["15 / 15"], box=(0.8, 1.7, 11.8, 2.0), size=96)
text(s, ["strikes on day 3, all hits, all on the dark worm",
         "Both worms were on the screen in every trial",
         ("(?) A screen frame with both worms", "open")], box=(0.8, 3.9, 11.8, 2.2), size=24)
question(s, "Why the dark one?")
N["dark"] = s

s = new_slide("C. Bugs appear, and the eyes mostly don't care",
              "Left: 018 trial 16, quiet before, six saccades within 1.5 s. Right: 013 trial 2, no saccade "
              "1.5 s either side. 107 of 177 trials look like the right one. Both 2x slower.")
movie(s, clip("PV_210_block_018_969554ms_x2.mp4"), (0.3, 1.4, 6.3, 4.6), poster_s=4)
movie(s, clip("PV_210_block_013_98907ms_x2.mp4"), (6.75, 1.4, 6.3, 4.6), poster_s=4)
text(s, ["responds (018 · trial 16)"], box=(0.3, 5.75, 6.3, 0.5), size=16)
text(s, ["no response (013 · trial 2)"], box=(6.75, 5.75, 6.3, 0.5), size=16)
question(s, "Did the second one notice?")
N["onset"] = s

s = new_slide("D. Fewer saccades while bugs are on",
              "Small, but in 5 of 6 blocks. Saccades per minute, bugs off vs on.")
picture(s, FIGS / "saccade_rate_bugs_on_off_d3.png", box=(0.6, 1.35, 7.6, 4.85))
text(s, ["5 of 6 blocks", "mean 29 → 26 / min"], box=(8.6, 2.2, 4.4, 2.0), size=24)
question(s, "More fixation, or tracking, when there is something to look at?")
N["onoff"] = s

s = new_slide("First graph: saccades around bugs and strikes",
              "Right eye, saccades per second, mean ± s.e.m. Flat at bug onset (177 trials). A ~3 s ramp "
              "into the strike, peak ~5/s vs ~0.25/s baseline (11 strikes; 012 and 014 left out).")
picture(s, FIGS / "peri_event_saccade_rate_d3.png", box=(0.4, 1.35, 12.5, 4.6))
text(s, ["Flat when the bugs appear · a ramp of ~3 s into the strike, ~20x the baseline at its peak"],
     box=(0.8, 6.1, 11.8, 0.9), size=22)
N["peri"] = s

s = new_slide("What I can't tell yet")
text(s, ["Head vs eye at the strike: the IMU isn't merged yet",
         "The left eye: the old tracker on the new camera angle (retraining now)",
         "Monocular events: this saccade table pairs the eyes",
         "The pallium: no LFP yet",
         "One animal, one day"], size=24)
N["cant"] = s

s = new_slide("What the next paper could claim",
              "Put these in your own words before the talk.")
text(s, ["1. Target selection: the pallium during the gaze build-up and the slow drift before a strike",
         "2. Content: does the pallium tell the dark worm from the light one?",
         "3. Gaze shift vs stabilisation: the same eye movement, with and without the head",
         ("(?) Your wording", "open")], size=24)
N["targets"] = s

s = new_slide("Your turn")
text(s, ["Which one is most plausible with the data I'll have by March?",
         "What would you need to see to believe it?"], box=(0.8, 2.2, 11.8, 3.5), size=32)
N["ask"] = s

s = new_slide("The plan to the end of March",
              "The scholarship is extended to the end of March 2027.")
text(s, ["The scholarship is extended to the end of March 2027",
         "More animals: (?) how many, when", "Merge the IMU and the LFP into the blocks",
         "DeepLabCut retrained for the new angle; the left eye back in",
         "The conicoid GUI into PETS main, as small tested PRs"], size=24)
N["plan"] = s

s = new_slide("What I need from the lab")
text(s, [("(?) Time on the setup / help with recordings", "open"),
         ("(?) Which of the three targets to chase first", "open"),
         ("(?) Mark: the scope of the next paper vs the thesis timeline", "open")])
N["need"] = s

s = new_slide("Backup")
N["backup"] = s

# Backup: the method work since February.
b = []
s = new_slide("One eye movement, two meanings"); picture(s, DIAG / "s17_one_eye_movement_two_meanings.png"); b.append(s)
s = new_slide("Scoring fairly"); picture(s, DIAG / "s21_fair_scoring.png"); b.append(s)
s = new_slide("Reading the ellipse in 3D: cone → sphere"); picture(s, DIAG / "s22_cone_to_sphere.png"); b.append(s)
FIG = DIAG.parent
s = new_slide("Kerr vs conicoid on the MRI eye")
picture(s, FIG / "kerr_vs_conicoid_two_rows.png", box=(0.2, 1.3, 12.9, 3.9))
text(s, ["Median 3D error within ±30°:  Kerr 5.6–6.4°  ·  conicoid 0.23–0.24°",
         "Full ±60°: Kerr 11.5–12.8° · conicoid 0.73–0.83°"], box=(0.8, 5.35, 11.8, 1.5), size=20)
b.append(s)
s = new_slide("Kerr vs conicoid: the full plate")
picture(s, FIG / "kerr_vs_swirski_pogona_FIXED_sclera_13mm.png", box=(0.3, 1.25, 12.7, 6.1)); b.append(s)
s = new_slide("So was the paper wrong?")
text(s, ["No. Every result in the paper is relative to each eye's resting position (0.84° / 1.19°, S1B).",
         "What changes is absolute direction, which the next step needs."], size=26)
b.append(s)
other_strikes = sorted(p for p in CLIPS.glob("*_x4.mp4")
                       if p.name not in ("PV_210_block_016_1135104ms_x4.mp4", "PV_210_block_018_937519ms_x4.mp4"))
for p in other_strikes:
    s = new_slide(f"Strike: {p.stem.replace('PV_210_', '').replace('_x4', ' (x4)')}")
    movie(s, p, (0.4, 1.3, 12.5, 5.9), poster_s=8)
    b.append(s)

# ------------------------------------------------------------------ order
talk = [N["session"], N["open"]] if not HAVE_F else []
if HAVE_F:
    f = lambda n: F[n - 1]
    talk = ([f(1), N["session"], f(4), f(6), f(9), N["pub"], f(20), f(23), N["open"]])
else:
    talk = [N["session"], N["pub"], N["open"]]
talk += [N["rig"], N["days"], N["stands"], N["read"], N["strike1"], N["strike2"], N["dark"],
         N["onset"], N["onoff"], N["peri"], N["cant"], N["targets"], N["ask"], N["plan"], N["need"]]
backup = [N["backup"]] + b + ([f(i) for i in range(1, len(F) + 1) if f(i) not in talk] if HAVE_F else [])

lst = prs.slides._sldIdLst
by_slide = {}
for sid in list(lst):
    sl = prs.slides.part.related_part(sid.rId).slide
    by_slide[id(sl)] = sid
    lst.remove(sid)
assert len(by_slide) == len(talk) + len(backup), (len(by_slide), len(talk), len(backup))
for s in talk:
    lst.append(by_slide[id(s)])
    s._element.attrib.pop("show", None)
for s in backup:
    lst.append(by_slide[id(s)])
    if s is not N["backup"]:
        s._element.set("show", "0")

prs.save(str(OUT))
print(f"saved {OUT}: {len(talk)} slides in the talk + {len(backup)} backup"
      + ("" if HAVE_F else " (PREVIEW: F not found, F slides missing)"))
