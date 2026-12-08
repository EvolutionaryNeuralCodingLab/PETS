"""Build the Dec 7 draft deck from the Feb 2026 deck (F): reorder F's slides, add the new ones,
hide the rest as backup. Never touches F itself."""
import copy
import subprocess
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

SRC = Path("/Volumes/Data-1/Nimrod/Presentations/progress_report_2026_02_08_use_this.pptx")
OUT = Path(sys.argv[1])
FIG = Path("/Users/nimi/Channels/channels/eye-tracking-paper/drafts/figures")
D = FIG / "diagrams_f"
RUN = Path.home() / "Projects/PETS/outputs/physical_eye_simulation_runs/mri_example"
TMP = Path(sys.argv[2])
RED = RGBColor(0xC0, 0x00, 0x00)

prs = Presentation(str(SRC))
F = list(prs.slides)                     # F[0] is F1
logo_pic = next(sh for sh in F[1].shapes if sh.name == "Picture 7")
logo_blob = logo_pic.image.blob
LOGO = (logo_pic.left, logo_pic.top, logo_pic.width, logo_pic.height)
title_only = next(l for l in prs.slide_layouts if l.name == "Title Only")


# ------------------------------------------------------------------ helpers
def new_slide(title, notes=""):
    s = prs.slides.add_slide(title_only)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.45), Inches(0.15), Inches(10.9), Inches(1.2)
    t.text = title
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.name, r.font.size = "Arial", Pt(36)
    import io
    s.shapes.add_picture(io.BytesIO(logo_blob), *LOGO)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def fit(path, box):
    """Place an image inside box=(x, y, w, h) in inches, keeping its aspect ratio, centred."""
    x, y, w, h = box
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    W, H = iw * sc, ih * sc
    return Inches(x + (w - W) / 2), Inches(y + (h - H) / 2), Inches(W), Inches(H)


def picture(s, path, box=(0.4, 1.35, 12.5, 5.9)):
    l, t, w, h = fit(path, box)
    s.shapes.add_picture(str(path), l, t, w, h)


def movie(s, path, box):
    poster = TMP / (path.stem + "_poster.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "20", "-i", str(path), "-frames:v", "1",
                    str(poster)], check=True)
    l, t, w, h = fit(poster, box)
    s.shapes.add_movie(str(path), l, t, w, h, poster_frame_image=str(poster), mime_type="video/mp4")


def text(s, lines, box=(0.8, 1.6, 11.8, 5.4), size=22):
    """lines: list of str or (str, 'open') for an item still to fill (red)."""
    tb = s.shapes.add_textbox(*[Inches(v) for v in box])
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        is_open = isinstance(line, tuple)
        txt = line[0] if is_open else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = txt
        r.font.name, r.font.size = "Arial", Pt(size)
        if is_open:
            r.font.color.rgb = RED
    return tb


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


# ------------------------------------------------------------------ edits to F slides
assert replace_text(F[0], "08.02.26", "07.12.26") == 1
assert replace_text(F[23], "Under review", "Published in PLoS Biology (2026)") == 1

# ------------------------------------------------------------------ new slides
N = {}

s = new_slide("Published", "Thank the co-authors. One line on what changed since February: the paper is out.")
text(s, ["Personalized eye-tracking reveals state-dependent visual sampling strategies in lizards",
         "Leberstein N, Remenick T, Becker M, Shein-Idelson M",
         "PLoS Biology 24(11): e3004066 (2026)",
         ("(?) Add Fig. 1 from the published PDF; check this is the final title", "open")],
     box=(0.8, 1.8, 11.8, 4.5), size=24)
N["pub"] = s

s = new_slide("One eye movement, two meanings",
              "A saccade-triggered average pools these two cases. In the eye video they look the same. "
              "Only the head tells them apart: a gaze shift when the head is still, gaze stabilisation "
              "when the head turns the other way.")
picture(s, D / "s17_one_eye_movement_two_meanings.png")
N["s17"] = s

s = new_slide("What the next paper needs",
              "To ask what the pallium responds to (Objective 3), we need where the animal looks in the "
              "world and what is there. Four steps; the rest of the talk walks through them.")
picture(s, D / "s18_roadmap.png", box=(0.4, 1.5, 12.5, 2.9))
text(s, ["Where the animal looks in the world, and what is there.",
         "Then the pallium can be asked about content: gaze shift vs stabilisation · prey vs not · "
         "white vs black bug (Objective 3)."], box=(0.8, 4.6, 11.8, 2.2), size=22)
N["s18"] = s

for i in range(4):
    s = new_slide(f"From pixels to the world: step {i + 1}")
    picture(s, D / f"s18_roadmap_step{i + 1}.png", box=(0.4, 2.4, 12.5, 2.9))
    N[f"div{i + 1}"] = s

s = new_slide("Scoring fairly",
              "The paper's S1 subtracted angle pairs. Kerr's pair is a chart, not a direction, so even a "
              "perfect answer scores a 5.0° median 'error' this way (up to 37° at the corners). From here on "
              "every score is the 3D angle between the true and the recovered gaze vectors.")
picture(s, D / "s21_fair_scoring.png")
N["s21"] = s

s = new_slide("Reading the ellipse in 3D: cone → sphere",
              "Each ellipse back-projects to a cone holding two candidate circles. Across frames, the "
              "projected normals meet at the eye centre, and all pupil circles lie on one sphere. Gaze is "
              "the vector from the sphere centre through the pupil. Distance and pupil size drop out.")
picture(s, D / "s22_cone_to_sphere.png")
N["s22"] = s

s = new_slide("A real Pogona eye as ground truth",
              "MRI eyes, landmarks placed by hand. The PETS camera. Rotation about the sclera-sphere centre, "
              "camera at 13 mm, 1° grid over ±60°. This is the display render; the analysis frames are flat.")
movie(s, RUN / "videos/both_eyes_showcase.mp4", box=(0.6, 1.4, 12.1, 4.6))
text(s, ["MRI eyes with hand-placed landmarks · PETS camera (3.7 mm lens, 640×480) · "
         "pivot: sclera-sphere centre · camera at 13 mm · 1° grid over ±60°"],
     box=(0.8, 6.2, 11.8, 0.9), size=16)
N["s23"] = s

s = new_slide("Kerr vs conicoid on the MRI eye",
              "Rows: exact ellipses (Swirski, Kerr), Swirski on pupil-only renders, Swirski and Kerr on "
              "renders of the full MRI eye. Colour is the 3D error.")
picture(s, FIG / "kerr_vs_conicoid_two_rows.png", box=(0.2, 1.3, 12.9, 3.9))
text(s, ["Median 3D error within ±30°:  Kerr 5.6–6.4°  ·  conicoid 0.23–0.24°  (≈ 25× better)",
         "Full ±60°: Kerr 11.5–12.8° · conicoid 0.73–0.83° · exact ellipses: conicoid 0.002°",
         "Note the colour scales: Kerr 0–20°, conicoid 0–5°"],
     box=(0.8, 5.35, 11.8, 1.9), size=20)
N["s24"] = s

s = new_slide("Is the fit right? And the limits",
              "Green is the true pupil ellipse, magenta the fitted one, across the grid every 5°. "
              "Limits to say aloud: near straight ahead the pupil image is almost a circle, so the "
              "conicoid drops those frames; the MRI eye has no eyelids.")
movie(s, RUN / "videos/right_overlay_fit.mp4", box=(0.4, 1.4, 7.6, 5.7))
text(s, ["Green: true pupil · magenta: fitted",
         "Within ~±7° of straight ahead the pupil image is nearly circular; those frames are dropped",
         "No eyelids in the MRI eye: occlusion by the lids is not modelled"],
     box=(8.3, 1.8, 4.7, 5.0), size=18)
N["s25"] = s

s = new_slide("So was the paper wrong?",
              "Mark will ask this. Answer plainly: no.")
text(s, ["No. Every result in the paper is relative to each eye's resting position, "
         "where the measured error was 0.84° / 1.19° (S1B).",
         "What changes is absolute direction: within ±30°, Kerr 5.6–6.4° vs conicoid 0.23–0.24°.",
         "Absolute direction is what the next step needs."], size=26)
N["s26"] = s

s = new_slide("Registration since February")
text(s, [("(?) Is the full matrix in use now, and did the \"weird effects\" go away?", "open"),
         ("(?) One figure: corrected vs raw, or the same individuals aligned", "open")])
N["reg"] = s

s = new_slide("Head orientation: the IMU this round")
text(s, [("(?) What the IMU records and at what rate", "open"),
         ("(?) A first head-orientation trace next to the eye traces", "open")])
N["imu"] = s

s = new_slide("Gaze into the arena")
text(s, [("(?) One arena frame with the gaze ray, or a schematic of how it will be drawn "
          "(arena camera, touchscreen, prey)", "open")])
N["arena"] = s

s = new_slide("This round")
text(s, [("(?) Animal ID; recording since ~Dec 1", "open"),
         ("(?) Recorded: eyes, arena, IMU, pallial electrodes (dual, as planned in February?), touchscreen", "open"),
         "Conditions: spontaneous behavior, prey capture, white vs black bug"])
N["round"] = s

s = new_slide("The pipeline, and what broke",
              "The old TensorFlow model fails on the new camera angle. The project moved to the lab's "
              "compute server, PyTorch DLC 3, retrained with labeled frames from the new angle.")
text(s, ["Acquisition → block folders → DeepLabCut → preprocessing GUI",
         "GUI: Sync → Verify → Conicoid → Kerr check → Behavior → Saccades",
         "New camera angle: the old DeepLabCut model fails",
         "→ moved to the lab compute server (PyTorch DeepLabCut 3), retrained with frames from the new angle",
         ("(?) One frame from the new angle with the old model's wrong points", "open"),
         ("(?) Credit the people on the pipeline", "open")])
N["pipe"] = s

s = new_slide("One block through the chain")
text(s, [("(?) Conicoid gaze traces, the Kerr disagreement, saccades", "open"),
         ("(?) The new animal if annotated by Sunday; otherwise an earlier animal's block", "open")])
N["block"] = s

s = new_slide("The plan to January 1",
              "Say plainly: the funding may end on January 1, so the data has to be in by then.")
text(s, ["Animal 1: ~Dec 1–7 · Animal 2: ~Dec 8–15 · Animal 3 if possible: ~Dec 16–23",
         "All recordings in by Dec 28",
         "In parallel: the conicoid GUI into PETS main as small, tested PRs; IMU calibration",
         "The funding may end on January 1"])
N["plan"] = s

s = new_slide("What I need from the lab")
text(s, [("(?) Time on the setup / help with surgeries and recordings", "open"),
         ("(?) Which movement categories to separate first", "open"),
         ("(?) Mark: the scope of the next paper vs the thesis timeline (extension to May 2027)", "open")])
N["need"] = s

s = new_slide("Backup")
N["backup"] = s
s = new_slide("Kerr vs conicoid: the full plate",
              "Rows: exact ellipses (Swirski, Kerr), Swirski on pupil-only renders, Swirski and Kerr on renders of the full MRI eye.")
picture(s, FIG / "kerr_vs_swirski_pogona_FIXED_sclera_13mm.png", box=(0.3, 1.25, 12.7, 6.1))
N["plate_full"] = s

# ------------------------------------------------------------------ order
f = lambda n: F[n - 1]
order = ([f(i) for i in range(1, 10)] + [f(11), f(12), f(14), f(15), N["pub"], f(20), f(23), f(24)]
         + [f(27), N["s17"], N["s18"]]
         + [N["div1"], f(33), f(34), N["s21"], N["s22"], N["s23"], N["s24"], N["s25"], N["s26"]]
         + [N["div2"], f(37), f(38), f(39), f(40), f(41), N["reg"]]
         + [N["div3"], f(42), N["imu"]]
         + [N["div4"], N["arena"]]
         + [N["round"], N["pipe"], N["block"]]
         + [f(43), N["plan"], N["need"], f(32)]
         + [N["backup"], N["plate_full"]])
backup = [f(i) for i in (10, 13, 16, 17, 18, 19, 21, 22, 25, 26, 28, 29, 30, 31, 35, 36, 44, 45, 46, 47)]
assert len(set(map(id, order + backup))) == len(prs.slides) == len(order) + len(backup)

id_of = {id(s): s for s in prs.slides}
lst = prs.slides._sldIdLst
by_slide = {}
for sid in list(lst):
    sl = prs.slides.part.related_part(sid.rId).slide
    by_slide[id(sl)] = sid
    lst.remove(sid)
for s in order:
    lst.append(by_slide[id(s)])
    s._element.attrib.pop("show", None)          # unhide (F33–F43 were hidden)
for s in backup:
    lst.append(by_slide[id(s)])
    s._element.set("show", "0")

prs.save(str(OUT))
print(f"saved {OUT}: {len(order)} slides in the talk + {len(backup)} hidden backup")
