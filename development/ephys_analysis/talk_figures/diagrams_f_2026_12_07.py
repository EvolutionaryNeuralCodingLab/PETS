"""Slide diagrams for the Dec 7 lab meeting, in the style of the Feb 2026 deck
(white slides, thin black lines, peach-iris eye, Office-blue arrows, blue rounded boxes,
right eye red-orange / left eye blue)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, GREY, LIGHT = "#000000", "#7F7F7F", "#BFBFBF"
ARROW, BOX = "#4472C4", "#2F5597"
RIGHT, LEFT = "#E07048", "#1078B0"
IRIS, IRIS_EDGE, PUPIL = "#FDE9D2", "#F6C89A", "#A6A6A6"
NAVY, DGREEN = "#2E3192", "#006838"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 15, "text.color": INK,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 1.0, "figure.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "stix",
})


def blank(ax):
    ax.set_aspect("equal")
    ax.axis("off")


def blue_arrow(fig_or_ax, p, q, lw=5, ms=22, transform=None):
    a = FancyArrowPatch(p, q, arrowstyle="simple,head_width=1.2,head_length=1.0,tail_width=0.45",
                        mutation_scale=ms, color=ARROW, lw=0, transform=transform)
    (fig_or_ax.patches.append(a) if transform is not None else fig_or_ax.add_patch(a))


def thin_arrow(ax, p, q, color=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def eye(ax, c=(0, 0), r=1.0, pupil_dir=-90, pupil_r=0.22):
    ax.add_patch(Circle(c, r, fill=False, ec=INK, lw=1.4))
    a = np.deg2rad(pupil_dir)
    u = np.array([np.cos(a), np.sin(a)])
    p = np.array(c) + 0.62 * r * u
    ax.add_patch(Circle(tuple(p), 0.5 * r, fc=IRIS, ec=IRIS_EDGE, lw=1.0))
    ax.add_patch(Circle(tuple(p + 0.15 * r * u), pupil_r * r, fc=PUPIL, ec="none"))
    return p


def camera(ax, xy, angle=0, s=0.18):
    x, y = xy
    body = np.array([[-1, -0.6], [0.6, -0.6], [0.6, 0.6], [-1, 0.6]]) * s
    lens = np.array([[0.6, -0.3], [1.2, -0.6], [1.2, 0.6], [0.6, 0.3]]) * s
    R = np.array([[np.cos(np.deg2rad(angle)), -np.sin(np.deg2rad(angle))],
                  [np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))]])
    for poly, fc in ((body, "#404040"), (lens, "#808080")):
        ax.add_patch(Polygon(poly @ R.T + [x, y], closed=True, fc=fc, ec=INK, lw=0.8))


def rounded_box(ax, x, y, w, h, lw=2.2, transform=None):
    kw = dict(boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=BOX, lw=lw)
    if transform is not None:
        kw["transform"] = transform
    ax.add_patch(FancyBboxPatch((x, y), w, h, **kw))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------- slide 17: one eye movement, two meanings
def two_meanings():
    t = np.linspace(-0.4, 0.6, 500)
    sig = lambda amp, w: amp / (1 + np.exp(-t / (w / 4)))
    eye_mv = sig(15, 0.025)
    cases = [("Head still", np.zeros_like(t), "gaze shifts"),
             ("Head turns the other way", -sig(15, 0.05), "gaze stays")]
    rows = [("Head in world", "#7F7F7F"), ("Eye in head\n(the eye video)", RIGHT),
            ("Gaze in world\n= head + eye", ARROW)]
    fig, axes = plt.subplots(3, 2, figsize=(12, 5.3), sharex=True, sharey=True)
    for c, (title, head, verdict) in enumerate(cases):
        for r, ((label, col), y) in enumerate(zip(rows, (head, eye_mv, head + eye_mv))):
            ax = axes[r, c]
            ax.plot(t * 1000, y, color=col, lw=2.2)
            ax.axvline(0, color=LIGHT, lw=1, ls="--")
            ax.set_ylim(-20, 20)
            ax.set_yticks([-15, 0, 15])
            ax.tick_params(labelsize=12)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if c == 0:
                ax.set_ylabel(label + " [°]", rotation=0, ha="right", va="center", fontsize=15, labelpad=10)
        axes[0, c].set_title(title, fontsize=18, pad=8)
        axes[2, c].text(560, 6 if c == 0 else -14, verdict, ha="right", fontsize=15, color=ARROW,
                        fontweight="bold")
        axes[2, c].set_xlabel("Time from saccade [ms]", fontsize=13)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.9, bottom=0.13, hspace=0.3, wspace=0.12)
    save(fig, "s17_one_eye_movement_two_meanings")


# ------------------------------------------------- slide 18: roadmap, plus one per step
STEPS = [("Pixels", "eye video"), ("Eye", "direction in the eye\n(camera frame)"),
         ("Head", "direction in head\nanatomy"), ("World", "direction in\nthe arena"),
         ("Scene", "what is there")]
LINKS = ["ellipse → 3D\n(conicoid)", "camera on the head\n(3D registration)",
         "head orientation\n(IMU)", "gaze ray into the\narena / screen"]


def roadmap(highlight=None, name="s18_roadmap"):
    fig = plt.figure(figsize=(12, 2.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    w, h, gap = 1.75, 1.15, 0.8
    x0 = (12 - (5 * w + 4 * gap)) / 2
    for i, (head, sub) in enumerate(STEPS):
        x = x0 + i * (w + gap)
        active = highlight is None or i in (highlight, highlight + 1)
        ax.add_patch(FancyBboxPatch((x, 1.15), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=BOX if active else LIGHT, lw=2.4 if active else 1.4))
        ax.text(x + w / 2, 1.15 + h * 0.68, head, ha="center", va="center", fontsize=19,
                color=INK if active else LIGHT, fontweight="bold")
        ax.text(x + w / 2, 1.15 + h * 0.28, sub, ha="center", va="center", fontsize=11.5,
                color=INK if active else LIGHT, linespacing=1.1)
        if i < 4:
            on = highlight is None or i == highlight
            xa = x + w + 0.08
            ax.add_patch(FancyArrowPatch((xa, 1.15 + h / 2), (xa + gap - 0.16, 1.15 + h / 2),
                                         arrowstyle="simple,head_width=1.1,head_length=0.9,tail_width=0.45",
                                         mutation_scale=20, color=ARROW if on else LIGHT, lw=0))
            ax.text(x + w + gap / 2, 0.62, f"{i + 1}  " + LINKS[i], ha="center", va="center",
                    fontsize=12, color=(ARROW if on else LIGHT), linespacing=1.1,
                    fontweight="bold" if highlight == i else "normal")
    save(fig, name)


# ------------------------------------------------- slide 21: fair scoring
def scoring():
    g = np.deg2rad(np.arange(-60, 61, 1.0))
    X, Y = np.meshgrid(g, g)
    nx, ny = np.sin(X) * np.cos(Y), np.sin(Y)
    hor = np.arcsin(nx)
    ver = np.arcsin(np.clip(ny / np.cos(hor), -1, 1))
    err = np.rad2deg(np.hypot(hor - X, ver - Y))

    fig = plt.figure(figsize=(12, 5.3))
    ax = fig.add_axes([0.06, 0.14, 0.34, 0.72])
    for v in np.deg2rad(np.arange(-60, 61, 15)):
        for xs, ys in ((np.full_like(g, v), g), (g, np.full_like(g, v))):
            h_ = np.arcsin(np.sin(xs) * np.cos(ys))
            v_ = np.arcsin(np.clip(np.sin(ys) / np.cos(h_), -1, 1))
            ax.plot(np.rad2deg(xs), np.rad2deg(ys), color=LIGHT, lw=1, ls="--")
            ax.plot(np.rad2deg(h_), np.rad2deg(v_), color=INK, lw=1.3)
    ax.set_xlim(-65, 65)
    ax.set_ylim(-95, 95)
    ax.set_aspect("equal")
    ax.set_xlabel("Horizontal [°]")
    ax.set_ylabel("Vertical [°]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Perfect directions on two charts\ndashed: commanded · solid: Kerr's (θ, φ)", fontsize=14, loc="left")

    ax = fig.add_axes([0.5, 0.14, 0.3, 0.72])
    im = ax.imshow(err, origin="lower", extent=[-60, 60, -60, 60], cmap="turbo", vmin=0, vmax=20)
    ax.set_xlabel("Commanded yaw [°]")
    ax.set_ylabel("Commanded pitch [°]")
    ax.set_title(f"√(Δθ² + Δφ²) for a perfect answer\nmedian {np.median(err):.1f}°, up to {err.max():.0f}°", fontsize=15, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fx = fig.add_axes([0.83, 0.25, 0.165, 0.5])
    fx.axis("off")
    fx.set_xlim(0, 1)
    fx.set_ylim(0, 1)
    rounded_box(fx, 0.05, 0.03, 0.88, 0.94)
    fx.text(0.5, 0.78, "Fair score", ha="center", fontsize=15, fontweight="bold")
    fx.text(0.5, 0.52, r"$\angle(\hat{n}_{true},\,\hat{n}_{est})$", ha="center", fontsize=19)
    fx.text(0.5, 0.22, "the 3D angle\n= 0° here", ha="center", fontsize=13)
    save(fig, "s21_fair_scoring")


# ------------------------------------------------- slide 22: cone -> sphere
def conicoid():
    fig = plt.figure(figsize=(12, 5.3))
    # (1) one frame
    ax = fig.add_axes([0.0, 0.08, 0.31, 0.78])
    blank(ax)
    camera(ax, (0.0, 0.0), angle=0, s=0.17)
    ax.text(0.0, -0.4, "Camera", ha="center", fontsize=13)
    ax.add_patch(plt.Rectangle((0.55, -0.6), 0.02, 1.25, fc=LIGHT, ec="none"))
    ax.text(0.56, 0.78, "Image", ha="center", fontsize=12, color=GREY)
    top, bot = np.array([3.0, 1.3]), np.array([3.0, -0.45])
    for q in (top, bot):
        ax.plot([0.2, q[0]], [0, q[1]], color=GREY, lw=1)
    ax.add_patch(Polygon([[0.2, 0], top, bot], closed=True, fc="#EAF0FA", ec="none"))
    ax.add_patch(Ellipse((0.56, 0.06), 0.07, 0.28, fc=PUPIL, ec=INK, lw=0.8))

    def disc(tt, tb, col, ls):
        a, b = top * tt + [0.2 * (1 - tt), 0], bot * tb + [0.2 * (1 - tb), 0]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=3.5, ls=ls, solid_capstyle="round")
        m = (a + b) / 2
        v = b - a
        n = np.array([-v[1], v[0]])
        n = n / np.linalg.norm(n) * 0.5
        if n[0] > 0:
            n = -n
        thin_arrow(ax, tuple(m), tuple(m + n), col, ls=ls)
    disc(0.84, 0.70, INK, "-")
    disc(0.70, 0.86, GREY, "--")
    ax.text(1.75, -1.05, "Two circles fit the same cone:\none frame is ambiguous", ha="center", fontsize=13)
    ax.set_xlim(-0.35, 3.2)
    ax.set_ylim(-1.4, 1.6)
    fig.text(0.02, 0.9, "1  One ellipse → a cone", fontsize=17)

    # (2) many frames
    ax = fig.add_axes([0.335, 0.08, 0.3, 0.78])
    blank(ax)
    ax.add_patch(plt.Rectangle((-1.75, -1.55), 3.5, 3.1, fill=False, ec=INK, lw=1.2))
    ax.text(-1.7, 1.62, "Image plane", fontsize=12, color=GREY)
    for ang, r in zip(np.deg2rad([15, 70, 130, 200, 250, 310]), [0.85, 1.2, 0.75, 1.05, 1.25, 0.95]):
        u = np.array([np.cos(ang), np.sin(ang)])
        p = r * u
        ax.plot([0, p[0] + 0.33 * u[0]], [0, p[1] + 0.33 * u[1]], color=ARROW, lw=1.1, ls="--")
        minor = 0.36 * np.cos(np.arcsin(min(r / 1.55, 0.95)))
        ax.add_patch(Ellipse(tuple(p), minor, 0.36, angle=np.degrees(ang), fc=PUPIL, ec=INK, lw=0.9))
    ax.plot(0, 0, "o", color=ARROW, ms=8)
    ax.annotate("Eye centre", xy=(-0.04, 0.04), xytext=(-1.65, -1.35), fontsize=12, color=ARROW,
                arrowprops=dict(arrowstyle="-", color=ARROW, lw=0.8))
    ax.text(0, -1.95, "Each ellipse's minor axis\npoints away from one point", ha="center", fontsize=13)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-2.4, 1.8)
    fig.text(0.345, 0.9, "2  Many frames agree", fontsize=17)

    # (3) the sphere
    ax = fig.add_axes([0.66, 0.08, 0.34, 0.78])
    blank(ax)
    R = 1.0
    ax.add_patch(Circle((0, 0), R, fill=False, ec=INK, lw=1.4))
    for k, a in enumerate(np.deg2rad([-150, -112, -72])):
        u = np.array([np.cos(a), np.sin(a)])
        p = R * u
        t = np.array([-u[1], u[0]]) * 0.24
        ax.plot([p[0] - t[0], p[0] + t[0]], [p[1] - t[1], p[1] + t[1]],
                color=INK if k == 1 else LIGHT, lw=4, solid_capstyle="round")
        if k == 1:
            gaze_tip = p * 1.8
            thin_arrow(ax, (0, 0), tuple(gaze_tip), INK, lw=1.8)
    ax.plot(0, 0, "o", color=ARROW, ms=8)
    ax.text(0.12, 0.05, "Sphere\ncentre", fontsize=12, color=ARROW)
    ax.text(-0.72, -1.85, "Gaze", fontsize=14)
    ax.plot([0, 0], [0, 1.3], color=LIGHT, lw=0.8, ls="--")
    rounded_box(ax, 0.45, -2.25, 1.7, 0.85, lw=1.8)
    ax.text(1.3, -1.82, r"$\hat{n} = \frac{\mathbf{p} - \mathbf{c}}{\|\mathbf{p} - \mathbf{c}\|}$",
            ha="center", va="center", fontsize=19)
    ax.text(-0.1, -2.65, "Pupil circles lie on one sphere: the right circle\nin every frame; "
                         "independent of eye distance and pupil size",
            ha="center", fontsize=12, va="top")
    ax.set_xlim(-1.9, 2.3)
    ax.set_ylim(-3.4, 1.4)
    fig.text(0.675, 0.9, "3  One sphere fits all", fontsize=17)

    for x in (0.305, 0.635):
        fig.patches.append(FancyArrowPatch((x, 0.5), (x + 0.03, 0.5), transform=fig.transFigure,
                                           arrowstyle="simple,head_width=1.1,head_length=0.9,tail_width=0.45",
                                           mutation_scale=20, color=ARROW, lw=0))
    fig.text(0.01, 0.015, "Safaee-Rad et al. 1992; Świrski & Dodgson 2013", fontsize=9, color=INK)
    save(fig, "s22_cone_to_sphere")


two_meanings()
roadmap()
for i in range(4):
    roadmap(highlight=i, name=f"s18_roadmap_step{i + 1}")
scoring()
conicoid()
