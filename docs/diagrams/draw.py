# Draw RogerNet's two documentation diagrams. Run with .venv/bin/python docs/diagrams/draw.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from rogernet.plotting.style import INK, LABELS, MUTED, PAPER

OUT = Path(__file__).resolve().parent
TEAL, PALE_TEAL = "#08675b", "#e4f2ec"
BLUE, PALE_BLUE = "#345d8a", "#eaf0f7"
OCHRE, PALE_OCHRE = "#915326", "#f8ecdf"
RULE = "#c4d1cd"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def canvas(height, question, subtitle):
    # Draw in point units, with the origin at the top left.
    fig = plt.figure(figsize=(760 / 72, height / 72), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 760), ylim=(height, 0))
    ax.axis("off")
    label(ax, 22, 29, question, 22, bold=True)
    label(ax, 22, 57, subtitle, 12.5, color=MUTED)
    ax.plot([22, 738], [height - 36] * 2, color=RULE, lw=0.8)
    label(ax, 22, height - 18, LABELS["concept"], 9.5, color=MUTED, bold=True)
    return fig, ax


def label(ax, x, y, s, size, *, bold=False, color=INK, ha="left"):
    ax.text(
        x,
        y,
        s,
        size=size,
        color=color,
        weight="bold" if bold else "normal",
        va="center",
        ha=ha,
        linespacing=1.32,
    )


def marks(ax, xs, ys, symbol, color, size=35, fill=True):
    ax.scatter(
        xs,
        ys,
        marker=symbol,
        s=size,
        facecolors=color if fill else PAPER,
        edgecolors=color,
        linewidths=1.7,
        zorder=4,
    )


def draw_symbol(ax, x, y, track, color):
    # Each thumbnail is a drawing made for this guide.
    def line(points, *, lw=1.8, ls="-"):
        xs, ys = zip(*points, strict=True)
        ax.plot(
            [x + p for p in xs], [y + p for p in ys], c=color, lw=lw, ls=ls, solid_capstyle="round"
        )

    if track == "flight":
        line([(-20, 11), (-13, 1), (-6, -5), (0, -8), (5, -8), (12, -5), (20, 2)])
        marks(ax, [x - 14, x + 12], [y + 2, y - 5], "o", color, 15)
    elif track == "pixels":
        ax.add_patch(Rectangle((x - 20, y - 13), 40, 26, fill=False, ec=color, lw=1.5))
        marks(ax, [x - 11, x - 2, x + 9], [y + 6, y + 1, y - 4], "o", color, 12)
    elif track == "rally":
        line([(-20, 11), (-11, 1), (-4, -3)])
        line([(-4, -3), (2, -9), (10, -12), (19, -12)])
        line([(-4, -3), (3, -2), (12, 3), (20, 10)], ls="--")
        marks(ax, [x - 4], [y - 3], "o", color, 15)
    else:
        marks(ax, [x - 1], [y - 12], "o", color, 24, fill=False)
        line([(-1, -6), (1, 3), (-7, 13)])
        line([(1, 3), (7, 8), (14, 10)])
        line([(-12, -2), (-7, -5), (-1, -6), (5, -2), (14, -7)])


def export(fig, stem, caption):
    fig.savefig(OUT / f"{stem}.png", dpi=144, facecolor=PAPER)
    fig.savefig(OUT / f"{stem}.pdf", facecolor=PAPER, metadata={"CreationDate": None})
    (OUT / f"{stem}.caption.md").write_text(f"# {stem.replace('-', ' ').title()}\n\n{caption}\n")
    plt.close(fig)


def project_map():
    fig, ax = canvas(
        408,
        "What can you explore in RogerNet?",
        "Pick a starting point on the left. Follow the arrow to its tennis question.",
    )
    label(ax, 92, 89, "STARTING POINT", 10, bold=True, color=MUTED)
    label(ax, 367, 89, "WHAT IT HELPS YOU STUDY", 10, bold=True, color=MUTED)
    rows = [
        (
            "flight",
            "Simulated ball flights",
            "Known 3D paths in metres",
            "Can physics predict the rest of a shot?",
            "Compare a fitted flight model with networks.",
        ),
        (
            "pixels",
            "RacketVision labels",
            "Human marks on broadcast frames",
            "Where will the ball appear on screen?",
            "Forecast its position 0.2 and 0.5 seconds ahead.",
        ),
        (
            "rally",
            "Simulated rallies",
            "Ball and two players on a virtual court",
            "How might the next exchange unfold?",
            "Compare possible returns or animate a swing.",
        ),
        (
            "pose",
            "Real match replay",
            "Local video and estimated player poses",
            "How are the players moving now?",
            "View their poses alongside one possible return.",
        ),
    ]
    for i, (track, name, source, question, purpose) in enumerate(rows):
        y = 130 + 65 * i
        color, tint = (TEAL, PALE_TEAL) if track in ("flight", "rally") else (BLUE, PALE_BLUE)
        ax.plot([22, 738], [y - 27] * 2, color=RULE, lw=0.8)
        ax.add_patch(Rectangle((22, y - 16), 55, 36, fc=tint, ec="none"))
        draw_symbol(ax, 49.5, y + 2, track, color)
        label(ax, 92, y - 7, name, 15.5, bold=True)
        label(ax, 92, y + 14, source, 11.5, color=MUTED)
        ax.annotate(
            "",
            xy=(350, y + 2),
            xytext=(330, y + 2),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5},
        )
        label(ax, 367, y - 7, question, 15, bold=True, color=color)
        label(ax, 367, y + 14, purpose, 11.5, color=MUTED)
    export(
        fig,
        "project-map",
        "Follow each row from its source to its question. The simulated tracks provide known "
        "ball paths and player movement, while RacketVision supplies human ball marks on video. "
        "In the replay, the poses are estimates and the drawn return is one possible reply.",
    )


def forecast_cutoff():
    fig, ax = canvas(
        390,
        "When does a ball forecast stop using observations?",
        "Imagine pausing a rally mid-shot. The model uses the previous second to place two future guesses.",
    )

    # True relative time sets the horizontal positions. The vertical rows distinguish events.
    def time_x(seconds):
        return 137 + (seconds + 1) * 367

    cutoff = time_x(0)
    ax.add_patch(Rectangle((123, 88), cutoff - 123, 124, fc=PALE_TEAL, ec="none"))
    ax.add_patch(Rectangle((cutoff, 88), 738 - cutoff, 124, fc=PALE_OCHRE, ec="none"))
    label(ax, 139, 104, "AVAILABLE AT THE CUTOFF", 10.5, bold=True, color=TEAL)
    label(ax, cutoff + 11, 104, "CHECKED AFTERWARD", 10.5, bold=True, color=OCHRE)
    label(ax, 22, 139, "Human label", 12.5)
    label(ax, 22, 183, "Forecast for", 12.5)
    for y in (139, 183):
        ax.plot([133, 725], [y, y], c=RULE, lw=0.9)
    for horizon in (0.20, 0.50):
        # The shaded boxes cover the permitted time range for matching each manual label.
        ax.add_patch(
            Rectangle(
                (time_x(horizon - 0.06), 126),
                0.12 * 367,
                26,
                facecolor="none",
                ec=OCHRE,
                ls=":",
                lw=1.55,
            )
        )
        marks(ax, [time_x(horizon)], [183], "D", OCHRE, 46)
    observed = [-0.94, -0.72, -0.46, -0.17, -0.04]
    marks(ax, [time_x(t) for t in observed], [139] * len(observed), "o", TEAL, 38)
    marks(ax, [time_x(0.22)], [139], "o", OCHRE, 38, fill=False)
    ax.plot([cutoff, cutoff], [83, 215], c=INK, lw=1.6)
    for moment, s in [(-1, "−1.0 s"), (0, "Cutoff (0 s)"), (0.2, "+0.20 s"), (0.5, "+0.50 s")]:
        x = time_x(moment)
        ax.plot([x, x], [208, 214], c=INK, lw=1)
        label(ax, x, 228, s, 11.5, bold=moment == 0, ha="center")
    ax.plot([22, 738], [254, 254], color=RULE, lw=0.8)
    label(ax, 22, 276, "At +0.20 s, score the guess", 15.3, bold=True)
    label(
        ax,
        22,
        315,
        "A visible label at +0.22 s is close enough.\nMeasure the distance to it in image pixels.",
        12.7,
        color=MUTED,
    )
    label(ax, 393, 276, "At +0.50 s, leave it unscored", 15.3, bold=True)
    label(
        ax,
        393,
        315,
        "The dotted box spans 0.06 s on either side.\nHere it contains no visible ball label.",
        12.7,
        color=MUTED,
    )
    export(
        fig,
        "forecast-cutoff",
        "This invented example uses the real RacketVision experiment's timing rules. "
        "Circles mark the times of human ball labels, and diamonds mark the two times the model "
        "predicts at the cutoff. A guess is scored only if the nearest visible label falls "
        "within 0.06 seconds of its requested time, with coverage "
        "reported separately for each horizon.",
    )


if __name__ == "__main__":
    project_map()
    forecast_cutoff()
