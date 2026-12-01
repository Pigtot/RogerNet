# Draw the four inference steps of RogerNet's released ball-only transformer.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUTPUT = Path(__file__).with_name("ball-forecast-algorithm")
WIDTH, HEIGHT = 252, 177  # PDF page in points, exactly one 3.5-inch column.
plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "figure.facecolor": "white"})


def main():
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    steps = [
        ("Human ball marks", "Past 1 s · up to eight marks"),
        ("Encode each mark", "Relative x and y · visibility · time"),
        ("Transformer encoder", "One layer · four attention heads"),
        ("Predict image positions", "Last visible position + learned offsets\n+0.20 s and +0.50 s"),
    ]
    for row, (heading, detail) in enumerate(steps):
        y = 2 + row * 43
        height = 42 if row == len(steps) - 1 else 30
        ax.add_patch(Rectangle((19, y), 214, height, lw=0.7, ec="black", fc="white"))
        ax.text(WIDTH / 2, y + 8.6, heading, size=11, weight="bold", va="center", ha="center")
        ax.text(WIDTH / 2, y + 16.0, detail, size=9.8, va="top", ha="center", linespacing=1.0)
        if row < len(steps) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (WIDTH / 2, y + height),
                    (WIDTH / 2, y + 43),
                    arrowstyle="-|>",
                    shrinkA=0,
                    shrinkB=0.3,
                    mutation_scale=6.7,
                    lw=0.75,
                    color="black",
                )
            )
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=720)
    fig.savefig(OUTPUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
