# Redraw the single-column network schematics and their printable atlas using the project venv.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
WIDTH = 252  # One 3.5-inch column, in points.
plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "figure.facecolor": "white"})

# Each row is one computation. Parallel boxes are separate inputs or output heads.
# Diagrams are per example, so the batch dimension is omitted throughout.
MODELS = [
    (
        "ball-transformer",
        "Ball transformer",
        "Match labels",
        [
            [("Ball marks", "8 rows × 4 features in the past second")],
            [("Embed each mark", "4 → 32 values · add one summary token")],
            [("Attend across visible marks", "1 encoder layer · 4 heads · width 32")],
            [("Read the summary", "32 → 4 offsets · two image positions (px)")],
        ],
    ),
    (
        "rogernet-v2",
        "RogerNet v2 · ordered readout",
        "Match labels",
        [
            [("Eight ball-mark slots", "Horizontal and vertical offsets, visibility and time")],
            [
                ("Ball mark", "4 original features"),
                ("Local motion", "2 rates, time gap, valid flag"),
            ],
            [("Add the two embeddings", "32 values per mark · 1 encoder layer · 4 heads")],
            [("Keep eight slots in time order", "32 → 4 values per slot · zero missing slots")],
            [("Predict two image positions", "8 × 4 → 32 → 4 offsets · rescale to pixels")],
        ],
    ),
    (
        "half-second",
        "Half-second ball specialist",
        "Match labels",
        [
            [("Ball, racket and recent motion", "8 slots × 24 features from the observed second")],
            [("Embed each mark", "24 → 48 values · add a summary token")],
            [("Attend across visible marks", "2 encoder layers · 4 heads · width 48")],
            [("Read the summary", "48 → 2 offsets from the last visible ball")],
            [("One image position", "x and y at +0.5 s · rescale to pixels")],
        ],
    ),
    (
        "ball-gru",
        "Ball GRU",
        "Match labels",
        [
            [("Ball marks in time order", "8 rows × 4 features in the past second")],
            [("Update memory at each row", "One gated recurrent unit · 32 memory values")],
            [("Read the final memory", "32 → 4 offsets from the last visible mark")],
            [("Two image positions", "x, y in pixels at +0.2 and +0.5 s")],
        ],
    ),
    (
        "racket-attention",
        "Ball–racket cross-attention",
        "Match labels",
        [
            [
                ("Ball queries", "8 × 4 features"),
                ("Racket keys and values", "5 points + time per row"),
            ],
            [
                (
                    "Add racket information to each ball mark",
                    "4 attention heads · skip missing racket keys",
                )
            ],
            [("Summarize the ball sequence", "1 encoder layer · width 32 · summary token")],
            [("Two image positions", "x, y in pixels at +0.2 and +0.5 s")],
        ],
    ),
    (
        "inverted-transformer",
        "Inverted transformer",
        "Match labels",
        [
            [("Transpose the ball-mark table", "8 rows × 4 features → 4 feature histories")],
            [("Embed each feature’s history", "8 → 32 values · add a learned feature label")],
            [("Attend across the four features", "1 encoder layer · 4 heads · width 32")],
            [("Read the x and y tokens", "Two offsets per axis → two image positions (px)")],
        ],
    ),
    (
        "tsmixer",
        "TSMixer",
        "Match labels",
        [
            [("Ball-mark table", "8 times × 4 features")],
            [("Mix across times", "8 → 80 → 8 for each feature")],
            [("Mix across features", "4 → 80 → 4 at each time · 4 time/feature blocks")],
            [("Read x and y histories", "8 → 2 offsets per axis · two image positions (px)")],
        ],
    ),
    (
        "flight-pinn",
        "Continuous-time flight PINN",
        "Simulated free flight",
        [
            [("3D ball history", "20 rows × 5 features"), ("Query time", "Seconds ÷ 0.5 s")],
            [("Condition on the shot and query time", "Transformer context (32) + one time value")],
            [("Evaluate a smooth field", "33 → 128 → 128 → 128 → 6 · tanh")],
            [("Ball position", "3 coordinates (m)"), ("Ball velocity", "3 components (m/s)")],
        ],
    ),
    (
        "match-pinn",
        "Match PINN adapter",
        "Match labels + simulated prior",
        [
            [("Observed image coordinates", "8 × (x, y, visible, time) → 32 values")],
            [("Learn a context for this clip", "32 → 64 → 32 · tanh")],
            [("Query the frozen flight field", "4 query times × 6 state features")],
            [("Learn a screen-coordinate readout", "24 → 14 · seven normalized x, y endpoints")],
        ],
    ),
    (
        "rally-transformer",
        "Joint rally transformer",
        "Simulated rallies",
        [
            [("Ball and both players", "50 frames × 11 features · previous 1 s")],
            [("Embed frames and their time slots", "11 → 128 values · add one summary token")],
            [("Attend across 50 frames", "3 layers · 4 heads · summary width 128")],
            [
                ("Path means", "K × 50 × 7"),
                ("Log spreads", "K × 50 × 3"),
                ("Mode scores", "K values"),
            ],
        ],
    ),
    (
        "rally-gru",
        "Joint rally GRU",
        "Simulated rallies",
        [
            [("Ball and both players", "50 frames × 11 features · previous 1 s")],
            [("Update memory frame by frame", "Two recurrent layers · width 128")],
            [("Read the final memory", "128 values feed three learned heads")],
            [("Path mean", "50 × 7"), ("Log spreads", "50 × 3"), ("Mode score", "1 value")],
        ],
    ),
    (
        "shot-mixture",
        "Shot mixture network",
        "Simulated racket contacts",
        [
            [("Ball and player state at contact", "12 values from one simulated racket strike")],
            [("Align and scale the state", "Place each hitter on the same half of the court")],
            [
                (
                    "Learn the outgoing velocity distribution",
                    "12 → 128 → 128 → 21 · GELU activations",
                )
            ],
            [
                ("Velocity means", "3 × 3 (m/s)"),
                ("Axis spreads", "3 × 3 (m/s)"),
                ("Mode weights", "3 probabilities"),
            ],
        ],
    ),
    (
        "timing-transformer",
        "Timing transformer",
        "Generated timing inputs",
        [
            [("Random input sequence", "64 rows × 16 features")],
            [("Embed and attend across rows", "16 → 256 · 4 encoder layers · 8 heads")],
            [("Read the final row", "256 → 12 values")],
            [("Toy output", "Six pairs of numbers · no physical units")],
        ],
    ),
]


def centres(count):
    """Divide the column evenly, preserving space for legible connector paths."""
    gutter = 4
    box_width = (WIDTH - 8 - (count - 1) * gutter) / count
    return [(4 + i * (box_width + gutter) + box_width / 2, box_width) for i in range(count)]


def join(ax, before, after, y):
    """Route shared outputs or inputs through a single branch line."""
    mid = y + 6
    terminals = before + after
    if len(terminals) > 2:
        ax.plot([min(terminals), max(terminals)], [mid, mid], color="black", lw=0.65)
    for x in before:
        ax.plot([x, x], [y, mid], color="black", lw=0.65)
    for x in after:
        ax.add_patch(
            FancyArrowPatch(
                (x, mid),
                (x, y + 13),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0.35,
                mutation_scale=5.5,
                color="black",
                lw=0.7,
            )
        )


def draw(title, data_source, rows):
    height = 39 + len(rows) * 47
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    ax.text(WIDTH / 2, 9.5, title, fontsize=14, ha="center", va="center", weight="bold")
    ax.text(
        WIDTH / 2,
        24,
        f"Architecture schematic · {data_source}",
        fontsize=9.4,
        ha="center",
        va="center",
    )
    for index, row in enumerate(rows):
        y = 35 + index * 47
        slots = centres(len(row))
        for (heading, note), (cx, width) in zip(row, slots, strict=True):
            ax.add_patch(
                Rectangle(
                    (cx - width / 2, y),
                    width,
                    34,
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.65,
                )
            )
            ax.text(cx, y + 10, heading, fontsize=10.3, weight="bold", ha="center", va="center")
            ax.text(cx, y + 24, note, fontsize=9.3, ha="center", va="center")
        if index + 1 < len(rows):
            join(ax, [x for x, _ in slots], [x for x, _ in centres(len(rows[index + 1]))], y + 34)
    return fig


if __name__ == "__main__":
    with PdfPages(
        OUT / "network-atlas.pdf",
        metadata={"Title": "RogerNet network atlas", "CreationDate": None},
    ) as pdf:
        for slug, title, data_source, rows in MODELS:
            figure = draw(title, data_source, rows)
            pdf.savefig(figure)
            figure.savefig(OUT / f"{slug}.png", dpi=720)
            plt.close(figure)
