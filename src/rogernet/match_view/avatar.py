# Draw an articulated tennis character from visible, projected body joints.
from __future__ import annotations

from math import dist, hypot
from statistics import median

INK = "#222222"
BODY = "#c5c5c5"
JERSEY = "#eeeeee"
JERSEY_SHADE = "#a1a1a1"
SHORTS = "#535353"
SHOES = "#f7f7f7"


def _between(a, b, fraction):
    return tuple(x + fraction * (y - x) for x, y in zip(a, b))


def _circle(draw, p, r, color):
    x, y = p
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _taper(draw, a, b, r1, r2, color):
    """A limb tapers from one joint to the next even when the player leans."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if length:
        nx, ny = -dy / length, dx / length
        draw.polygon(
            [(x + nx * r, y + ny * r) for (x, y), r in ((a, r1), (b, r2), (b, -r2), (a, -r1))],
            fill=color,
        )
    _circle(draw, a, r1, color)
    _circle(draw, b, r2, color)


def _scale(xy):
    # The median of several limb lengths remains usable with a foreshortened arm or bent knees.
    lengths = [("neck", "root", 0.52)]
    for side in ("left", "right"):
        for a, b, metres in (
            ("hip", "knee", 0.44),
            ("knee", "ankle", 0.42),
            ("shoulder", "elbow", 0.31),
        ):
            lengths.append((f"{side}_{a}", f"{side}_{b}", metres))
    estimates = [dist(xy[a], xy[b]) / metres for a, b, metres in lengths if a in xy and b in xy]
    return max(8, median(estimates)) if estimates else 12


def draw_avatar(draw, xy, color, *, depths=None):
    """Dress observed joints in a stylized kit. Larger optional depth values face the viewer."""
    if not xy:
        return
    s = _scale(xy)
    edge = max(0.6, 0.012 * s)

    def segment(a, b, r1, r2, fill):
        _taper(draw, a, b, r1 * s + edge, r2 * s + edge, INK)
        _taper(draw, a, b, r1 * s, r2 * s, fill)

    def leg(side):
        hip, knee, ankle = (xy.get(f"{side}_{name}") for name in ("hip", "knee", "ankle"))
        if hip is not None and knee is not None:
            segment(hip, knee, 0.080, 0.052, BODY)
            segment(hip, _between(hip, knee, 0.55), 0.108, 0.087, SHORTS)
        if knee is not None and ankle is not None:
            segment(knee, ankle, 0.054, 0.035, BODY)
            _taper(draw, _between(knee, ankle, 0.72), ankle, 0.045 * s, 0.042 * s, SHOES)
        if ankle is not None:
            # The detector has no toe landmarks. Centre the shoe on the observed ankle.
            x, y = ankle
            draw.ellipse(
                (x - 0.084 * s, y - 0.036 * s, x + 0.084 * s, y + 0.045 * s),
                fill=SHOES,
                outline=INK,
            )

    def arm(side):
        shoulder, elbow, wrist = (
            xy.get(f"{side}_{name}") for name in ("shoulder", "elbow", "wrist")
        )
        if shoulder is not None and elbow is not None:
            segment(shoulder, elbow, 0.065, 0.043, BODY)
            segment(shoulder, _between(shoulder, elbow, 0.39), 0.083, 0.069, JERSEY)
        if elbow is not None and wrist is not None:
            segment(elbow, wrist, 0.047, 0.029, BODY)
            _taper(
                draw,
                _between(elbow, wrist, 0.76),
                _between(elbow, wrist, 0.89),
                0.039 * s,
                0.035 * s,
                SHOES,
            )
        if wrist is not None:
            _circle(draw, wrist, max(0.7, 0.043 * s), BODY)

    sides = ("left", "right")
    # Paint the rear arm behind the jersey when the 3D estimate supplies depth.
    ordered = sorted(sides, key=lambda side: (depths or {}).get(f"{side}_elbow", 0.0))
    for side in ordered:
        leg(side)
    arm(ordered[0])

    neck, root = xy.get("neck"), xy.get("root")
    if neck is not None and root is not None:
        segment(neck, root, 0.092, 0.099, JERSEY)
        for side in sides:
            shoulder, hip = xy.get(f"{side}_shoulder"), xy.get(f"{side}_hip")
            if shoulder is not None and hip is not None:
                draw.polygon(
                    (neck, shoulder, hip, root), fill=JERSEY if side == ordered[1] else JERSEY_SHADE
                )
                draw.line((shoulder, hip), fill=INK, width=max(1, round(edge)))
                draw.line(
                    (_between(shoulder, hip, 0.17), _between(neck, root, 0.30)),
                    fill=color,
                    width=max(1, round(0.027 * s)),
                )
    arm(ordered[1])

    head = xy.get("head")
    if head is not None:
        x, y = head
        # Headband and hair stay legible from either side of the court.
        w, h = max(1.1, 0.095 * s), max(1.4, 0.125 * s)
        box = (x - w, y - h, x + w, y + h)
        draw.ellipse(box, fill=BODY, outline=INK)
        draw.chord(box, start=190, end=350, fill=INK)
        draw.line(
            ((x - w * 0.90, y - h * 0.20), (x + w * 0.90, y - h * 0.20)),
            fill=color,
            width=max(1, round(h * 0.26)),
        )
