# ------------------------------------------------------------
# report.py — a readable PDF: every figure + three plain-language answers.
#
# For each figure the reader gets:
#   1. What am I looking at?
#   2. Which parts are observed and which are predicted?
#   3. What can this figure tell me — and what can it NOT establish?
# Text pages come first (what is learned / simulated / uncertain). Figures are embedded as the
# saved PNGs, so the PDF shows exactly the files on disk.
# ------------------------------------------------------------

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rogernet.plotting.style import INK, MUTED, PAPER  # noqa: E402

A4 = (8.27, 11.69)


def _wrap(s: str, width: int) -> str:
    return "\n".join(textwrap.fill(p, width) if p.strip() else "" for p in s.split("\n"))


def _emit(pdf: PdfPages, fig, pages: list | None) -> None:
    pdf.savefig(fig)
    if pages is not None:
        pages.append(fig)
    else:
        plt.close(fig)


def text_page(pdf: PdfPages, title: str, blocks: list[tuple[str, str]], label: str,
              pages: list | None = None) -> None:
    """A page of headed paragraphs; continues on a new page when full."""
    fig = plt.figure(figsize=A4, facecolor=PAPER)
    fig.text(0.07, 0.955, title, fontsize=16, weight="bold", color=INK, va="top")
    y = 0.91
    for head, body in blocks:
        wrapped = _wrap(body, 95)
        n = wrapped.count("\n") + 1
        need = 0.03 + 0.0158 * n
        if y - need < 0.06:
            fig.text(0.07, 0.025, label, fontsize=7.5, color=MUTED)
            _emit(pdf, fig, pages)
            fig = plt.figure(figsize=A4, facecolor=PAPER)
            fig.text(0.07, 0.955, title + " (continued)", fontsize=13, weight="bold", color=INK, va="top")
            y = 0.92
        fig.text(0.07, y, head, fontsize=11, weight="bold", color=INK, va="top")
        fig.text(0.07, y - 0.022, wrapped, fontsize=9.2, color=INK, va="top", linespacing=1.35)
        y -= need + 0.02
    fig.text(0.07, 0.025, label, fontsize=7.5, color=MUTED)
    _emit(pdf, fig, pages)


def figure_page(pdf: PdfPages, png: Path, title: str, qa: dict[str, str], label: str,
                pages: list | None = None) -> None:
    """Figure image on top, the three answers underneath (portrait A4)."""
    img = mpimg.imread(png)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=A4, facecolor=PAPER)
    fig.text(0.06, 0.965, title, fontsize=13, weight="bold", color=INK, va="top")
    text_h = 0.27
    avail_w, avail_h = 0.90, 0.95 - text_h - 0.06
    aspect = (h / w) * (A4[0] / A4[1])           # image height in page-fraction per unit width
    iw = min(avail_w, avail_h / aspect)
    ih = iw * aspect
    ax = fig.add_axes([0.05 + (avail_w - iw) / 2, 0.95 - ih - 0.01, iw, ih])
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    y = 0.95 - ih - 0.03
    for q in ("What am I looking at?", "Observed or predicted?", "What can it tell me, and what not?"):
        body = _wrap(qa.get(q, ""), 105)
        fig.text(0.06, y, q, fontsize=9.5, weight="bold", color=INK, va="top")
        fig.text(0.06, y - 0.017, body, fontsize=8.4, color=INK, va="top", linespacing=1.3)
        y -= 0.03 + 0.0135 * (body.count("\n") + 1)
    fig.text(0.06, 0.02, label, fontsize=7.5, color=MUTED)
    _emit(pdf, fig, pages)


def build_pdf(out: Path, title: str, intro: list[tuple[str, str]], figures: list[dict], label: str,
              page_png_dir: Path | None = None) -> Path:
    """figures: [{"png": Path, "title": str, "qa": {question: answer}}].

    page_png_dir: also save every PDF page as a PNG there (for checking layout by eye).
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    pages: list | None = [] if page_png_dir is not None else None
    with PdfPages(out, metadata={"Title": title, "CreationDate": None, "ModDate": None}) as pdf:
        text_page(pdf, title, intro, label, pages)
        for f in figures:
            figure_page(pdf, Path(f["png"]), f["title"], f["qa"], label, pages)
    if pages is not None:
        page_png_dir.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(pages):
            fig.savefig(page_png_dir / f"page_{i + 1:02d}.png", dpi=110, metadata={"Software": None})
            plt.close(fig)
    return out
