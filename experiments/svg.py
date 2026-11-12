"""Minimal stdlib SVG charts for the report figures.

Spec: docs/spec/content_and_eval.md §2.13. numpy/matplotlib are not installed, so every figure is
hand-written SVG: line (with min-max bands and marker lines), scatter, grouped bars, log-y, and a
small-multiples grid. Every chart has a title, axis labels, a legend, and an optional note line at
the bottom that carries the source mode and any SIMULATED/PROJECTED flag. Colours are Okabe-Ito
(colour-blind safe).

`to_pdf` renders one of these SVGs as a one-page vector PDF (stdlib only, base-14 Helvetica), so
the LaTeX report can include the figures without rsvg/cairo/matplotlib:
    python3 -B -m experiments.svg OUT_DIR FILE.svg ...   writes OUT_DIR/FILE.pdf for each SVG.
"""

import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import zlib
from xml.sax.saxutils import escape, quoteattr

WIDTH, HEIGHT = 640, 400
LEFT, RIGHT, TOP, BOTTOM = 72, 20, 64, 72          # plot-area margins (title + legend on top)
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
           "#CC79A7", "#56B4E9", "#F0E442", "#000000")
TICKS = 5
FONT = "font-family='sans-serif' font-size='11'"


def line_chart(series: dict[str, list[tuple[float, float]]], *, title: str, xlabel: str,
               ylabel: str, note: str = "", logy: bool = False, band: dict | None = None,
               vlines: tuple = ()) -> str:
    """Line chart; band maps a series name to (lo, hi) lists; vlines marks x positions."""
    band = band or {}
    extra = [(x, v) for name, (lo, hi) in band.items()
             for (x, _), low, high in zip(series.get(name, []), lo, hi) for v in (low, high)]
    sx, sy, parts = _axes(series, extra, xlabel, ylabel, logy, vlines)
    for i, (name, points) in enumerate(series.items()):
        colour = PALETTE[i % len(PALETTE)]
        if name in band:
            lo, hi = band[name]
            xs = [p[0] for p in points]
            edge = list(zip(xs, hi)) + list(zip(xs, lo))[::-1]
            parts.append(f"<polygon points='{_path(edge, sx, sy)}' fill='{colour}' "
                         "fill-opacity='0.2' stroke='none'/>")
        parts.append(f"<polyline points='{_path(points, sx, sy)}' fill='none' "
                     f"stroke='{colour}' stroke-width='2'/>")
    for x in vlines:
        parts.append(f"<line x1='{sx(x):.1f}' x2='{sx(x):.1f}' y1='{TOP}' "
                     f"y2='{HEIGHT - BOTTOM}' stroke='#555' stroke-dasharray='4 3'/>")
    return _document(title, note, list(series), parts)


def scatter(series: dict[str, list[tuple[float, float]]], *, title: str, xlabel: str,
            ylabel: str, note: str = "", logy: bool = False) -> str:
    """Scatter plot, one colour per series."""
    sx, sy, parts = _axes(series, [], xlabel, ylabel, logy, ())
    for i, points in enumerate(series.values()):
        colour = PALETTE[i % len(PALETTE)]
        parts += [f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='3' fill='{colour}' "
                  "fill-opacity='0.8'/>" for x, y in points if not (logy and y <= 0)]
    return _document(title, note, list(series), parts)


def grouped_bars(groups: list[str], series: dict[str, list[float]], *, title: str, ylabel: str,
                 note: str = "") -> str:
    """Grouped bar chart: one group per label, one bar per series (value axis includes 0)."""
    values = [v for vals in series.values() for v in vals] + [0.0]
    yticks = _nice_ticks(min(values), max(values))
    sy = _scale(yticks[0], yticks[-1], HEIGHT - BOTTOM, TOP)
    parts = _y_axis(yticks, sy, ylabel, "")
    slot = (WIDTH - LEFT - RIGHT) / max(1, len(groups))
    bar = slot * 0.8 / max(1, len(series))
    for g, label in enumerate(groups):
        left = LEFT + g * slot + slot * 0.1
        parts.append(_text(left + slot * 0.4, HEIGHT - BOTTOM + 16, label, "middle"))
        for i, vals in enumerate(series.values()):
            if g < len(vals):
                top, bottom = sorted((sy(vals[g]), sy(0)))
                parts.append(f"<rect x='{left + i * bar:.1f}' y='{top:.1f}' "
                             f"width='{bar * 0.95:.1f}' height='{bottom - top:.1f}' "
                             f"fill='{PALETTE[i % len(PALETTE)]}'/>")
    parts.append(f"<line x1='{LEFT}' x2='{WIDTH - RIGHT}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' "
                 "stroke='#000'/>")
    return _document(title, note, list(series), parts)


def grid(svgs: list[str], cols: int = 3) -> str:
    """Tile several SVG charts into one SVG (nested <svg> elements)."""
    cols = max(1, min(cols, len(svgs) or 1))
    rows = math.ceil(len(svgs) / cols)
    tiles = [svg.replace("<svg ", f"<svg x='{(i % cols) * WIDTH}' y='{(i // cols) * HEIGHT}' ", 1)
             for i, svg in enumerate(svgs)]
    return _wrap(cols * WIDTH, max(1, rows) * HEIGHT, "".join(tiles))


def save(path: str, svg: str) -> None:
    """Write an SVG file, creating parent directories."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)


def _axes(series: dict, extra: list, xlabel: str, ylabel: str, logy: bool, vlines: tuple):
    """Scales and axis elements for an x/y chart; returns (sx, sy, parts)."""
    points = [p for pts in series.values() for p in pts] + list(extra)
    xs = [x for x, _ in points] + list(vlines)
    ys = [y for _, y in points if not (logy and y <= 0)]
    xticks = _nice_ticks(min(xs, default=0.0), max(xs, default=1.0))
    sx = _scale(xticks[0], xticks[-1], LEFT, WIDTH - RIGHT)
    if logy:
        lo = math.floor(math.log10(min(ys, default=1.0)))
        hi = max(lo + 1, math.ceil(math.log10(max(ys, default=10.0))))
        yticks = [10.0 ** k for k in range(lo, hi + 1)]
        linear = _scale(lo, hi, HEIGHT - BOTTOM, TOP)

        def sy(y: float) -> float:
            """Log-scale map; non-positive values sit on the x axis."""
            return linear(math.log10(y)) if y > 0 else HEIGHT - BOTTOM
    else:
        yticks = _nice_ticks(min(ys, default=0.0), max(ys, default=1.0))
        sy = _scale(yticks[0], yticks[-1], HEIGHT - BOTTOM, TOP)
    parts = _y_axis(yticks, sy, ylabel, xlabel)
    for x in xticks:
        parts.append(f"<line x1='{sx(x):.1f}' x2='{sx(x):.1f}' y1='{HEIGHT - BOTTOM}' "
                     f"y2='{HEIGHT - BOTTOM + 4}' stroke='#000'/>")
        parts.append(_text(sx(x), HEIGHT - BOTTOM + 16, _fmt(x), "middle"))
    return sx, sy, parts


def _y_axis(yticks: list[float], sy, ylabel: str, xlabel: str) -> list[str]:
    """Frame, horizontal grid lines with y tick labels, and the two axis labels."""
    bottom, mid_y = HEIGHT - BOTTOM, (TOP + HEIGHT - BOTTOM) / 2
    parts = [f"<rect x='{LEFT}' y='{TOP}' width='{WIDTH - LEFT - RIGHT}' "
             f"height='{bottom - TOP}' fill='none' stroke='#000'/>"]
    for y in yticks:
        parts.append(f"<line x1='{LEFT}' x2='{WIDTH - RIGHT}' y1='{sy(y):.1f}' y2='{sy(y):.1f}' "
                     "stroke='#ddd'/>")
        parts.append(_text(LEFT - 6, sy(y) + 4, _fmt(y), "end"))
    parts.append(_text((LEFT + WIDTH - RIGHT) / 2, bottom + 34, xlabel, "middle"))
    parts.append(f"<text x='16' y='{mid_y:.1f}' text-anchor='middle' {FONT} "
                 f"transform='rotate(-90 16 {mid_y:.1f})'>{escape(ylabel)}</text>")
    return parts


def _document(title: str, note: str, names: list[str], parts: list[str]) -> str:
    """Wrap chart parts with the title, legend row and bottom note into one SVG document."""
    head = [f"<text x='{WIDTH / 2}' y='22' text-anchor='middle' font-family='sans-serif' "
            f"font-size='15' font-weight='bold'>{escape(title)}</text>"]
    x, y = LEFT, 36                    # legend entries flow left to right, wrapping once full
    for i, name in enumerate(names):
        width = 26 + _text_width(name, 11)
        if x > LEFT and x + width > WIDTH - RIGHT:
            x, y = LEFT, y + 14
        head.append(f"<rect x='{x:.1f}' y='{y}' width='10' height='10' "
                    f"fill='{PALETTE[i % len(PALETTE)]}'/>")
        head.append(_text(x + 14, y + 9, name, "start"))
        x += width
    if note:
        head.append(_text(WIDTH / 2, HEIGHT - 10, note, "middle"))
    return _wrap(WIDTH, HEIGHT, "".join(head + parts))


def _wrap(width: float, height: float, body: str) -> str:
    """A standalone <svg> element with a white background."""
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
            f"viewBox='0 0 {width} {height}'><rect width='100%' height='100%' fill='#fff'/>"
            f"{body}</svg>")


def _text(x: float, y: float, text: str, anchor: str) -> str:
    """One escaped text label."""
    return (f"<text x='{x:.1f}' y='{y:.1f}' text-anchor={quoteattr(anchor)} {FONT}>"
            f"{escape(str(text))}</text>")


def _nice_ticks(lo: float, hi: float) -> list[float]:
    """About TICKS evenly spaced round numbers (1, 2, 5 x 10^k) covering [lo, hi]."""
    if hi <= lo:
        lo, hi = lo - 1, hi + 1
    raw = (hi - lo) / TICKS
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step)
    return [round(k * step, 12) for k in range(start, math.ceil(hi / step) + 1)]


def _scale(lo: float, hi: float, out_lo: float, out_hi: float):
    """Linear map from [lo, hi] to [out_lo, out_hi]."""
    span = (hi - lo) or 1.0
    return lambda v: out_lo + (v - lo) * (out_hi - out_lo) / span


def _path(points, sx, sy) -> str:
    """SVG points attribute for (x, y) pairs."""
    return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)


def _fmt(value: float) -> str:
    """Compact tick label."""
    return f"{value:g}"


# ---- PDF rendering of the SVG subset above (rect, line, polyline, polygon, circle, text, svg) ----

# Helvetica advance widths (1/1000 em) for ASCII 32..126, to place middle/end-anchored text.
HELVETICA = [int(w) for w in (
    "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 " + "556 " * 10 +
    "278 278 584 584 584 556 1015 667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 "
    "667 778 722 667 611 722 667 944 667 667 611 278 278 278 469 556 333 556 556 500 556 556 "
    "278 556 556 222 222 500 222 833 556 556 556 556 333 500 278 556 500 722 500 500 500 334 "
    "260 334 584").split()]
KAPPA = 0.5523                       # cubic Bezier handle length for a quarter circle


def to_pdf(svg: str) -> bytes:
    """A one-page PDF drawing the same picture as an SVG produced by this module."""
    root = ET.fromstring(svg)
    width, height = float(root.get("width")), float(root.get("height"))
    ops = [f"1 0 0 -1 0 {height:g} cm"]            # SVG user space: y grows downwards
    _pdf_ops(root, 0.0, 0.0, width, height, ops)
    content = zlib.compress("\n".join(ops).encode("latin-1"))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:g} {height:g}] "
               "/Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>".encode(),
               b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(content)
               + content + b"\nendstream"]
    objects += [f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>"
                .encode() for name in ("Helvetica", "Helvetica-Bold")]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, xref)
    return bytes(out)


def _pdf_ops(node, dx: float, dy: float, width: float, height: float, ops: list[str]) -> None:
    """Append PDF operators for node's children, offset by (dx, dy) (nested <svg> tiles)."""
    for el in node:
        tag, num = el.tag.rsplit("}", 1)[-1], lambda k, d=0.0: float(el.get(k, d))
        if tag == "svg":
            _pdf_ops(el, dx + num("x"), dy + num("y"), num("width"), num("height"), ops)
        elif tag == "text":
            _pdf_text(el, dx, dy, ops)
        elif tag == "circle":
            x, y, r = dx + num("cx"), dy + num("cy"), num("r")
            k = r * KAPPA                            # four quarter arcs, counter-clockwise
            arcs = (((r, k), (k, r), (0, r)), ((-k, r), (-r, k), (-r, 0)),
                    ((-r, -k), (-k, -r), (0, -r)), ((k, -r), (r, -k), (r, 0)))
            path = [f"{x + r:.2f} {y:.2f} m"] + [
                " ".join(f"{x + px:.2f} {y + py:.2f}" for px, py in arc) + " c" for arc in arcs]
            _pdf_paint(el, path + ["h"], ops)
        elif tag == "rect":
            w, h = (width if el.get("width") == "100%" else num("width"),
                    height if el.get("height") == "100%" else num("height"))
            _pdf_paint(el, [f"{dx + num('x'):.2f} {dy + num('y'):.2f} {w:.2f} {h:.2f} re"], ops)
        elif tag in ("line", "polyline", "polygon"):
            points = [(num("x1"), num("y1")), (num("x2"), num("y2"))] if tag == "line" else [
                tuple(map(float, p.split(","))) for p in el.get("points", "").split()]
            path = [f"{dx + x:.2f} {dy + y:.2f} {'l' if i else 'm'}"
                    for i, (x, y) in enumerate(points)]
            _pdf_paint(el, path + (["h"] if tag == "polygon" else []), ops, fill=tag != "line")


def _pdf_paint(el, path: list[str], ops: list[str], fill: bool = True) -> None:
    """Fill and/or stroke a path with the element's colours (opacity blended over white)."""
    fill_rgb = _rgb(el.get("fill", "#000") if fill else "none", el.get("fill-opacity", "1"))
    stroke_rgb = _rgb(el.get("stroke", "none"), el.get("stroke-opacity", "1"))
    if fill_rgb is None and stroke_rgb is None or not path:
        return
    state = [f"{el.get('stroke-width', '1')} w",
             f"[{el.get('stroke-dasharray', '').replace(',', ' ')}] 0 d"]
    state += [f"{fill_rgb} rg"] if fill_rgb else []
    state += [f"{stroke_rgb} RG"] if stroke_rgb else []
    paint = "B" if fill_rgb and stroke_rgb else "f" if fill_rgb else "S"
    ops += ["q", *state, *path, paint, "Q"]


def _pdf_text(el, dx: float, dy: float, ops: list[str]) -> None:
    """One Helvetica text run; honours text-anchor, bold weight and rotate(angle cx cy)."""
    text = (el.text or "").encode("cp1252", "replace").decode("latin-1")
    size = float(el.get("font-size", 11))
    advance = _text_width(text, size)
    shift = {"middle": advance / 2, "end": advance}.get(el.get("text-anchor"), 0.0)
    x, y = float(el.get("x", 0)), float(el.get("y", 0))
    rotate = re.match(r"rotate\(([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\)", el.get("transform", ""))
    angle = math.radians(float(rotate.group(1))) if rotate else 0.0
    if rotate:
        cx, cy = float(rotate.group(2)), float(rotate.group(3))
        x, y = (cx + (x - cx) * math.cos(angle) - (y - cy) * math.sin(angle),
                cy + (x - cx) * math.sin(angle) + (y - cy) * math.cos(angle))
    cos, sin = math.cos(angle), math.sin(angle)
    x, y = dx + x - shift * cos, dy + y - shift * sin
    font = "F2" if el.get("font-weight") == "bold" else "F1"
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    ops.append(f"BT /{font} {size:g} Tf {_rgb(el.get('fill', '#000'), '1')} rg "
               f"{cos:.4f} {sin:.4f} {sin:.4f} {-cos:.4f} {x:.2f} {y:.2f} Tm ({escaped}) Tj ET")


def _text_width(text: str, size: float) -> float:
    """Approximate rendered width of text in Helvetica at a font size."""
    return size / 1000 * sum(HELVETICA[ord(ch) - 32] if " " <= ch <= "~" else 556 for ch in text)


def _rgb(colour: str, opacity: str) -> str | None:
    """PDF 'r g b' for #rgb/#rrggbb blended over white by opacity; None for 'none'."""
    if not colour or colour == "none":
        return None
    hexes = colour.lstrip("#")
    hexes = "".join(c * 2 for c in hexes) if len(hexes) == 3 else hexes
    alpha = float(opacity)
    return " ".join(f"{1 - alpha * (1 - int(hexes[i:i + 2], 16) / 255):.3f}" for i in (0, 2, 4))


if __name__ == "__main__":
    for svg_path in sys.argv[2:]:
        with open(svg_path, encoding="utf-8") as src:
            pdf = to_pdf(src.read())
        name = os.path.splitext(os.path.basename(svg_path))[0] + ".pdf"
        os.makedirs(sys.argv[1], exist_ok=True)
        with open(os.path.join(sys.argv[1], name), "wb") as dst:
            dst.write(pdf)
