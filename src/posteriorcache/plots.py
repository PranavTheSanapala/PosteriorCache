"""Dependency-free SVG charts and markdown-table parsing for result reports.

The benchmarks write their results as markdown tables under docs/results/.
This module reads those tables back and renders grouped bar charts and line
charts as standalone SVG, so the report can be regenerated without numpy or
matplotlib and the figures diff cleanly in git.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from html import escape

# Colour-blind-safe categorical palette (Okabe-Ito).
PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
]

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass
class Table:
    """A markdown table: header cells and body rows (all strings)."""

    header: list[str]
    rows: list[list[str]] = field(default_factory=list)
    heading: str = ""  # nearest markdown heading above the table

    def column(self, name: str) -> list[str]:
        i = self.header.index(name)
        return [r[i] for r in self.rows]

    def where(self, **match: str) -> Table:
        """Rows whose named columns equal the given values (after stripping bold)."""
        idx = {self.header.index(k.replace("_", " ")): v for k, v in match.items()}
        keep = [r for r in self.rows if all(clean(r[i]) == v for i, v in idx.items())]
        return Table(list(self.header), keep, self.heading)


def clean(cell: str) -> str:
    """Strip markdown emphasis and surrounding whitespace from a cell."""
    return cell.replace("**", "").replace("`", "").strip()


def parse_tables(text: str) -> list[Table]:
    """Return every pipe table in a markdown document, in order."""
    tables: list[Table] = []
    lines = text.splitlines()
    heading = ""
    i = 0
    while i < len(lines) - 1:
        line, sep = lines[i].strip(), lines[i + 1].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            i += 1
        elif line.startswith("|") and re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", sep):
            table = Table(_cells(line), heading=heading)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                table.rows.append(_cells(lines[i].strip()))
                i += 1
            tables.append(table)
        else:
            i += 1
    return tables


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip("|").split("|")]


def number(cell: str, index: int = 0) -> float:
    """The index-th number in a cell: "16.2 / 463" -> 16.2, "1.84x" -> 1.84."""
    found = _NUMBER.findall(cell)
    if len(found) <= index:
        raise ValueError(f"no number #{index} in {cell!r}")
    return float(found[index].replace(",", ""))


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values covering [lo, hi] with about n intervals."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks = []
    t = start
    while t < hi + step * 0.999:
        ticks.append(round(t, 10))
        t += step
    return ticks


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


class _Canvas:
    def __init__(self, title: str, ylabel: str, width: int, height: int, n_series: int):
        self.width, self.height = width, height
        self.left, self.right = 64, 16
        # Legend columns at least ~220 px wide so long labels don't collide.
        self.legend_cols = max(1, int((width - self.left - self.right) // 220))
        self.top = 40 + 18 * math.ceil(n_series / self.legend_cols)
        self.bottom = 56
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
            f'<rect width="{width}" height="{height}" fill="white"/>',
            f'<text x="{width / 2}" y="20" text-anchor="middle" font-size="15" '
            f'font-weight="bold">{escape(title)}</text>',
            f'<text transform="translate(16 {(self.top + height - self.bottom) / 2}) rotate(-90)" '
            f'text-anchor="middle">{escape(ylabel)}</text>',
        ]

    @property
    def plot_w(self) -> float:
        return self.width - self.left - self.right

    @property
    def plot_h(self) -> float:
        return self.height - self.top - self.bottom

    def y_axis(self, ticks: list[float], log: bool) -> callable:
        lo, hi = ticks[0], ticks[-1]
        f = (lambda v: math.log10(v)) if log else (lambda v: v)
        span = f(hi) - f(lo) or 1.0

        def to_y(v: float) -> float:
            return self.top + self.plot_h * (1 - (f(max(v, lo)) - f(lo)) / span)

        for t in ticks:
            y = to_y(t)
            self.parts.append(
                f'<line x1="{self.left}" x2="{self.width - self.right}" y1="{y:.1f}" '
                f'y2="{y:.1f}" stroke="#ddd"/>'
            )
            self.parts.append(
                f'<text x="{self.left - 6}" y="{y + 4:.1f}" text-anchor="end">{_fmt(t)}</text>'
            )
        return to_y

    def legend(self, names: list[str]) -> None:
        for i, name in enumerate(names):
            cols = self.legend_cols
            x = self.left + (i % cols) * (self.plot_w / cols)
            y = 36 + 18 * (i // cols)
            self.parts.append(
                f'<rect x="{x:.1f}" y="{y - 9}" width="10" height="10" '
                f'fill="{PALETTE[i % len(PALETTE)]}"/>'
            )
            self.parts.append(f'<text x="{x + 14:.1f}" y="{y}">{escape(name)}</text>')

    def finish(self, xlabel: str) -> str:
        base = self.height - self.bottom
        self.parts.append(
            f'<line x1="{self.left}" x2="{self.width - self.right}" y1="{base}" '
            f'y2="{base}" stroke="#333"/>'
        )
        self.parts.append(
            f'<text x="{self.left + self.plot_w / 2}" y="{self.height - 8}" '
            f'text-anchor="middle">{escape(xlabel)}</text>'
        )
        self.parts.append("</svg>")
        return "\n".join(self.parts) + "\n"


def bar_chart(
    groups: list[str],
    series: dict[str, list[float]],
    *,
    title: str,
    ylabel: str,
    xlabel: str = "",
    width: int = 720,
    height: int = 360,
    log: bool = False,
) -> str:
    """Grouped bar chart: one cluster per group, one bar per series."""
    _check(groups, series)
    values = [v for vs in series.values() for v in vs]
    lo = min(values) if log else min(0.0, min(values))
    if log:
        lo = 10 ** math.floor(math.log10(max(min(values), 1e-9)))
        hi = 10 ** math.ceil(math.log10(max(values)))
        ticks = [10.0**e for e in range(round(math.log10(lo)), round(math.log10(hi)) + 1)]
    else:
        ticks = nice_ticks(lo, max(values))
    c = _Canvas(title, ylabel, width, height, len(series))
    to_y = c.y_axis(ticks, log)
    slot = c.plot_w / len(groups)
    bar_w = slot * 0.8 / len(series)
    for g, group in enumerate(groups):
        x0 = c.left + g * slot + slot * 0.1
        for s, vs in enumerate(series.values()):
            y = to_y(vs[g])
            base = to_y(ticks[0])
            c.parts.append(
                f'<rect x="{x0 + s * bar_w:.1f}" y="{min(y, base):.1f}" width="{bar_w * 0.92:.1f}" '
                f'height="{abs(base - y):.1f}" fill="{PALETTE[s % len(PALETTE)]}">'
                f"<title>{escape(group)}: {_fmt(vs[g])}</title></rect>"
            )
        c.parts.append(
            f'<text x="{c.left + (g + 0.5) * slot:.1f}" y="{c.height - c.bottom + 16}" '
            f'text-anchor="middle">{escape(group)}</text>'
        )
    c.legend(list(series))
    return c.finish(xlabel)


def line_chart(
    xs: list[float],
    series: dict[str, list[float]],
    *,
    title: str,
    ylabel: str,
    xlabel: str = "",
    width: int = 720,
    height: int = 360,
    log_y: bool = False,
) -> str:
    """Line chart with markers; x values are placed evenly (categorical axis)."""
    _check([str(x) for x in xs], series)
    values = [v for vs in series.values() for v in vs]
    if log_y:
        lo = 10 ** math.floor(math.log10(max(min(values), 1e-9)))
        hi = 10 ** math.ceil(math.log10(max(values)))
        ticks = [10.0**e for e in range(round(math.log10(lo)), round(math.log10(hi)) + 1)]
    else:
        ticks = nice_ticks(min(0.0, min(values)), max(values))
    c = _Canvas(title, ylabel, width, height, len(series))
    to_y = c.y_axis(ticks, log_y)
    step = c.plot_w / len(xs)

    def to_x(i: int) -> float:
        return c.left + (i + 0.5) * step

    for i, x in enumerate(xs):
        c.parts.append(
            f'<text x="{to_x(i):.1f}" y="{c.height - c.bottom + 16}" '
            f'text-anchor="middle">{_fmt(x)}</text>'
        )
    for s, (name, vs) in enumerate(series.items()):
        colour = PALETTE[s % len(PALETTE)]
        pts = " ".join(f"{to_x(i):.1f},{to_y(v):.1f}" for i, v in enumerate(vs))
        c.parts.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for i, v in enumerate(vs):
            c.parts.append(
                f'<circle cx="{to_x(i):.1f}" cy="{to_y(v):.1f}" r="3.5" fill="{colour}">'
                f"<title>{escape(name)} @ {_fmt(xs[i])}: {_fmt(v)}</title></circle>"
            )
    c.legend(list(series))
    return c.finish(xlabel)


def _check(groups: list[str], series: dict[str, list[float]]) -> None:
    if not groups or not series:
        raise ValueError("need at least one group and one series")
    for name, vs in series.items():
        if len(vs) != len(groups):
            raise ValueError(f"series {name!r} has {len(vs)} values for {len(groups)} groups")
