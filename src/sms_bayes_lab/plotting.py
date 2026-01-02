from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LineSeries:
    name: str
    xs: list[float]
    ys: list[float]


@dataclass(frozen=True)
class _LinePlotFrame:
    width: int
    height: int
    margin_l: int
    margin_t: int
    plot_w: int
    plot_h: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def _lineplot_validate(series: list[LineSeries]) -> tuple[list[float], list[float]]:
    if not series:
        raise ValueError("series must be non-empty")

    all_x: list[float] = []
    all_y: list[float] = []
    for s in series:
        if len(s.xs) != len(s.ys):
            raise ValueError("xs and ys must have same length")
        all_x.extend(s.xs)
        all_y.extend(s.ys)
    if not all_x or not all_y:
        raise ValueError("no points")
    return all_x, all_y


def _lineplot_bounds(all_x: list[float], all_y: list[float], *, x_log10: bool) -> tuple[float, float, float, float]:
    def xmap(x: float) -> float:
        if not x_log10:
            return x
        if x <= 0:
            raise ValueError("x must be > 0 for log scale")
        from math import log10

        return log10(x)

    xs_m = [xmap(x) for x in all_x]
    x_min, x_max = min(xs_m), max(xs_m)
    y_min, y_max = min(all_y), max(all_y)
    if x_min == x_max:
        x_max = x_min + 1.0
    if y_min == y_max:
        y_max = y_min + 1.0
    return x_min, x_max, y_min, y_max


def _lineplot_add_axes_and_ticks(
    parts: list[str],
    *,
    frame: _LinePlotFrame,
    x_log10: bool,
    x_label: str,
    y_label: str,
) -> None:
    x0, y0 = frame.margin_l, frame.margin_t + frame.plot_h
    parts.append(f'<line x1="{x0}" y1="{frame.margin_t}" x2="{x0}" y2="{y0}" stroke="#000"/>')
    parts.append(
        f'<line x1="{x0}" y1="{y0}" x2="{frame.margin_l + frame.plot_w}" y2="{y0}" stroke="#000"/>'
    )

    def y_to_px(y: float) -> float:
        return frame.margin_t + (1.0 - (y - frame.y_min) / (frame.y_max - frame.y_min)) * frame.plot_h

    # y ticks
    for k in range(5):
        frac = k / 4
        yv = frame.y_max - frac * (frame.y_max - frame.y_min)
        y = y_to_px(yv)
        parts.append(f'<line x1="{x0-5}" y1="{y:.1f}" x2="{x0}" y2="{y:.1f}" stroke="#000"/>')
        parts.append(
            f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10">{yv:.3f}</text>'
        )

    # x ticks (use up to ~6 positions)
    n_ticks = 6
    for k in range(n_ticks):
        frac = k / (n_ticks - 1)
        xv_m = frame.x_min + frac * (frame.x_max - frame.x_min)
        x = frame.margin_l + frac * frame.plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+5}" stroke="#000"/>')
        label = f"10^{xv_m:.2g}" if x_log10 else f"{xv_m:.3g}"
        parts.append(
            f'<text x="{x:.1f}" y="{y0+18}" text-anchor="middle" font-family="sans-serif" font-size="10">{_esc(label)}</text>'
        )

    parts.append(
        f'<text x="{frame.width/2:.1f}" y="{frame.height-18}" text-anchor="middle" font-family="sans-serif" font-size="12">{_esc(x_label)}</text>'
    )
    parts.append(
        f'<text x="{18}" y="{frame.height/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 18 {frame.height/2:.1f})">{_esc(y_label)}</text>'
    )


@dataclass(frozen=True)
class HistSeries:
    name: str
    values: list[int]


def histogram_svg(
    series: list[HistSeries],
    *,
    bins: int = 20,
    width: int = 800,
    height: int = 420,
    title: str = "Token length histogram",
    x_label: str = "tokens",
    y_label: str = "count",
) -> str:
    if bins <= 1:
        raise ValueError("bins must be > 1")

    all_vals: list[int] = []
    for s in series:
        all_vals.extend(s.values)
    if not all_vals:
        raise ValueError("no values")

    vmin = min(all_vals)
    vmax = max(all_vals)
    if vmin == vmax:
        vmax = vmin + 1

    # Bin edges: [vmin, vmax]
    span = vmax - vmin
    step = span / bins

    def bin_index(x: int) -> int:
        i = int((x - vmin) / step) if step > 0 else 0
        return max(0, min(bins - 1, i))

    counts: list[list[int]] = []
    for s in series:
        c = [0] * bins
        for x in s.values:
            c[bin_index(x)] += 1
        counts.append(c)

    max_count = max(max(c) for c in counts) or 1

    # Layout
    margin_l, margin_r, margin_t, margin_b = 60, 20, 50, 60
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    # Distinct palette to separate series (consistent with line plots).
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # Bar geometry: grouped bars
    n_series = len(series)
    group_w = plot_w / bins
    bar_w = group_w / (n_series + 1)

    def x_to_px(bin_i: int, series_i: int) -> float:
        group_x = margin_l + bin_i * group_w
        return group_x + bar_w * (series_i + 0.5)

    def y_to_px(count: int) -> float:
        return margin_t + plot_h * (1.0 - (count / max_count))

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')

    # Title
    parts.append(
        f'<text x="{width/2:.1f}" y="{margin_t/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="16">{_esc(title)}</text>'
    )

    # Axes
    x0, y0 = margin_l, margin_t + plot_h
    parts.append(f'<line x1="{x0}" y1="{margin_t}" x2="{x0}" y2="{y0}" stroke="#000"/>')
    parts.append(
        f'<line x1="{x0}" y1="{y0}" x2="{margin_l + plot_w}" y2="{y0}" stroke="#000"/>'
    )

    _add_y_ticks(parts, x0=x0, margin_t=margin_t, plot_h=plot_h, max_count=max_count)
    _add_x_ticks(
        parts,
        bins=bins,
        margin_l=margin_l,
        y0=y0,
        group_w=group_w,
        vmin=vmin,
        step=step,
    )

    # Labels
    parts.append(
        f'<text x="{width/2:.1f}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="12">{_esc(x_label)}</text>'
    )
    parts.append(
        f'<text x="{16}" y="{height/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 16 {height/2:.1f})">{_esc(y_label)}</text>'
    )

    # Bars
    for s_i, c in enumerate(counts):
        color = palette[s_i % len(palette)]
        for b_i, cnt in enumerate(c):
            x = x_to_px(b_i, s_i)
            y = y_to_px(cnt)
            h = y0 - y
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.9:.1f}" height="{h:.1f}" fill="{color}"/>'
            )

    # Legend
    legend_x = margin_l + plot_w - 10
    legend_y = margin_t + 10
    for i, s in enumerate(series):
        color = palette[i % len(palette)]
        y = legend_y + i * 16
        parts.append(f'<rect x="{legend_x-90}" y="{y-10}" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x-74}" y="{y-1}" text-anchor="start" font-family="sans-serif" font-size="11">{_esc(s.name)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def lineplot_svg(
    series: list[LineSeries],
    *,
    width: int = 800,
    height: int = 420,
    title: str = "Line plot",
    x_label: str = "x",
    y_label: str = "y",
    x_log10: bool = False,
) -> str:
    all_x, all_y = _lineplot_validate(series)
    x_min, x_max, y_min, y_max = _lineplot_bounds(all_x, all_y, x_log10=x_log10)

    margin_l, margin_r, margin_t, margin_b = 70, 20, 50, 60
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    frame = _LinePlotFrame(
        width=width,
        height=height,
        margin_l=margin_l,
        margin_t=margin_t,
        plot_w=plot_w,
        plot_h=plot_h,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )

    def xmap(x: float) -> float:
        if not x_log10:
            return x
        if x <= 0:
            raise ValueError("x must be > 0 for log scale")
        from math import log10

        return log10(x)

    def x_to_px(x: float) -> float:
        return margin_l + (xmap(x) - x_min) / (x_max - x_min) * plot_w

    def y_to_px(y: float) -> float:
        return margin_t + (1.0 - (y - y_min) / (y_max - y_min)) * plot_h

    # A small, color-blind-friendly-ish palette for distinct series.
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">' 
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')

    parts.append(
        f'<text x="{width/2:.1f}" y="{margin_t/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="16">{_esc(title)}</text>'
    )

    _lineplot_add_axes_and_ticks(
        parts,
        frame=frame,
        x_log10=x_log10,
        x_label=x_label,
        y_label=y_label,
    )

    # lines + points
    for i, s in enumerate(series):
        color = palette[i % len(palette)]
        pts = [(x_to_px(x), y_to_px(y)) for x, y in zip(s.xs, s.ys, strict=False)]
        if len(pts) >= 2:
            d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}"/>')

    # legend
    legend_x = margin_l + plot_w - 10
    legend_y = margin_t + 10
    for i, s in enumerate(series):
        color = palette[i % len(palette)]
        y = legend_y + i * 16
        parts.append(f'<line x1="{legend_x-95}" y1="{y-6}" x2="{legend_x-80}" y2="{y-6}" stroke="{color}" stroke-width="2"/>')
        parts.append(
            f'<text x="{legend_x-74}" y="{y-1}" text-anchor="start" font-family="sans-serif" font-size="11">{_esc(s.name)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _add_y_ticks(*parts: list[str], x0: int, margin_t: int, plot_h: int, max_count: int) -> None:
    for k in range(5):
        frac = k / 4
        c = int(round(max_count * (1 - frac)))
        y = margin_t + plot_h * frac
        parts[0].append(
            f'<line x1="{x0-5}" y1="{y:.1f}" x2="{x0}" y2="{y:.1f}" stroke="#000"/>'
        )
        parts[0].append(
            f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10">{c}</text>'
        )


def _add_x_ticks(
    *parts: list[str],
    bins: int,
    margin_l: int,
    y0: int,
    group_w: float,
    vmin: int,
    step: float,
) -> None:
    stride = max(1, bins // 5)
    for i in range(bins + 1):
        if i % stride != 0 and i not in {0, bins}:
            continue
        x = margin_l + i * group_w
        parts[0].append(
            f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+5}" stroke="#000"/>'
        )
        val = vmin + step * i
        parts[0].append(
            f'<text x="{x:.1f}" y="{y0+18}" text-anchor="middle" font-family="sans-serif" font-size="10">{int(round(val))}</text>'
        )
