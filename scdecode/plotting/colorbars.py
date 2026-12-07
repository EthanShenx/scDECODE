"""Matplotlib colorbars aligned to the full height of plotnine panels."""

from dataclasses import dataclass
import textwrap

from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.transforms import Bbox
import numpy as np
from plotnine import guides, theme


@dataclass
class _Colorbar:
    scale: object
    label: str
    breaks: list
    labels: list
    width: float


def draw_with_colorbars(plot, opts):
    """Draw the plot and reserve a right-hand gutter for each continuous scale."""
    from matplotlib.figure import Figure
    if isinstance(plot, Figure):
        return plot
    scales = [scale for scale in plot.scales if getattr(scale, "scdecode_colorbar", False)]
    if not scales:
        return plot.draw(show=False)

    size = opts["base_size"]
    font = FontProperties(size=size)
    measure = TextToPath()
    width_in, height_in = opts["width"], opts["height"]
    bar_width, gap = max(6, .75 * size), .8 * size
    bars = []
    hidden_guides = {}
    for scale in scales:
        breaks = scale.get_bounded_breaks()
        tick_labels = scale.get_labels(breaks)
        text_width = max((measure.get_text_width_height_descent(str(label), font, False)[0]
                          for label in tick_labels), default=0)
        # A vertical axis title occupies one column per line.
        wrap_at = max(12, int(height_in * 72 * .58 / (.52 * size)))
        label = textwrap.fill(" ".join((scale.name or "").split()), width=wrap_at,
                              break_long_words=False, break_on_hyphens=False)
        width = gap + bar_width + text_width + 8 + (len(label.splitlines()) * size * 1.2 + 5 if label else 0)
        bars.append(_Colorbar(scale, label, breaks, tick_labels, width))
        hidden_guides.update(dict.fromkeys(scale.aesthetics, "none"))

    gutter = min(sum(bar.width for bar in bars), .45 * width_in * 72)
    plot += guides(**hidden_guides)
    plot += theme(plot_margin_right=(10 + gutter) / (72 * width_in))
    figure = plot.draw(show=False)
    panels = tuple(figure.axes)
    side_strips = figure.get_layout_engine().plot.theme.targets.strip_background_y
    offset = gap
    for bar in bars:
        axes = figure.add_axes((0, 0, .01, .01), label=f"scdecode-colorbar-{len(figure.axes)}")

        def locate(_axes, renderer, offset=offset):
            bounds = Bbox.union([panel.get_position() for panel in panels])
            strip_width = max((strip.get_window_extent(renderer).width for strip in side_strips
                               if strip.get_visible()), default=0)
            right_edge = bounds.x1 + strip_width / figure.bbox.width
            return Bbox.from_bounds(right_edge + offset / (72 * width_in), bounds.y0,
                                    bar_width / (72 * width_in), bounds.height)

        axes.set_axes_locator(locate)
        low, high = bar.scale.final_limits
        cmap = ListedColormap(bar.scale.palette(np.linspace(0, 1, 512)))
        colorbar = figure.colorbar(ScalarMappable(norm=Normalize(low, high), cmap=cmap), cax=axes)
        colorbar.set_ticks(bar.breaks, labels=bar.labels)
        colorbar.set_label(bar.label, rotation=270, va="bottom", fontsize=size, labelpad=5)
        axes.tick_params(labelsize=size, length=3, width=.6, labelcolor="black")
        colorbar.outline.set_linewidth(.6)
        offset += bar.width
    return figure
