"""Shared figure styling and ColorBrewer mappings for the Python renderer."""

import re
import textwrap

from matplotlib.colors import to_rgb
from mizani.palettes import brewer_pal
import numpy as np
import pandas as pd
from plotnine import element_blank, element_line, element_rect, element_text, labs, theme, theme_classic
from plotnine import scale_color_gradientn, scale_fill_gradientn


NEUTRAL = "#B8BEC4"
SOURCE_LABELS = {
    "composition": "Cell type composition",
    "state": "Subtype occupancy",
    "mean": "Mean expression",
    "variability": "Marginal variability",
    "dependence": "Within-subtype dependence",
    "overall": "Overall",
}
SOURCES = tuple(key for key in SOURCE_LABELS if key != "overall")
_FAMILIES = {
    "qual": "Accent Dark2 Paired Pastel1 Pastel2 Set1 Set2 Set3",
    "div": "BrBG PiYG PRGn PuOr RdBu RdGy RdYlBu RdYlGn Spectral",
    "seq": "Blues BuGn BuPu GnBu Greens Greys Oranges OrRd PuBu PuBuGn PuRd Purples RdPu Reds YlGn YlGnBu YlOrBr YlOrRd",
}
_CATALOG = {name.lower(): (kind, name) for kind, names in _FAMILIES.items() for name in names.split()}
_DEFAULTS = {"categorical_palette": "Dark2", "diverging_palette": "RdBu", "sequential_palette": "Blues"}
_MISSING = re.compile(r"unresolved|missing|unsupported|unmatched\s*[,·•]\s*none|unavailable|^unknown$|^unassigned$", re.I)
_RGB_TO_XYZ = np.array([[.4124564, .3575761, .1804375],
                        [.2126729, .7151522, .0721750],
                        [.0193339, .1191920, .9503041]])
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_WHITE = np.array([.95047, 1., 1.08883])


def clean_text(value):
    return re.sub(r"\s*·\s*", ", ", value) if isinstance(value, str) else value


def source_label(value):
    return SOURCE_LABELS.get(value, value)


def source_tick_label(value):
    name = source_label(value)
    return name.replace(" ", "\n", 1) if name in SOURCE_LABELS.values() else name


def palette_names(opts):
    def canonical(value):
        try:
            return _CATALOG[value.strip().lower()][1]
        except (KeyError, AttributeError):
            available = ", ".join(sorted(name for _, name in _CATALOG.values()))
            raise ValueError(f"Unknown RColorBrewer palette {value!r}. Available palettes: {available}.") from None

    shared = canonical(opts["palette"]) if opts.get("palette") is not None else None
    return {key: canonical(opts[key]) if opts.get(key) is not None else shared or default
            for key, default in _DEFAULTS.items()}


def _brewer(name):
    return brewer_pal(_CATALOG[name.lower()][0], name)


def _swatches(name):
    brewer = _brewer(name)
    return list(brewer(brewer.bpal.max_colors))


def brewer_gradient(colors, *, aesthetic="fill", **kwargs):
    """Interpolate the Brewer stops in CIELAB, as the ggplot2 scales do."""
    rgb = np.array([to_rgb(color) for color in colors])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    delta = 6 / 29
    xyz = linear @ _RGB_TO_XYZ.T / _WHITE
    x, y, z = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29).T
    lab = (116 * y - 16, 500 * (x - y), 200 * (y - z))
    stops = np.linspace(0, 1, len(colors))

    def palette(values):
        values = np.asarray(values, dtype=float)
        valid = (values >= 0) & (values <= 1)
        result = np.full(values.shape, None, dtype=object)
        light, a, b = [np.interp(values[valid], stops, channel) for channel in lab]
        y = (light + 16) / 116
        xyz = np.column_stack((y + a / 500, y, y - b / 200))
        xyz = np.where(xyz > delta, xyz**3, (xyz - 4 / 29) * (3 * delta**2))
        linear = np.clip((xyz * _WHITE) @ _XYZ_TO_RGB.T, 0, 1)
        rgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
        result[valid] = ["#%02X%02X%02X" % tuple(row) for row in np.rint(rgb * 255).astype(int)]
        return result

    factory = scale_fill_gradientn if aesthetic == "fill" else scale_color_gradientn
    scale = factory(colors=colors, **kwargs)
    scale.palette = palette
    scale.scdecode_colorbar = True
    return scale


def _ordered(values):
    return list(dict.fromkeys(clean_text(str(v)) for v in values if pd.notna(v) and str(v)))


class PaletteMeta:
    def __init__(self, levels, opts):
        self.names = palette_names(opts)
        self.levels = {key: _ordered(values) for key, values in levels.items()}
        if "subtype" in self.levels:
            self.levels["state"] = _ordered([*self.levels.get("state", ()), *self.levels.pop("subtype")])
        self.levels["source"] = _ordered([*SOURCES, *self.levels.get("source", ())])
        self.used = {}
        self.diverging = _swatches(self.names["diverging_palette"])
        if self.names["diverging_palette"] == "RdBu":
            self.diverging.reverse()
        self.sequential = _swatches(self.names["sequential_palette"])
        self._registered = {key: self._map(key, values) for key, values in self.levels.items()}

    def _map(self, key, values):
        result = dict.fromkeys(values, NEUTRAL)
        groups = [v for v in values if not _MISSING.search(v) and
                  not (key in ("cell_type", "state") and v.casefold() in ("overall", "all"))]
        if not groups:
            return result
        name = self.names["categorical_palette"]
        brewer = _brewer(name)
        n = len(groups)
        if (n > brewer.bpal.max_colors and key in ("cell_type", "state")
                and _CATALOG[name.lower()][0] == "qual"):
            # Keep the distinct Brewer hues before adding darker and lighter variants.
            base = np.array([[int(c[i:i+2], 16) for i in (1, 3, 5)] for c in _swatches(name)])
            colors = list(_swatches(name))
            banks = (n - 1) // len(base)
            for bank in range(1, banks + 1):
                step, span = (bank + 1) // 2, 2 * ((banks + 1) // 2)
                target = 0 if bank % 2 else 255
                shaded = ((span - step) * base + step * target) // span
                colors.extend("#%02X%02X%02X" % tuple(row) for row in shaded)
        elif n > brewer.bpal.max_colors:
            # R's colorRampPalette interpolates normalized RGB before truncating to bytes.
            rgb = np.array([to_rgb(col) for col in _swatches(name)])
            stops = np.linspace(0, 1, len(rgb))
            samples = np.linspace(0, 1, n)
            left = np.clip(np.searchsorted(stops, samples, side="right") - 1, 0, len(rgb) - 2)
            fraction = ((samples - stops[left]) / (stops[left + 1] - stops[left]))[:, None]
            interpolated = rgb[left] + (rgb[left + 1] - rgb[left]) * fraction
            interpolated[[0, -1]] = rgb[[0, -1]]
            interpolated = np.clip(interpolated, 0, 1) * 255
            colors = ["#%02X%02X%02X" % tuple(row) for row in interpolated.astype(int)]
        else:
            colors = list(brewer(max(3, n)))
            family = _CATALOG[name.lower()][0]
            if n < 3 and family != "qual":
                colors = [colors[-1]] if n == 1 else [colors[0 if family == "div" else 1], colors[-1]]
        if key == "state":
            # The lighter swatches distinguish subtype fills from cell type outlines,
            # including when a parent and its only subtype have the same label.
            colors = ["#%02X%02X%02X" % tuple((3 * int(c[i:i+2], 16) + 255) // 4
                                               for i in (1, 3, 5)) for c in colors]
        result.update(zip(groups, colors))
        return result

    def colors(self, key, values):
        if key == "subtype":
            key = "state"
        values = _ordered(values)
        registered = self._registered.get(key, {})
        mapping = self._map(key, _ordered([*registered, *values]))
        mapping.update(registered)
        selected = {value: mapping[value] for value in values}
        self.used.setdefault(key, {}).update(selected)
        return selected


def theme_scdecode(opts):
    size = opts.get("base_size", 11)
    text = element_text(size=size, color="black", weight="normal")
    width, height = opts.get("width", 7), opts.get("height", 5)
    return theme_classic(base_size=size) + theme(
        figure_size=(width, height), dpi=opts.get("dpi", 300), svg_usefonts=True,
        text=text, axis_text=text, axis_title=text, legend_text=text, legend_title=text,
        axis_text_x=element_text(margin={"t": 3}),
        axis_text_y=element_text(margin={"r": 3}),
        axis_line=element_line(color="#252A30", size=.5),
        axis_ticks_major=element_line(color="#252A30", size=.5),
        axis_ticks_length_major=3.5, axis_ticks_minor=element_blank(),
        strip_text=text, strip_text_y=element_text(rotation=-90),
        plot_title=element_text(size=size, ha="left", margin={"b": 4}),
        plot_subtitle=element_text(size=size, ha="left", margin={"b": 5}),
        plot_caption=element_text(size=size, ha="left", margin={"t": 5}),
        panel_grid_minor=element_blank(), panel_grid_major=element_line(color="#EDF0F2", size=.25),
        strip_background=element_rect(fill="#F1F3F4", color="none"),
        plot_margin_left=9 / (72 * width), plot_margin_right=10 / (72 * width),
        plot_margin_top=8 / (72 * width), plot_margin_bottom=8 / (72 * width),
    )


def labels(plot, opts, title, subtitle=None):
    wrap_width = max(16, round(15 * opts.get("width", 7) * 11 / opts.get("base_size", 11)))

    def wrap(value):
        return "\n".join(textwrap.fill(clean_text(line), width=wrap_width, break_long_words=False,
                                       break_on_hyphens=False) for line in value.split("\n")) if value else ""

    titles = {"title": title, "subtitle": subtitle, "caption": None}
    settings = {key: wrap(default if opts.get(key) is None else opts[key]) for key, default in titles.items()}
    for axis in ("x", "y"):
        if opts.get(axis + "_label") is not None:
            settings[axis] = clean_text(opts[axis + "_label"])
    return plot + labs(**settings)
