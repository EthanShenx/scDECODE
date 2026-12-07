"""Cell type and Subtype keys independent of the scientific colour scales."""

import textwrap

import plotnine as pn
from matplotlib.transforms import ScaledTranslation, blended_transform_factory


class _HierarchyMarker(pn.geom_point):
    """Position a swatch in data coordinates or at a fixed panel corner."""
    REQUIRED_AES = set()
    DEFAULT_PARAMS = {**pn.geom_point.DEFAULT_PARAMS, "dx": 0, "dy": 0}

    def draw_panel(self, data, panel_params, coord, ax, **params):
        data = coord.transform(data, panel_params)
        x, y = data.get("x"), data.get("y")
        transform = blended_transform_factory(ax.transAxes if x is None else ax.transData,
                                              ax.transAxes if y is None else ax.transData)
        shift = ScaledTranslation(params["dx"] / 72, params["dy"] / 72, ax.figure.dpi_scale_trans)
        ax.scatter([0] * len(data) if x is None else x, [1] * len(data) if y is None else y,
                   marker=self.shape, s=31, facecolors=data[self.key], edgecolors="#46515A",
                   linewidths=.45, transform=transform + shift, zorder=params["zorder"])

    def draw_legend(self, data, da, lyr):
        data = data.copy()
        data["fill"] = data[self.key]
        data["color"] = "#46515A"
        data["shape"], data["size"], data["stroke"] = self.shape, 3.1, .28
        return pn.geom_point.draw_legend(data, da, lyr)


class _CellTypeMarker(_HierarchyMarker):
    key, shape = "cell_type_key", "s"
    DEFAULT_AES = {**pn.geom_point.DEFAULT_AES, key: None}


class _SubtypeMarker(_HierarchyMarker):
    key, shape = "subtype_key", "o"
    DEFAULT_AES = {**pn.geom_point.DEFAULT_AES, key: None}


def add_hierarchy_keys(plot, rows, meta, opts, y=None, x=None, *, marker_factory=None):
    """Mark each displayed scope, and show legends only for named categories.

    Facet variables come from the plot. Optional x and y refer to data columns.
    When both are omitted the markers sit together in the top-left panel corner.
    """
    from .cells import hierarchy_labels

    facet = plot.facet
    facets = [v for group in ("vars", "rows", "cols") for v in getattr(facet, group, [])]
    positions = {axis: col for axis, col in (("x", x), ("y", y)) if col is not None}
    width = opts.get("width", 7) * 72
    size = opts.get("base_size", 11)
    guides_width = 0
    for key, title, geom, order in (("cell_type", "Cell type", _CellTypeMarker, 4),
                                    ("state", "Subtype", _SubtypeMarker, 5)):
        if key not in rows:
            continue
        cols = list(dict.fromkeys([*facets, *positions.values(), key]))
        selection = rows.loc[rows[key].notna() & ~rows[key].isin(["", "overall", "all"]), cols].drop_duplicates()
        if selection.empty:
            continue
        values = sorted(selection[key].astype(str).unique())
        palette = meta.colors(key, values)
        labels = [textwrap.fill(name, width=30, break_long_words=False) for name in hierarchy_labels(values)]
        item_width = 18 + size * .58 * max(len(line) for label in labels for line in label.splitlines())
        ncol = min(len(values), max(1, int((width - 65) / item_width)))
        guides_width += 60 + ncol * item_width
        dx = (5 if x is None else -4) + (8 if key == "state" else 0)
        marker = marker_factory(geom, title) if marker_factory else geom
        plot += marker(pn.aes(**positions, **{geom.key: key}), data=selection,
                     inherit_aes=False, dx=dx, dy=-4.5 if y is None else 0)
        plot += pn.scale_color_manual(values=[palette[value] for value in values], aesthetics=[geom.key],
                                      breaks=values, labels=labels,
                                      name=title, guide=pn.guide_legend(position="bottom", ncol=ncol,
                                                                        byrow=True, order=order))
    if guides_width:
        plot += pn.theme(legend_box="vertical" if guides_width > width * .8 else "horizontal",
                         legend_justification_bottom=1)
    return plot
