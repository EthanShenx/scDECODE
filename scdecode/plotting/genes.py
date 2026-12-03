"""Gene attribution and coexpression plots, using the saved fit coordinates."""

from functools import lru_cache
from os.path import commonprefix
from textwrap import fill

import numpy as np
import pandas as pd
import plotnine as pn
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.transforms import ScaledTranslation
from mizani.labels import label_number

from .cells import context, display_label
from .theme import (NEUTRAL, SOURCES, SOURCE_LABELS, brewer_gradient, labels,
                    source_label, source_tick_label, theme_scdecode)


_MEMBERSHIP = {"Other": "o", "Selected panel": "D"}


@lru_cache(maxsize=2048)
def _text_width(text, size):
    return TextToPath().get_text_width_height_descent(text, FontProperties(size=size), False)[0]


def _wrap_symbol(value, width, size):
    """Wrap gene identifiers without losing their original characters."""
    lines, line = [], ""
    for char in str(value):
        if line and _text_width(line + char, size) > width:
            lines.append(line)
            line = ""
        line += char
    return "\n".join([*lines, line])


def _axis_names(values, width, size):
    """Elide a shared identifier prefix/suffix only when names exceed the budget."""
    full = list(map(str, values))
    if not full:
        return []
    prefix = commonprefix(full)
    suffix = commonprefix([name[::-1] for name in full])[::-1]
    left = len(prefix) if len(prefix) >= 4 else 0
    right = len(suffix) if len(suffix) >= 4 else 0
    labels = []
    for name in full:
        short = name
        if len(name) > left + right and _text_width(name, size) > width:
            short = ("…" if left else "") + name[left:len(name)-right] + ("…" if right else "")
        labels.append(_wrap_symbol(short, width, size))
    return labels


def _gene_ticks(opts, length_pt, max_width_pt, *, center=False):
    """Keep a tick on each gene and show full labels at legible intervals."""
    size = opts.get("base_size", 11)

    def format_labels(values):
        names = _axis_names(values, max_width_pt, size)
        if not names:
            return names
        max_lines = max(name.count("\n") + 1 for name in names)
        stride = max(1, int(np.ceil(len(names) * (1.2 * size * max_lines) / max(1, length_pt))))
        if center and stride > 1:
            # Leave room at either end of a heatmap for its neighboring panel.
            count = max(1, len(names) // stride)
            placed = {int((i + .5) * len(names) / count) for i in range(count)}
            return [name if i in placed else "" for i, name in enumerate(names)]
        return [name if (len(names) - 1 - i) % stride == 0 else "" for i, name in enumerate(names)]
    return format_labels


def _selected(data, key="panel"):
    if key not in data:
        return pd.Series(False, index=data.index)
    return data[key].astype(str).str.lower().isin(("true", "1", "yes", "selected", "in panel"))


def _gradient(values, meta, name, *, color=False, compact=False):
    numeric = pd.to_numeric(values, errors="coerce")
    limit = numeric[np.isfinite(numeric)].abs().max()
    options = {}
    if not np.isfinite(limit) or limit == 0:
        limit = 1.0
        options["breaks"] = [0]
    elif compact:
        options["breaks"] = [-limit, 0, limit]
    return brewer_gradient(meta.diverging, aesthetic="color" if color else "fill",
                 name=name, limits=(-limit, limit), na_value=NEUTRAL,
                 labels=(lambda xs: [f"{x:.2g}" for x in xs]) if compact else label_number(),
                 **options)


def _genes(data, opts):
    n = opts.get("top_genes", 20)
    if n < 1:
        raise ValueError("The displayed gene count must be positive")
    order = data["rank_score"] if "rank_score" in data else data["estimate"].abs()
    ranked = data.assign(_order=order.where(np.isfinite(order), -np.inf)).sort_values(
        ["_order", "gene"], ascending=[False, True], kind="stable")
    top = ranked["gene"].dropna().drop_duplicates().head(n).tolist()
    ranked = ranked[ranked["gene"].isin(top)].drop(columns="_order")
    ranked["gene"] = pd.Categorical(ranked["gene"], categories=top[::-1], ordered=True)
    return ranked


def sc_plot_source_gene_heatmap(tables, meta, opts):
    attrib = tables["attribution"]
    data = attrib[attrib["source"] != "overall"].copy()
    if data.empty:
        raise ValueError("No saved source-specific gene attributions match the filters")
    data["context"] = context(data)
    data = _genes(data, opts)
    gene_order = data["gene"].cat.categories.tolist()
    data["coordinate"] = "Gene attribution"
    data["selected"] = _selected(data) & np.isfinite(data["estimate"])
    columns = ["context", "coordinate", "gene", "source", "estimate", "selected"]
    data = data[columns]
    occupancy = tables.get("gene_free")
    if occupancy is not None and not occupancy.empty:
        occupancy = occupancy.assign(context=context(occupancy))
        occupancy = occupancy[occupancy["context"].isin(data["context"]) & (occupancy["source"] != "overall")]
        if not occupancy.empty:
            occupancy = occupancy.assign(gene="Occupancy", coordinate="Gene-free", selected=False)
            data = pd.concat([data, occupancy[columns]], ignore_index=True)
            gene_order.insert(0, "Occupancy")
    data["gene"] = pd.Categorical(data["gene"], gene_order, ordered=True)
    data["source"] = data["source"].map(source_label)
    source_order = [label for label in SOURCE_LABELS.values() if label in set(data["source"])]
    source_order = list(dict.fromkeys([*source_order, *data["source"]]))
    data["source"] = pd.Categorical(data["source"], source_order, ordered=True)
    data["coordinate"] = pd.Categorical(data["coordinate"], ["Gene attribution", "Gene-free"], ordered=True)
    contexts = data["context"].nunique()
    size = opts.get("base_size", 11)
    gene_height = (opts.get("height", 5) * 72 - 5 * size) / contexts
    if "Occupancy" in gene_order:
        gene_height -= size * 4.7
    ylabels = _gene_ticks(opts, gene_height, .25 * opts.get("width", 5) * 72)
    sources_span = opts.get("width", 5) * 72 - size * 11 - min(
        .25 * opts.get("width", 5) * 72, max(_text_width(g, size) for g in gene_order))
    widths = [max(_text_width(line, size) for line in source_tick_label(label).splitlines()) for label in source_order]
    adjacent = max(((left + right) / 2 for left, right in zip(widths, widths[1:])), default=0)
    angle = 90 if adjacent + 3 > sources_span / len(source_order) else 0
    p = (pn.ggplot(data, pn.aes("source", "gene", fill="estimate"))
         + pn.geom_tile(color="white", size=.31)
         + pn.geom_point(data=data[data["selected"]], color="#1A292F", fill="white", shape="o", size=1.93, stroke=.25)
         + _gradient(data["estimate"], meta, "Signed\ncontribution", compact=True)
         + pn.scale_x_discrete(labels=lambda xs: [source_tick_label(x) for x in xs])
         + pn.scale_y_discrete(labels=ylabels)
         + theme_scdecode(opts)
         + pn.theme(panel_grid_major=pn.element_blank(),
                    axis_text_x=pn.element_text(rotation=angle, ha="right" if angle else "center",
                                                va="center" if angle else "top", rotation_mode="anchor"),
                    strip_text_y=pn.element_text(rotation=-90)))
    multi = data["context"].nunique() > 1
    if multi or data["coordinate"].nunique() > 1:
        rows = ["context", "coordinate"] if multi else ["coordinate"]
        strips = data[rows].drop_duplicates().sort_values(rows)
        # ggplot2 reserves the strip label's physical width for the single occupancy row.
        size = opts.get("base_size", 11)
        strip_inches = (TextToPath().get_text_width_height_descent(
            "Gene-free", FontProperties(size=size), False)[0] + 6) / 72
        gene_height = max(.25, (opts.get("height", 5.0) - .9
                                 - strip_inches * (strips["coordinate"] == "Gene-free").sum())
                          / max(1, (strips["coordinate"] == "Gene attribution").sum()))
        heights = [strip_inches if group == "Gene-free" else gene_height for group in strips["coordinate"]]
        p += pn.facet_grid(rows=rows, scales="free_y", space={"x": [1], "y": heights})
    return labels(p + pn.labs(x="", y=""), opts, "Gene attribution by source")


class _SourceSwatch(pn.geom_point):
    """Draw one source-colored square just outside the widest gene tick label."""

    DEFAULT_PARAMS = {**pn.geom_point.DEFAULT_PARAMS, "base_size": 11}

    @staticmethod
    def draw_group(data, panel_params, coord, ax, **params):
        data = coord.transform(data, panel_params)
        width = max((_text_width(line, params["base_size"]) for label in panel_params.y.labels
                     for line in str(label).splitlines()), default=0)
        transform = ax.get_yaxis_transform() + ScaledTranslation(
            -(width + 15) / 72, 0, ax.figure.dpi_scale_trans)
        ax.scatter(np.zeros(len(data)), data["y"], transform=transform, clip_on=False,
                   s=np.pi * (data["size"] + data["stroke"])**2,
                   marker="s", c=data["fill"], edgecolors="black", linewidths=.4, zorder=params["zorder"])


def sc_plot_top_discordance_genes(tables, meta, opts):
    attrib = tables["attribution"].copy()
    if attrib.empty:
        raise ValueError("No saved gene attributions match the filters")
    attrib["context"] = context(attrib)
    by_source = attrib[(attrib["source"] != "overall") & np.isfinite(attrib["estimate"])].copy()
    data = attrib[attrib["source"] == "overall"] if (attrib["source"] == "overall").any() else attrib
    data = _genes(data, opts)
    data = data[np.isfinite(data["estimate"])].copy()
    if data.empty:
        raise ValueError("None of the selected genes has an available contribution")
    by_source["magnitude"] = by_source["estimate"].abs()
    by_source["source_order"] = by_source["source"].map(dict(zip(SOURCES, range(len(SOURCES)))))
    dominant = (by_source.sort_values(["magnitude", "source_order"], ascending=[False, True], kind="stable")
                .drop_duplicates(["context", "gene"]).set_index(["context", "gene"])["source"])
    keys = pd.MultiIndex.from_frame(data[["context", "gene"]])
    data["dominant"] = np.where(data["source"] == "overall", dominant.reindex(keys).to_numpy(), data["source"])
    data["source_display"] = data["source"].map(source_label)
    data["context"] = context(data, ["context", "source_display"])
    data["selected"] = np.where(_selected(data), "Selected panel", "Other")
    p = (pn.ggplot(data, pn.aes(y="gene"))
         + pn.geom_vline(xintercept=0, color="#819199", size=.4, linetype="dashed")
         + pn.geom_segment(pn.aes(x=0, xend="estimate", yend="gene", color="estimate"), size=.58))
    interval = data.reindex(columns=["lower", "upper"]).apply(pd.to_numeric)
    bounds = data.assign(lower=interval["lower"], upper=interval["upper"])[np.isfinite(interval).all(axis=1)]
    p += pn.geom_errorbarh(pn.aes(xmin="lower", xmax="upper"), data=bounds,
                           height=.15, size=.45, color="#59666C")
    p += pn.geom_point(pn.aes(x="estimate", color="estimate", shape="selected"), size=3.77, stroke=0)
    p += pn.geom_point(pn.aes(x="estimate", shape="selected"), data=data[data["estimate"] == 0],
                       size=3.77, color="#46535A", stroke=0)
    p += _gradient(data["estimate"], meta, "Signed contribution", color=True)
    has_membership = "panel" in data and data["panel"].notna().any()
    membership = pn.guide_legend(position="top", nrow=1) if has_membership else None
    p += pn.scale_shape_manual(values={"Other": "o", "Selected panel": (4, 0, 0)}, name="Membership",
                               guide=membership)
    p += theme_scdecode(opts)
    size = opts.get("base_size", 11)
    panel_height = (opts.get("height", 5.1) * 72 - size * (11 if has_membership else 8)) / data["context"].nunique()
    label_width = opts.get("width", 5) * 72 * .27
    p += pn.theme(legend_position="bottom", legend_title_position="top", legend_key_height=size)
    markers = data[data["dominant"].notna()]
    if not markers.empty:
        colors = meta.colors("source", markers["dominant"])
        p += _SourceSwatch(pn.aes(y="gene", x=-np.inf, fill="dominant"), data=markers,
                           inherit_aes=False, shape="s", size=2.7, color="black", stroke=.25, base_size=size)
        entry_width = max(_text_width(source_label(key), size) for key in colors) + size * 2.5
        legend_width = opts.get("width", 5) * 72 - size * 6
        cols = min(len(colors), max(1, int(legend_width / entry_width)))
        legend_formatter = source_label
        if np.ceil(len(colors) / cols) > 2:
            legend_formatter = source_tick_label
            entry_width = max(_text_width(line, size) for key in colors
                              for line in legend_formatter(key).splitlines()) + size * 2.5
            cols = min(len(colors), max(1, int(legend_width / entry_width)))
        lines = max(len(legend_formatter(key).splitlines()) for key in colors)
        extra_lines = np.ceil(len(colors) / cols) * lines - 1
        panel_height -= extra_lines * 1.35 * size / data["context"].nunique()
        p += pn.scale_fill_manual(guide=pn.guide_legend(position="bottom", ncol=cols, byrow=True),
                                  name="Largest source", values=list(colors.values()), breaks=list(colors),
                                  labels=lambda xs: [legend_formatter(x) for x in xs])
        p += pn.theme(plot_margin_left=25 / (72 * opts.get("width", 5)))
    p += pn.scale_y_discrete(labels=_gene_ticks(opts, panel_height, label_width))
    if data["context"].nunique() > 1:
        p += pn.facet_wrap("context", ncol=1, scales="free_y")
    return labels(p + pn.labs(x="Contribution to squared discordance", y=""), opts, "Top discordance genes")


def _molecular_context(data, *, source=False):
    data = data.copy()
    fields = []
    for name in ["cell_type", "state"]:
        data[name+"_display"] = data[name].map(display_label) if name in data else ""
        fields.append(name+"_display")
    if data["cell_type_display"].equals(data["state_display"]):
        fields.remove("state_display")
    fields.append("module")
    if source and "source" in data and data["source"].nunique() > 1:
        data["source_display"] = data["source"].map(source_label)
        fields.append("source_display")
    if data["comparison"].nunique() > 1:
        fields.append("comparison")
    data["context"] = context(data, fields)
    return data


def _dependency_layout(edges, attributions, opts):
    edges = edges[np.isfinite(edges["estimate"]) & np.isfinite(edges["magnitude"]) & (edges["magnitude"] >= 0)
                  & edges["gene"].notna() & edges["gene_b"].notna() & (edges["gene"] != edges["gene_b"])]
    if edges.empty:
        return None
    edges = edges.sort_values(["magnitude", "gene", "gene_b"], ascending=[False, True, True], kind="stable")
    genes = pd.unique(edges[["gene", "gene_b"]].to_numpy().ravel())[:max(2, opts.get("top_genes", 18))]
    edges = edges[edges["gene"].isin(genes) & edges["gene_b"].isin(genes)].head(max(len(genes)*3, 12)).copy()
    if edges.empty:
        return None
    genes = sorted(set(edges["gene"]) | set(edges["gene_b"]))
    angles = np.arange(len(genes)) / len(genes) * 2 * np.pi + np.pi / 2
    selected = set(edges.loc[_selected(edges), "gene"]) | set(edges.loc[_selected(edges, "panel_b"), "gene_b"])
    nodes = pd.DataFrame({"context": edges["context"].iloc[0], "module": edges["module"].iloc[0], "name": genes,
                          "x": np.cos(angles), "y": np.sin(angles),
                          "selected": ["Selected panel" if g in selected else "Other" for g in genes]})
    nodes["attribution"] = np.nan
    if attributions is not None and not attributions.empty:
        comparison = attributions[attributions["comparison"] == edges["comparison"].iloc[0]]
        related = comparison
        for key in ("cell_type", "state"):
            if key in edges and key in related:
                label = edges[key].iloc[0]
                if pd.notna(label) and label != "":
                    related = related[related[key] == label]
        if related.empty and {"cell_type", "state"} <= set(comparison):
            related = comparison[(comparison["cell_type"] == "overall") & (comparison["state"] == "overall")]
        if (related["source"] == "overall").any():
            related = related[related["source"] == "overall"]
        attrib = related[np.isfinite(related["estimate"])].copy()
        attrib["estimate"] = attrib["estimate"].abs()
        nodes["attribution"] = nodes["name"].map(attrib.groupby("gene")["estimate"].max())
    indexed = nodes.set_index("name")
    for axis in ["x", "y"]:
        edges[axis] = edges["gene"].map(indexed[axis])
        edges[axis+"end"] = edges["gene_b"].map(indexed[axis])
    return edges, nodes


class _NetworkEdge(pn.geom_segment):
    """Scale line width independently of the node-area size aesthetic."""
    DEFAULT_AES = {**pn.geom_segment.DEFAULT_AES, "linewidth": .5}

    @staticmethod
    def draw_group(data, panel_params, coord, ax, **params):
        return pn.geom_segment.draw_group(data.assign(size=data["linewidth"]), panel_params, coord, ax, **params)

    @staticmethod
    def draw_legend(data, da, lyr):
        data = data.copy()
        data["size"] = data["linewidth"]
        return pn.geom_segment.draw_legend(data, da, lyr)


def _legend_breaks(limits):
    """The 1, 2, 5 pretty interval ggplot2 uses for its two-tick size keys."""
    lo, hi = sorted(limits)
    if lo == hi:
        return [lo]
    cell = (hi - lo) / 2
    base = 10 ** np.floor(np.log10(cell))
    factor = np.searchsorted([1.4, 2.8, 7.0], cell/base)
    step = (1, 2, 5, 10)[factor] * base
    return np.arange(np.ceil(lo/step), np.floor(hi/step)+1) * step


def _numeric_labels(breaks):
    return [f"{x:.6g}" for x in breaks]


def sc_plot_dependency_network(tables, meta, opts):
    data = tables["network"]
    if "source" in data and (data["source"] == "overall").any():
        data = data[data["source"] == "overall"]
    data = _molecular_context(data, source=True)
    layouts = [_dependency_layout(rows, tables.get("attribution"), opts)
               for _, rows in data.groupby("context", sort=True)]
    layouts = [pair for pair in layouts if pair is not None]
    if not layouts:
        raise ValueError("No evaluated gene-pair contributions match the filters")
    edges, nodes = (pd.concat(frames, ignore_index=True) for frames in zip(*layouts))
    measured = np.isfinite(nodes["attribution"])
    # Two columns of labels leave edge geometry clear. Keeping vertical order
    # within each side also keeps leaders from crossing one another.
    panels = len(layouts)
    size = opts.get("base_size", 11)
    panel_width = max(72, opts.get("width", 5) * 72 - 9 * size)
    panel_height = max(30, (opts.get("height", 4) * 72 - 10 * size) / panels)
    label_space = panel_width * .25
    nodes["label"] = nodes["name"].map(lambda name: _wrap_symbol(name, label_space, size))
    side = np.where(nodes["x"] < 0, -1, 1)
    nodes["label_x"] = side * 1.10
    nodes["line_end"] = side * 1.08
    nodes["ha"] = np.where(side < 0, "right", "left")
    nodes["label_y"] = np.nan
    for _, rows in nodes.groupby([nodes["context"], side]):
        rows = rows.sort_values("y")
        heights = (rows["label"].str.count("\n") + 1) * size * 1.25
        # On very dense panels, retain the most heavily connected labels that
        # will fit. All nodes and edges remain visible and available as data.
        if heights.sum() > panel_height:
            block = edges[edges["context"] == rows["context"].iloc[0]]
            strength = pd.concat([block.groupby("gene").magnitude.sum(),
                                  block.groupby("gene_b").magnitude.sum()], axis=1).sum(axis=1)
            priority = rows.name.map(strength).sort_values(ascending=False, kind="stable").index
            keep = heights.loc[priority].cumsum() <= panel_height
            rows = rows[rows.index.isin(keep[keep].index)]
            heights = heights.loc[rows.index]
        if rows.empty:
            continue
        # Position each label at the center of a band proportional to its
        # wrapped line count; give one label its node's original y position.
        position = rows["y"] if len(rows) == 1 else -1.20 + 2.40 * (heights.cumsum() - heights / 2) / heights.sum()
        nodes.loc[rows.index, "label_y"] = position
    marked = nodes.dropna(subset=["label_y"])
    p = (pn.ggplot()
         + _NetworkEdge(pn.aes("x", "y", xend="xend", yend="yend", color="estimate", linewidth="magnitude"),
                        data=edges, alpha=.65, lineend="round")
         + pn.geom_segment(pn.aes("x", "y", xend="line_end", yend="label_y"),
                           data=marked, color="#777777", size=.25, show_legend=False)
         + pn.geom_point(pn.aes("x", "y", fill="module", shape="selected", size="attribution"),
                         data=nodes[measured], color="#29343A", stroke=.55)
         + pn.geom_point(pn.aes("x", "y", fill="module", shape="selected"),
                         data=nodes[~measured], color="#29343A", size=2.5, stroke=.55)
         + pn.geom_text(pn.aes("label_x", "label_y", label="label", ha="ha"), data=marked,
                        size=opts.get("base_size", 11), color="black")
         + pn.scale_fill_manual(name="Module", values=meta.colors("module", nodes["module"]),
                                guide="legend" if nodes["module"].nunique() > 1 else None)
         + pn.scale_shape_manual(name="Membership", values=_MEMBERSHIP)
         + pn.scale_size_continuous(name="|Attribution|", range=(2.3, 5.3), breaks=_legend_breaks, labels=_numeric_labels)
         + pn.scale_size_radius(name="Edge magnitude", aesthetics=["linewidth"], range=(.25, 1.6),
                                breaks=_legend_breaks, labels=_numeric_labels,
                                guide=pn.guide_legend(position="top", nrow=1, order=2))
         + _gradient(edges["estimate"], meta, "Signed edge", color=True, compact=True)
         + pn.guides(size=pn.guide_legend(position="top", nrow=1, order=3),
                     shape=pn.guide_legend(position="bottom", nrow=1, order=4))
         + pn.coord_cartesian(xlim=(-2.25, 2.25), ylim=(-1.24, 1.24), expand=False)
         + theme_scdecode(opts)
         + pn.theme(axis_title=pn.element_blank(), axis_text=pn.element_blank(), axis_ticks=pn.element_blank(),
                    panel_grid_major=pn.element_blank(), axis_line=pn.element_blank(), legend_position="bottom", legend_box="horizontal",
                    legend_title_position="top", legend_key_width=10))
    if len(layouts) > 1:
        p += pn.facet_wrap("context", ncol=1, labeller=pn.labeller(context=lambda x: fill(x,48)))
    subtitle = str(nodes["context"].iloc[0]) if len(layouts) == 1 else None
    return labels(p, opts, "Gene dependence discordance", subtitle=subtitle)


def sc_plot_correlation_response_heatmap(tables, meta, opts):
    data = tables["correlations"]
    if data.empty:
        raise ValueError("No saved correlation responses match the filters")
    data = _molecular_context(data)
    ordering = pd.concat([data[["gene", "order_a"]].set_axis(["gene", "order"], axis=1),
                          data[["gene_b", "order_b"]].set_axis(["gene", "order"], axis=1)])
    gene_order = ordering.sort_values(["order", "gene"])["gene"].dropna().drop_duplicates().tolist()
    panel_order = data["panel"].dropna().drop_duplicates().tolist()
    if "Difference" in panel_order:
        panel_order = [x for x in panel_order if x != "Difference"] + ["Difference"]
    data["panel"] = pd.Categorical(data["panel"], panel_order, ordered=True)
    unsupported = data["estimate"].isna() | data["status"].astype(str).str.contains(
        "unavailable|unsupported|missing", case=False, regex=True)
    data.loc[unsupported, "estimate"] = np.nan
    # Train both axes on every gene in its context, even if only one triangle is present.
    axes = []
    for name, rows in data.groupby("context", sort=True):
        genes = list(dict.fromkeys([*rows["gene"], *rows["gene_b"]]))
        for panel in rows["panel"].dropna().unique():
            axes.append(pd.DataFrame({"gene": genes, "gene_b": genes, "context": name, "panel": panel}))
    blanks = pd.concat(axes, ignore_index=True)
    blanks["panel"] = pd.Categorical(blanks["panel"], panel_order, ordered=True)
    for frame in (data, blanks):
        frame["gene"] = pd.Categorical(frame["gene"], gene_order[::-1], ordered=True)
        frame["gene_b"] = pd.Categorical(frame["gene_b"], gene_order, ordered=True)
    multi = data["context"].nunique() > 1
    width, height = opts.get("width", 7.6) * 72, opts.get("height", 3) * 72
    size = opts.get("base_size", 11)
    y_width = .20 * width
    gene_width = min(y_width, max(_text_width(str(g), size) for g in gene_order))
    x_span = max(1, (width - gene_width - size * 10) / len(panel_order))
    x_width = .25 * height
    x_label_height = max(_text_width(line, size) for name in _axis_names(gene_order, x_width, size)
                         for line in name.splitlines())
    y_span = max(1, (height - x_label_height - size * 6) / data["context"].nunique())
    p = (pn.ggplot(data, pn.aes("gene_b", "gene", fill="estimate"))
         + pn.geom_blank(pn.aes("gene_b", "gene"), data=blanks, inherit_aes=False)
         + pn.geom_tile(color="white", size=.27)
         + pn.geom_point(data=data[unsupported], color="#516067", shape="x", size=1.5, stroke=.45)
         + _gradient(data["estimate"], meta, "Correlation response")
         + pn.scale_x_discrete(labels=_gene_ticks(opts, x_span, x_width, center=True))
         + pn.scale_y_discrete(labels=_gene_ticks(opts, y_span, y_width))
         + theme_scdecode(opts)
         + pn.theme(panel_grid_major=pn.element_blank(),
                    axis_text_x=pn.element_text(rotation=90, ha="right", va="center", rotation_mode="anchor"))
         + pn.facet_wrap(["context", "panel"] if multi else ["panel"], ncol=len(panel_order),
                         scales="free" if multi else "fixed", labeller=pn.labeller(context=lambda x: fill(x,24))))
    subtitle = None if multi else str(data["context"].iloc[0])
    return labels(p + pn.labs(x="", y=""), opts, "Correlation responses", subtitle=subtitle)
