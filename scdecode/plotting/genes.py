"""Gene attribution and coexpression plots, using the saved fit coordinates."""

from functools import lru_cache, partial
from os.path import commonprefix
from textwrap import fill

import numpy as np
import pandas as pd
import plotnine as pn
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
from mizani.labels import label_number

from .cells import cell_scope, context
from .hierarchy import _CellTypeMarker, _SubtypeMarker, add_hierarchy_keys
from .theme import (NEUTRAL, SOURCE_LABELS, brewer_gradient, labels,
                    source_label, source_tick_label, theme_scdecode)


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


def _heatmap_y_expand(data):
    # Leave an unpainted margin for the facet's hierarchy markers.
    for key in ("cell_type", "state"):
        if key in data and (~data[key].fillna("").isin(["", "overall", "all"])).any():
            return (0, .6, .14, .8)
    return (0, .6, 0, .6)


def _gradient(values, meta, name, *, color=False, compact=False, signed=True):
    numeric = pd.to_numeric(values, errors="coerce")
    limit = numeric[np.isfinite(numeric)].abs().max()
    options = {}
    if not np.isfinite(limit) or limit == 0:
        limit = 1.0
        options["breaks"] = [0]
    elif compact:
        options["breaks"] = [-limit, 0, limit] if signed else [0, limit]
    return brewer_gradient(meta.diverging if signed else meta.sequential, aesthetic="color" if color else "fill",
                 name=name, limits=(-limit if signed else 0, limit), na_value=NEUTRAL,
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
    data["cell_scope"] = cell_scope(data)
    data["context"] = context(data, ("comparison", "cell_scope"))
    data = _genes(data, opts)
    scopes = cell_scope(data).unique()
    gene_order = data["gene"].cat.categories.tolist()
    data["coordinate"] = "Gene attribution"
    columns = ["cell_type", "state", "context", "coordinate", "gene", "source", "estimate"]
    data = data.reindex(columns=columns)
    occupancy = tables.get("gene_free")
    if occupancy is not None and not occupancy.empty:
        occupancy = occupancy.assign(cell_scope=cell_scope(occupancy))
        occupancy = occupancy.assign(context=context(occupancy, ("comparison", "cell_scope")))
        occupancy = occupancy[occupancy["context"].isin(data["context"]) & (occupancy["source"] != "overall")]
        if not occupancy.empty:
            occupancy = occupancy.assign(gene="Occupancy", coordinate="Gene-free")
            data = pd.concat([data, occupancy.reindex(columns=columns)], ignore_index=True)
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
    sources_span = opts.get("width", 5) * 72 - size * 11 - min(
        .25 * opts.get("width", 5) * 72, max(_text_width(g, size) for g in gene_order))
    widths = [max(_text_width(line, size) for line in source_tick_label(label).splitlines()) for label in source_order]
    adjacent = max(((left + right) / 2 for left, right in zip(widths, widths[1:])), default=0)
    angle = 90 if adjacent + 3 > sources_span / len(source_order) else 0
    y_expand = _heatmap_y_expand(data)
    if y_expand[2]:
        # The title, categorical legends and rotated source names all share this height.
        tick_height = max(widths) if angle else 2.4 * size
        gene_height = (gene_height - (4 * size + tick_height) / contexts) / (1 + y_expand[2])
    ylabels = _gene_ticks(opts, gene_height, .25 * opts.get("width", 5) * 72)
    p = (pn.ggplot(data, pn.aes("source", "gene", fill="estimate"))
         + pn.geom_tile(color="white", size=.31)
         + _gradient(data["estimate"], meta, "Signed\ncontribution", compact=True)
         + pn.scale_x_discrete(labels=lambda xs: [source_tick_label(x) for x in xs])
         + pn.scale_y_discrete(labels=ylabels, expand=y_expand)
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
    subtitle = "Weighted by captured cell abundance"
    if len(scopes) == 1:
        subtitle = f"{scopes[0]}\n{subtitle}"
    p = add_hierarchy_keys(p, data, meta, opts)
    return labels(p + pn.labs(x="", y=""), opts, "Gene contributions to tissue discordance", subtitle)


_RANK_TICK_LENGTH = 3.5
_RANK_X_PAD = 5
_RANK_Y_PAD = 7
_RANK_X_TEXT = dict(rotation=45, ha="right", va="top", rotation_mode="anchor")


class _RankColumn:
    """Draw a column left of the gene axis while using the native y positions."""

    def __init__(self, *args, center_pt, title, font_size, **kwargs):
        self.center_pt = center_pt
        self.title = title
        self.font_size = font_size
        super().__init__(*args, **kwargs)

    def draw_panel(self, data, panel_params, coord, ax, **params):
        fig = ax.figure
        shift_x = ScaledTranslation(self.center_pt / 72, 0, fig.dpi_scale_trans)
        positions = blended_transform_factory(fig.transFigure, ax.transData) + shift_x
        data = coord.transform(data, panel_params)
        ax.scatter(np.zeros(len(data)), data.y, transform=positions, clip_on=False,
                   marker=self.shape, s=31, facecolors=data[self.key], edgecolors="#46515A",
                   linewidths=.45, zorder=params["zorder"])
        # Align the three margin headings with the matrix's native x tick labels.
        tick_offset = ScaledTranslation(0, -(_RANK_TICK_LENGTH + _RANK_X_PAD) / 72, fig.dpi_scale_trans)
        headings = blended_transform_factory(fig.transFigure, ax.transAxes) + shift_x + tick_offset
        ax.text(0, 0, self.title, transform=headings, fontsize=self.font_size, **_RANK_X_TEXT)
        if self.key == "subtype_key":
            gene_offset = ScaledTranslation(-(_RANK_TICK_LENGTH + _RANK_Y_PAD) / 72, 0, fig.dpi_scale_trans)
            ax.text(0, 0, "Gene", transform=ax.transAxes + gene_offset + tick_offset,
                    fontsize=self.font_size, **_RANK_X_TEXT)


class _RankCellType(_RankColumn, _CellTypeMarker):
    pass


class _RankSubtype(_RankColumn, _SubtypeMarker):
    pass


def _wrap_rank_heading(text, width, size):
    """Fit plot headings in the space above the signed responses."""
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            extended = f"{line} {word}" if line else word
            if line and _text_width(extended, size) > width:
                lines.append(line)
                line = word
            else:
                line = extended
        lines.append(line)
    return "\n".join(lines)


def sc_plot_top_discordance_genes(tables, meta, opts):
    data = tables["responses"]
    keys = ["comparison", "gene", "cell_type", "state", "species_a", "species_b", "component"]
    data = data.dropna(subset=keys).copy()
    data = data[np.isfinite(data.response_a) & np.isfinite(data.response_b)].drop_duplicates()
    data = data[(data.cell_type != "overall") & (data.state != "overall")]
    if data.empty:
        raise ValueError("No comparable within-subtype responses match the filters")
    component, = data.component.unique()
    quantity = "mean expression" if component == "mean" else "log standard deviation"
    title = f"Within-subtype {quantity} responses"
    sign_key = "+ increase, − decrease" if component == "mean" else "+ more variable, − less variable"
    if data.duplicated(["comparison", "cell_type", "state", "gene"]).any():
        raise ValueError("Multiple response pairs have the same comparison, cell type, subtype and gene")
    data["difference"] = data.response_a - data.response_b
    data["magnitude"] = data.difference.abs()
    ordered = data[data.magnitude > 0].sort_values(
        ["comparison", "magnitude", "gene", "cell_type", "state"],
        ascending=[True, False, True, True, True], kind="stable")
    ranked = ordered.groupby("comparison", sort=False).head(opts.get("top_genes", 20)).copy()
    equal = sorted(set(data.comparison) - set(ranked.comparison))
    if ranked.empty:
        p = (pn.ggplot() + pn.annotate("text", x=0, y=0, label="Equal within-subtype responses in both species",
                                       size=opts.get("base_size", 11))
             + theme_scdecode(opts) + pn.theme(axis_title=pn.element_blank(), axis_text=pn.element_blank(),
                                               axis_ticks=pn.element_blank(), axis_line=pn.element_blank(),
                                               panel_grid=pn.element_blank()))
        return labels(p, opts, title, subtitle=", ".join(equal))
    ranked["row"] = [str(i) for i in range(len(ranked))]
    row_labels = dict(zip(ranked.row, ranked.gene))
    a, b = ranked.species_a, ranked.species_b
    cells = pd.concat([
        ranked.assign(column=a, value=ranked.response_a),
        ranked.assign(column=b, value=ranked.response_b),
        ranked.assign(column=a + " − " + b, value=ranked.difference),
    ], ignore_index=True)
    cells["row"] = pd.Categorical(cells.row, categories=ranked.row[::-1], ordered=True)
    cells["column"] = pd.Categorical(cells.column, categories=pd.unique(cells.column), ordered=True)
    ranked["row"] = pd.Categorical(ranked.row, categories=cells.row.cat.categories, ordered=True)
    cells["label"] = cells.value.map(lambda value: "0" if value == 0 else f"{value:+.3g}")
    limit = cells.value.abs().max()
    size = opts.get("base_size", 11)
    width = 72 * opts.get("width", 5.8)
    # The first slanted heading extends to the left of its marker. The column
    # spacing then depends on the text height, rather than the full label width.
    type_center = 9 + _text_width("Cell type", size) * np.cos(np.deg2rad(_RANK_X_TEXT["rotation"]))
    subtype_center = type_center + 1.65 * size
    left_margin = subtype_center + .75 * size

    def rank_marker(geom, title):
        kind, center = (_RankCellType, type_center) if geom is _CellTypeMarker else (_RankSubtype, subtype_center)
        return partial(kind, center_pt=center, title=title, font_size=size)

    p = (pn.ggplot(cells, pn.aes("column", "row"))
         + pn.geom_tile(pn.aes(fill="value"), alpha=.5, color="white", size=.5)
         + pn.geom_text(pn.aes(label="label"), size=size, color="black")
         + pn.scale_fill_gradientn(colors=meta.diverging, limits=(-limit, limit), guide=None)
         + pn.scale_y_discrete(labels=lambda rows: [row_labels[row] for row in rows], expand=(0, 0))
         + pn.scale_x_discrete(expand=(0, 0))
         + pn.labs(x="", y="")
         + theme_scdecode(opts)
         + pn.theme(panel_grid_major=pn.element_blank(),
                    plot_margin_left=left_margin / width,
                    legend_key_height=size, legend_key_spacing_y=1,
                    legend_spacing=4, legend_box_spacing=.015,
                    axis_text_x=pn.element_text(**_RANK_X_TEXT),
                    axis_ticks_length_major=_RANK_TICK_LENGTH,
                    axis_ticks_pad_major_y=_RANK_Y_PAD,
                    axis_ticks_pad_major_x=_RANK_X_PAD))
    if ranked.comparison.nunique() > 1:
        p += pn.facet_wrap("comparison", ncol=1, scales="free")
    p = add_hierarchy_keys(p, ranked, meta, opts, y="row", marker_factory=rank_marker)
    subtitle = f"Disease − control ({sign_key})\nRanked by absolute species difference"
    if equal:
        subtitle += "\nEqual responses in " + ", ".join(equal)
    p = labels(p, opts, title, subtitle=subtitle)
    gene_width = max(_text_width(str(gene), size) for gene in ranked.gene.unique())
    text_width = width - left_margin - gene_width - _RANK_TICK_LENGTH - _RANK_Y_PAD - 12
    if opts.get("y_label"):
        text_width -= 1.5 * size
    return p + pn.labs(title=_wrap_rank_heading(p.labels.title, text_width, size),
                       subtitle=_wrap_rank_heading(p.labels.subtitle, text_width, size))


def _molecular_context(data, *, source=False):
    data = data.copy()
    data["cell_scope"] = cell_scope(data)
    fields = ["cell_scope", "module"]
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
    nodes = pd.DataFrame({"context": edges["context"].iloc[0], "module": edges["module"].iloc[0], "name": genes,
                          "x": np.cos(angles), "y": np.sin(angles)})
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
    if "source" in data:
        overall = data["source"].eq("overall")
        groups = context(data, ("comparison", "cell_type", "state", "module"))
        data = data[overall | ~groups.isin(groups[overall])]
    data = _molecular_context(data, source=True)
    layouts = [_dependency_layout(rows, tables.get("attribution"), opts)
               for _, rows in data.groupby("context", sort=True)]
    layouts = [pair for pair in layouts if pair is not None]
    if not layouts:
        raise ValueError("No evaluated gene-pair contributions match the filters")
    edges, nodes = (pd.concat(frames, ignore_index=True) for frames in zip(*layouts))
    signed = "source" not in edges or not edges["source"].isin(["overall"]).all() or edges["estimate"].lt(0).any()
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
         + pn.geom_point(pn.aes("x", "y", fill="module", size="attribution"),
                         data=nodes[measured], color="#29343A", stroke=.55)
         + pn.geom_point(pn.aes("x", "y", fill="module"),
                         data=nodes[~measured], color="#29343A", size=2.5, stroke=.55)
         + pn.geom_text(pn.aes("label_x", "label_y", label="label", ha="ha"), data=marked,
                        size=opts.get("base_size", 11), color="black")
         + pn.scale_fill_manual(name="Module", values=meta.colors("module", nodes["module"]),
                                guide="legend" if nodes["module"].nunique() > 1 else None)
         + pn.scale_size_continuous(name="|Attribution|", range=(2.3, 5.3), breaks=_legend_breaks, labels=_numeric_labels)
         + pn.scale_size_radius(name="Edge magnitude", aesthetics=["linewidth"], range=(.25, 1.6),
                                breaks=_legend_breaks, labels=_numeric_labels,
                                guide=pn.guide_legend(position="top", nrow=1, order=2))
         + _gradient(edges["estimate"], meta, "Signed edge" if signed else "Edge contribution",
                     color=True, compact=True, signed=signed)
         + pn.guides(size=pn.guide_legend(position="top", nrow=1, order=3))
         + pn.coord_cartesian(xlim=(-2.25, 2.25), ylim=(-1.24, 1.24), expand=False)
         + theme_scdecode(opts)
         + pn.theme(axis_title=pn.element_blank(), axis_text=pn.element_blank(), axis_ticks=pn.element_blank(),
                    panel_grid_major=pn.element_blank(), axis_line=pn.element_blank(), legend_position="bottom", legend_box="horizontal",
                    legend_title_position="top", legend_key_width=10))
    if len(layouts) > 1:
        p += pn.facet_wrap("context", ncol=1, labeller=pn.labeller(context=lambda x: fill(x,48)))
    subtitle = str(nodes["context"].iloc[0]) if len(layouts) == 1 else None
    p = add_hierarchy_keys(p, edges, meta, opts)
    return labels(p, opts, "Gene dependence discordance", subtitle=subtitle)


def sc_plot_correlation_response_heatmap(tables, meta, opts):
    data = tables["correlations"]
    if data.empty:
        raise ValueError("No saved correlation responses match the filters")
    data = _molecular_context(data)
    ordering = pd.concat([data[["gene", "order_a"]].set_axis(["gene", "order"], axis=1),
                          data[["gene_b", "order_b"]].set_axis(["gene", "order"], axis=1)])
    gene_order = ordering.sort_values(["order", "gene"])["gene"].dropna().drop_duplicates().tolist()
    difference = data["panel"].eq("Difference")
    if {"species_a", "species_b"} <= set(data):
        named = difference & data.species_a.notna() & data.species_b.notna()
        data.loc[named, "panel"] = data.loc[named, "species_a"] + " − " + data.loc[named, "species_b"]
    panel_order = pd.concat([data.loc[~difference, "panel"], data.loc[difference, "panel"]]).dropna().unique().tolist()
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
    y_expand = _heatmap_y_expand(data)
    if y_expand[2]:
        y_span = (y_span - 3.5 * size / data["context"].nunique()) / (1 + y_expand[2])
    p = (pn.ggplot(data, pn.aes("gene_b", "gene", fill="estimate"))
         + pn.geom_blank(pn.aes("gene_b", "gene"), data=blanks, inherit_aes=False)
         + pn.geom_tile(color="white", size=.27)
         + pn.geom_point(data=data[unsupported], color="#516067", shape="x", size=1.5, stroke=.45)
         + _gradient(data["estimate"], meta, "Change in Pearson r")
         + pn.scale_x_discrete(labels=_gene_ticks(opts, x_span, x_width, center=True))
         + pn.scale_y_discrete(labels=_gene_ticks(opts, y_span, y_width), expand=y_expand)
         + theme_scdecode(opts)
         + pn.theme(panel_grid_major=pn.element_blank(),
                    axis_text_x=pn.element_text(rotation=90, ha="right", va="center", rotation_mode="anchor"))
         + pn.facet_wrap(["context", "panel"] if multi else ["panel"], ncol=len(panel_order),
                         scales="free" if multi else "fixed", labeller=pn.labeller(context=lambda x: fill(x,24))))
    subtitle = None if multi else str(data["context"].iloc[0])
    p = add_hierarchy_keys(p, data, meta, opts)
    return labels(p + pn.labs(x="", y=""), opts, "Correlation responses", subtitle=subtitle)
