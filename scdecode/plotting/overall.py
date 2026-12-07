"""Disease-response and source-decomposition plots for saved plotting tables."""

from decimal import Decimal
import re
import textwrap

import numpy as np
import pandas as pd
import plotnine as pn
from matplotlib.artist import Artist
from matplotlib.colors import to_rgb
from matplotlib.transforms import ScaledTranslation
from mizani.breaks import breaks_extended
from mizani.labels import label_percent

from .cells import cell_scope, hierarchy_display
from .hierarchy import add_hierarchy_keys
from .population import sc_plot_population_decomposition
from .theme import NEUTRAL, SOURCES, brewer_gradient, labels, source_label, source_tick_label, theme_scdecode


MISSING_STATUS = r"^(unsupported|not[ _-]estimable|missing|unavailable|not[ _-]identified|unidentifiable)($|[ _-])"


def _table(tables, name, defaults=None):
    data = tables[name].copy().reset_index(drop=True)
    for col, value in (defaults or {}).items():
        if col not in data:
            data[col] = value
    for col in ("estimate", "lower", "upper", "share", "share_lower", "share_upper",
                "response_a", "response_b", "value", "order"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce").astype(float)
    return data


def _context(data, fields, default):
    fields = [f for f in fields if f in data]
    return pd.Series([
        ", ".join(dict.fromkeys(str(v) for v in row if pd.notna(v) and v not in ("", "overall", "all"))) or default
        for row in data[fields].itertuples(index=False, name=None)
    ], index=data.index, dtype=str)


def _facets(p, data, fields, scales="fixed", ncol=None):
    fields = [f for f in fields if f in data and data[f].nunique() > 1]
    return p + pn.facet_wrap(fields, scales=scales, ncol=ncol) if fields else p


def _source_levels(values):
    observed = list(pd.unique(np.asarray(values, dtype=object)))
    return [s for s in SOURCES if s in observed] + [s for s in observed if s not in SOURCES]


def _symmetric(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return max(abs(finite), default=0) or 1.0


def _mask_unsupported(data):
    missing = data.status.fillna("").astype(str).str.strip().str.lower().str.match(MISSING_STATUS)
    data.loc[missing, "estimate"] = np.nan


def _factor(series, levels, names=None):
    factor = pd.Categorical(series, categories=levels, ordered=True)
    return factor.rename_categories(names) if names is not None else factor


class _LabelColumn(Artist):
    """Position ranked callouts after Matplotlib knows the final panel bounds."""

    def __init__(self, ax, data, side, fontsize):
        super().__init__()
        self.side = side
        self.notes = []
        for row in data.itertuples():
            note = ax.text(0, 0, row.label, transform=ax.transAxes, ha="left" if side == "left" else "right",
                           va="center", fontsize=fontsize, color="black")
            leader, = ax.plot([], [], transform=ax.transAxes, scalex=False, scaley=False,
                              color="#999999", linewidth=.5)
            note.set_in_layout(False)
            self.notes.append((note, leader, row.label, (row.x, row.y)))

    def draw(self, renderer):
        ax = self.axes
        width = .38 * ax.bbox.width
        bottom, top = .17 * ax.bbox.height, .83 * ax.bbox.height
        selected = []
        available = top - bottom
        for note, leader, label, point in self.notes:
            # Wrap by actual device metrics. Long ortholog names and gene pairs
            # can require different line counts at the same nominal font size.
            note.set_visible(False)
            leader.set_visible(False)
            font = note.get_fontproperties()
            line = renderer.points_to_pixels(note.get_fontsize() * 1.20)
            chars = max(1, min(len(label), int(width / (.48 * line))))
            while True:
                lines = textwrap.wrap(label, width=chars)
                widest = max((renderer.get_text_width_height_descent(s, font, False)[0] for s in lines), default=0)
                if widest <= width or chars == 1:
                    break
                chars -= 1
            needed = line * len(lines) + renderer.points_to_pixels(2)
            if needed > available or widest > width:
                continue
            note.set_text("\n".join(lines))
            note.set_visible(True)
            px, py = ax.transAxes.inverted().transform(ax.transData.transform(point))
            selected.append((note, leader, px, py * ax.bbox.height, needed, widest))
            available -= needed
        selected.sort(key=lambda item: item[3])
        centers = []
        for _, _, _, target, needed, _ in selected:
            center = max(target, bottom + needed / 2)
            centers.append(center)
            bottom = center + needed / 2
        for (note, leader, px, py, needed, widest), center in zip(reversed(selected), reversed(centers)):
            center = min(center, top - needed / 2)
            x = .025 if self.side == "left" else .975
            note.set_position((x, center / ax.bbox.height))
            edge = (widest + renderer.points_to_pixels(2)) / ax.bbox.width
            leader.set_data([x + edge if self.side == "left" else x - edge, px],
                            [center / ax.bbox.height, py / ax.bbox.height])
            leader.set_visible(True)
            top = center - needed / 2


class _ResponseCallouts(pn.geom_text):
    @staticmethod
    def draw_group(data, panel_params, coord, ax, **params):
        if data.empty:
            return
        data = coord.transform(data, panel_params)
        # Split near the panel midpoint while keeping the original ranking
        # within each column in case a user requests more labels than fit.
        left = set(data.sort_values(["x", "label"], kind="stable").index[:(len(data) + 1) // 2])
        for side, rows in (("left", data.loc[data.index.isin(left)]),
                           ("right", data.loc[~data.index.isin(left)])):
            if not rows.empty:
                artist = _LabelColumn(ax, rows, side, data["size"].iloc[0])
                artist.set_zorder(params["zorder"] - .2)
                for note, leader, _, _ in artist.notes:
                    leader.set_zorder(params["zorder"] - .1)
                    note.set_zorder(params["zorder"])
                ax.add_artist(artist)


def sc_plot_disease_response_concordance(tables, meta, opts):
    defaults = dict(cell_type="", state="", gene="", gene_b="", component="", highlight=False, scale="")
    d = _table(tables, "responses", defaults)
    d = d.loc[np.isfinite(d.response_a) & np.isfinite(d.response_b)].copy()
    if d.empty:
        raise ValueError("No paired response coordinates are available in this selection.")
    d["component"] = d.component.fillna("").replace("", "Response").map(source_label)
    d["cell_scope"] = cell_scope(d)
    d["species_pair"] = d.species_a + " × " + d.species_b
    d["point_label"] = _context(d, ["gene", "gene_b"], "")
    empty = d.point_label == ""
    d.loc[empty, "point_label"] = _context(d[empty], ["cell_type", "state"], "Coordinate")
    d["marked"] = d.highlight.astype(str).str.lower().isin(("true", "t", "1", "1.0"))
    d["distance"] = abs(d.response_a - d.response_b)
    fields = ["comparison", "species_pair", "cell_scope", "component"]
    ranked = d.sort_values(["marked", "distance", "point_label"], ascending=[False, False, True], kind="stable")
    ranked = ranked.assign(context=_context(ranked, fields, "Response")).drop_duplicates(["context", "point_label"])
    selected = ranked[ranked.marked | (ranked.distance > 0)].groupby("context", sort=False).head(opts.get("top_genes", 8))
    d.loc[selected.index, "marked"] = True
    group_names = ["Other coordinate", "Highlighted coordinate"]
    d["highlight_group"] = _factor(np.where(d.marked, group_names[1], group_names[0]), group_names)
    colors = meta.colors("highlight", group_names)
    colors[group_names[0]] = NEUTRAL
    meta.used["highlight"] = dict(colors)
    limit = 1.12 * _symmetric(d[["response_a", "response_b"]].to_numpy().ravel())
    xlimit = 1.35 * limit
    ylimit = 1.22 * limit
    notes = d.loc[selected.index].copy()
    corners = pd.DataFrame({"x": np.array([-1, 1, -1, 1]) * xlimit * .96,
                            "y": np.array([1, 1, -1, -1]) * ylimit * .93,
                            "align": ["left", "right"] * 2, "quadrant": [0, 1, 2, 3]})
    quadrants = d[["species_pair", "species_a", "species_b"]].drop_duplicates().merge(corners, how="cross")
    quadrants["text"] = [(
        f"{a} down, {b} up", "Both up", "Both down", f"{a} up, {b} down"
    )[q] for a, b, q in zip(quadrants.species_a, quadrants.species_b, quadrants.quadrant)]
    long = quadrants.text.str.len() > 22
    quadrants.loc[long, "text"] = quadrants.loc[long, "text"].str.replace(", ", ",\n", regex=False)
    quadrants.loc[long, "y"] *= .94
    p = (pn.ggplot(d, pn.aes("response_a", "response_b"))
         + pn.geom_hline(yintercept=0, color=NEUTRAL, size=.38)
         + pn.geom_vline(xintercept=0, color=NEUTRAL, size=.38)
         + pn.geom_abline(slope=1, intercept=0, color="#575757", linetype="dashed", size=.45)
         + pn.geom_point(pn.aes(color="highlight_group", shape="highlight_group"), size=1.9, alpha=.83)
         + pn.geom_text(pn.aes("x", "y", label="text", ha="align"), quadrants, inherit_aes=False,
                        size=opts["base_size"], show_legend=False)
         + _ResponseCallouts(pn.aes(label="point_label", group=1), notes, size=opts["base_size"], show_legend=False)
         + pn.scale_color_manual(colors, guide=pn.guide_legend(title="", order=1))
         + pn.scale_shape_manual(dict(zip(group_names, ["o", "^"])), guide=pn.guide_legend(title="", order=1))
         + pn.coord_fixed(xlim=(-xlimit, xlimit), ylim=(-ylimit, ylimit))
         + theme_scdecode(opts) + pn.theme(legend_position="bottom", legend_box_spacing=.01))
    p = _facets(p, d, fields + ["scale"])
    same = d.species_pair.nunique() == 1
    units = d.loc[d.scale.notna() & d.scale.ne(""), "scale"].unique()
    x = d.species_a.iloc[0] if same else "First species"
    y = d.species_b.iloc[0] if same else "Second species"
    p += pn.labs(x=f"{x} disease − control", y=f"{y} disease − control" + (f"\n{units[0]}" if len(units) == 1 else ""))
    p = add_hierarchy_keys(p, d, meta, opts) + pn.theme(legend_box="vertical")
    return labels(p, opts, "Disease response concordance", d.cell_scope.iloc[0] if d.cell_scope.nunique() == 1 else None)


class _CalibrationJitter(pn.position_jitter):
    """Reproduce ggplot2's seeded horizontal jitter for the donor observations."""

    @classmethod
    def compute_layer(cls, data, params, layout):
        # R initializes MT19937 using a 32-bit LCG: 50 warm-up words, an
        # index word, then 624 state words. Each runif uses one MT output.
        word = params["random_state"]
        words = []
        for _ in range(50 + 1 + 624):
            word = (69069 * word + 1) % 2**32
            words.append(word)
        rng = np.random.RandomState()
        state = ("MT19937", np.asarray(words[-624:], dtype=np.uint32), 624, 0, 0.)
        data = data.copy()
        for indices in data.groupby("PANEL", observed=True).groups.values():
            rng.set_state(state)
            uniform = rng.randint(0, 2**32, size=len(indices), dtype=np.uint32) / 2**32
            data.loc[indices, "x"] += (2 * uniform - 1) * params["width"]
        return data


class _CalibrationGrid(pn.facet_grid):
    """Match ggplot2's facet_grid(axes="all_y", axis.labels="all_y")."""

    def compute_layout(self, data):
        layout = super().compute_layout(data)
        layout["AXIS_Y"] = True
        return layout


def sc_plot_baseline_calibration(tables, meta, opts):
    defaults = dict(lower=np.nan, upper=np.nan, scale="", component="", gene="", gene_b="",
                    cell_type="", state="", donor="", value=np.nan)
    d = _table(tables, "profiles", defaults)
    d = d.loc[d.profile.str.lower().isin(["original", "transported"])].copy()
    controls = ["0", "0.0", "control", "healthy", "baseline", "shared reference", "reference"]
    disease = ["1", "1.0", "disease", "treated", "transported disease", "case"]
    phase = d.condition.astype(str).str.strip().str.lower()
    d["phase"] = phase.map(dict.fromkeys(controls, 0) | dict.fromkeys(disease, 1))
    d = d.dropna(subset=["phase"])
    if d.empty:
        raise ValueError("No recognized original or transported profiles were saved for this selection.")
    original = d.profile.str.lower() == "original"
    d["panel"] = _factor(np.where(original, "Original", "Shared reference"), ["Original", "Shared reference"])
    stages = ["Control", "Disease", "Reference", "Transported"]
    d["stage"] = _factor(np.asarray(stages)[2 * (~original).to_numpy(dtype=int) + d.phase.to_numpy(dtype=int)], stages)
    units = d.loc[d.scale.notna() & d.scale.ne(""), "scale"].unique()
    d["component"] = d.component.fillna("").map(source_label)
    fields = ["gene", "gene_b"]
    fields += [field for field in ("comparison", "component") if d[field].nunique() > 1]
    if len(units) > 1:
        fields.append("scale")
    d["context"] = _context(d, fields, "Profile") + "\n" + cell_scope(d, separator="\n")
    d["group_id"] = d.groupby(["context", "species", "panel"], observed=True).ngroup()
    is_donor = d.donor.fillna("").astype(str) != ""
    summary = d[np.isfinite(d.estimate) & ~is_donor]
    individual = d[np.isfinite(d.value) & is_donor & original]
    if summary.empty:
        raise ValueError("No arm-level original or transported estimates were saved for this selection.")
    complete = summary[summary.groupby("group_id").phase.transform("nunique") == 2]
    changes = {}
    for (ctx, species), pair in complete[complete.panel == "Original"].groupby(["context", "species"]):
        values = pair.drop_duplicates(["phase", "estimate"]).set_index("phase").estimate
        if len(values) == 2:
            changes.setdefault(ctx, []).append(f"{species} {_signed_value(values.loc[1] - values.loc[0])}")
    strip_labels = {ctx: ctx + "\n" + "  |  ".join(effects) for ctx, effects in changes.items()}
    intervals = summary[np.isfinite(summary.lower) & np.isfinite(summary.upper) & (summary.lower <= summary.upper)]
    colors = meta.colors("species", d.species.unique())
    symbols = ["o", "^", "s", "D", "+", "x"]
    markers = {name: symbols[i % len(symbols)] for i, name in enumerate(colors)}
    n_contexts = max(1, d.context.nunique())
    # Each context has its own y scale. Budget the ticks per row, leaving
    # room above and below adjoining panels for the extreme tick labels.
    row_points = max(0, opts["height"] * 72 - 6 * opts["base_size"]) / n_contexts
    nticks = max(2, min(5, int(row_points / (1.7 * opts["base_size"]))))
    p = (pn.ggplot(summary, pn.aes("stage", "estimate", color="species", group="group_id"))
         + pn.geom_point(pn.aes("stage", "value", color="species"), individual, inherit_aes=False, size=1.25,
                         alpha=.27, position=_CalibrationJitter(width=.055, height=0, random_state=7), show_legend=False)
         + pn.geom_line(pn.aes(linetype="species"), complete, size=.77)
         + pn.geom_errorbar(pn.aes(ymin="lower", ymax="upper"), intervals, width=.07, size=.53)
         + pn.geom_point(pn.aes(shape="species"), size=2.65)
         + pn.scale_color_manual(colors, name="Species") + pn.scale_shape_manual(markers, name="Species")
         + pn.scale_linetype_discrete(name="Species") + pn.scale_x_discrete(expand=(0, .22))
         + pn.scale_y_continuous(breaks=breaks_extended(n=nticks))
         + _CalibrationGrid(rows="context", cols="panel", scales="free", drop=False,
                            labeller=pn.labeller(context=lambda s: "\n".join(
                                textwrap.fill(line, width=32, break_long_words=False)
                                for line in strip_labels.get(s, s).splitlines())))
         + pn.labs(x="", y=units[0] if len(units) == 1 else "Profile estimate")
         + theme_scdecode(opts) + pn.theme(strip_text_y=pn.element_text(rotation=0, ha="left"),
                                           panel_spacing_x=.035, panel_spacing_y=opts["base_size"] / (72 * opts["width"])))
    p = add_hierarchy_keys(p, summary, meta, opts) + pn.theme(legend_box="vertical")
    return labels(p, opts, "Baseline calibration", "Signed changes show disease − control on the original scale." if changes else None)


class _OffsetText(pn.geom_text):
    """Apply a vertical offset in font units, independent of the data range."""

    DEFAULT_AES = {**pn.geom_text.DEFAULT_AES, "font_offset": 0}

    @staticmethod
    def draw_group(data, panel_params, coord, ax, **params):
        first = len(ax.texts)
        pn.geom_text.draw_group(data, panel_params, coord, ax, **params)
        for text, offset in zip(ax.texts[first:], data.font_offset):
            # ggplot2 justifies these numeric labels by the font's cap height.
            shift = ScaledTranslation(0, offset * .72 * text.get_fontsize() / 72, ax.figure.dpi_scale_trans)
            text.set_transform(text.get_transform() + shift)
            text.set_clip_on(False)


def _signed_value(x):
    if not np.isfinite(x):
        return "×"
    if not x:
        return "0"
    if abs(x) < .001 or abs(x) >= 10000:
        return f"{x:+.2e}".replace("e-0", "e−").replace("e+0", "e")
    return format(Decimal(f"{x:+.3g}"), "+f")


def sc_plot_source_waterfall(tables, meta, opts):
    d = _table(tables, "sources", dict(status="", cell_type="", state=""))
    _mask_unsupported(d)
    d["cell_scope"] = cell_scope(d)
    d["panel"] = _context(d, ["comparison", "cell_scope"], "Overall")
    src = _source_levels(d.source)
    steps = list(map(source_label, src)) + ["Total", "Shown subtotal"]
    panels = []
    for _, rows in d.groupby("panel", sort=False):
        if rows.source.duplicated().any():
            raise ValueError("Waterfall requires one estimate per source and comparison.")
        rows = rows.iloc[np.argsort(rows.source.map(src.index))].copy()
        known = np.isfinite(rows.estimate)
        rows["end"] = rows.estimate.where(known, 0).cumsum()
        rows["start"] = rows.end.shift(1, fill_value=0)
        rows["step"] = rows.source.map(source_label)
        total = rows.iloc[[-1]].copy()
        total["step"] = "Total" if known.all() and set(rows.source) == set(SOURCES) else "Shown subtotal"
        total["source"] = "total"
        total["estimate"] = total.end if known.any() else np.nan
        total["start"] = 0
        rows = pd.concat([rows, total], ignore_index=True)
        rows["position"] = rows.step.map(steps.index) + 1
        rows["left"] = rows.position - .3
        rows["right"] = rows.position + .3
        rows["next_left"] = rows.left.shift(-1)
        panels.append(rows)
    d = pd.concat(panels, ignore_index=True)
    d["low"] = np.minimum(d.start, d.end)
    d["high"] = np.maximum(d.start, d.end)
    d["text"] = d.estimate.map(_signed_value)
    d["offset"] = np.where(d.end >= d.start, .95, -.9)
    if opts["width"] < 5:
        d["offset"] += np.where(d.position % 2 == 0, np.sign(d.offset) * 1.4, 0)
    show = np.isfinite(d.estimate)
    ticks = sorted(d.position.unique())
    colors = {**meta.colors("source", src), "total": "#4D4D4D"}
    p = (pn.ggplot(d) + pn.geom_hline(yintercept=0, color="#737373", size=.35)
         + pn.geom_segment(pn.aes("right", "end", xend="next_left", yend="end"), d.dropna(subset=["next_left"]),
                           color="#969696", size=.4, linetype="dotted")
         + pn.geom_rect(pn.aes(xmin="left", xmax="right", ymin="low", ymax="high", fill="source"),
                        d[show & (d.start != d.end)], alpha=.92)
         + pn.geom_segment(pn.aes("left", "start", xend="right", yend="end"), d[show & (d.start == d.end)],
                           color="#666666", size=.55)
         + _OffsetText(pn.aes("position", "end", label="text", font_offset="offset"), size=opts["base_size"])
         + pn.scale_fill_manual(colors, guide=None)
         + pn.scale_x_continuous(breaks=ticks, labels=[source_tick_label(steps[i-1]) for i in ticks])
         + pn.scale_y_continuous(expand=(.17, 0, .23, 0)) + pn.labs(x="", y="Contribution to\nsquared discordance")
         + theme_scdecode(opts) + pn.theme(axis_text_x=pn.element_text(rotation=90, ha="right", va="center", rotation_mode="anchor")))
    p = add_hierarchy_keys(_facets(p, d, ["panel"], ncol=1), d, meta, opts)
    return labels(p, opts, "Source contributions",
                  d.cell_scope.iloc[0] if d.panel.nunique() == 1 else None)


def _tile_labels(p, data, scale, opts):
    rgb = np.asarray([to_rgb(color) for color in scale.map(data.estimate)], dtype=float)
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    low_contrast = ((linear @ [.2126, .7152, .0722]) + .05) / .05 < 4.5
    p += pn.geom_text(pn.aes(label="text"), data[~low_contrast], size=opts["base_size"], show_legend=False)
    if low_contrast.any():
        p += pn.geom_label(pn.aes(label="text"), data[low_contrast], size=opts["base_size"],
                           label_padding=.05, label_size=0, fill="#FFFFFFD1", show_legend=False)
    return p


def sc_plot_cell_type_source_heatmap(tables, meta, opts):
    d = _table(tables, "contextual_sources", dict(state="overall", status=""))
    _mask_unsupported(d)
    d["context"] = hierarchy_display(d.cell_type)
    resolved_state = ~d.state.fillna("").isin(["", "overall", "all"])
    if resolved_state.any():
        subtype = d[resolved_state].groupby("cell_type", dropna=False).state.transform(hierarchy_display)
        d.loc[resolved_state, "context"] += " / " + subtype
    d["context"] = _factor(d.context, list(reversed(d.context.unique())))
    d["context_level"] = np.where(resolved_state, "Subtype", "Cell type")
    src = _source_levels(d.source)
    d["source"] = _factor(d.source, src)
    ticks = [textwrap.fill(source_label(s), width=14, break_long_words=False, break_on_hyphens=False) for s in src]
    limit = _symmetric(d.estimate)
    d["text"] = [f"{v:.2f}" if np.isfinite(v) else "×" for v in d.estimate]
    d["text"] = d.text.replace("-0.00", "0.00")
    scale = brewer_gradient(meta.diverging, limits=(-limit, limit), na_value=NEUTRAL,
                                    labels=lambda vals: [f"{v:.2f}" for v in vals],
                                    name="Signed contribution")
    key_column = "_cell_context_key"
    d["key_column"] = key_column
    p = (pn.ggplot(d, pn.aes("source", "context"))
         + pn.scale_x_discrete(limits=[key_column, *src], labels=["Cell\ncontext", *ticks])
         + pn.geom_tile(pn.aes(fill="estimate"), color="white", size=.42) + scale
         + pn.labs(x="", y="Cell type / Subtype" if resolved_state.any() else "Cell type")
         + theme_scdecode(opts))
    if len(d) / max(1, d.comparison.nunique()) <= 120:
        p = _tile_labels(p, d, scale, opts)
    p = _facets(p, d, ["context_level", "comparison"], scales="free_y")
    if len(src) > 2:
        p += pn.theme(axis_text_x=pn.element_text(rotation=35, ha="right", va="top", rotation_mode="anchor"))
    p = add_hierarchy_keys(p, d, meta, opts, y="context", x="key_column")
    return labels(p, opts, "Discordance sources by cellular context")


def _interactions(tables, statistic, pairwise):
    d = _table(tables, "interactions")
    if pairwise:
        eligible = (d.order == 2) & d.source_a.fillna("").ne("") & d.source_b.fillna("").ne("")
    else:
        eligible = (d.order > 2) & d.terms.fillna("").ne("")
    d = d[eligible & d.statistic.fillna("").ne("")]
    if d.empty:
        role = "pairwise" if pairwise else "higher-order"
        raise ValueError(f"No {role} interactions in this selection.")
    if not statistic:
        choices = list(d.statistic.unique())
        preferred = ["Factorial projection on total", "Shapley energy cross term", "Factorial vector norm squared"]
        statistic = next((s for s in preferred if s in choices), choices[0])
    selected = d[d.statistic.str.lower() == statistic.lower()].copy()
    if selected.empty:
        raise ValueError(f"No eligible interaction rows for statistic: {statistic}")
    return selected


def sc_plot_source_interaction_heatmap(tables, meta, opts):
    d = _interactions(tables, opts.get("statistic"), True)
    heading = d.statistic.iloc[0]
    mirror = d[d.source_a != d.source_b].rename(columns={"source_a": "source_b", "source_b": "source_a"})
    d = pd.concat([d, mirror], ignore_index=True)
    keys = _source_levels(pd.concat([d.source_a, d.source_b]))
    d["first"] = _factor(d.source_a, keys)
    d["second"] = _factor(d.source_b, keys[::-1])
    def tile_number(v):
        if not np.isfinite(v):
            return "×"
        if 0 < abs(v) < .001:
            mantissa, exponent = f"{v:.1e}".split("e")
            return f"{float(mantissa):g}e{int(exponent)}"
        return f"{v:.2g}"

    d["text"] = d.estimate.map(tile_number)
    limit = _symmetric(d.estimate)
    if "norm squared" in heading:
        scale = brewer_gradient(meta.sequential, limits=(0, limit), na_value=NEUTRAL, name="Squared norm")
    else:
        key = "Shapley cross term" if heading.startswith("Shapley") else "Factorial projection"
        scale = brewer_gradient(meta.diverging, limits=(-limit, limit), na_value=NEUTRAL, name=key)
    p = (pn.ggplot(d, pn.aes("first", "second")) + pn.geom_tile(pn.aes(fill="estimate"), color="white", size=.58)
         + pn.scale_x_discrete(labels=lambda values: [source_tick_label(v) for v in values])
         + pn.scale_y_discrete(labels=lambda values: [source_tick_label(v) for v in values])
         + scale + pn.coord_equal() + pn.labs(x="", y="") + theme_scdecode(opts)
         + pn.theme(panel_grid=pn.element_blank()))
    return labels(_facets(_tile_labels(p, d, scale, opts), d, ["comparison"]), opts, "Pairwise source interactions")


def sc_plot_source_higher_order_interactions(tables, meta, opts):
    d = _interactions(tables, opts.get("statistic"), False)
    statistic = d.statistic.iloc[0]
    d["term_label"] = d.terms.map(lambda s: " × ".join(source_label(v) for v in re.split(r" / | \+ | × ", s)))
    ordered = d.sort_values(["order", "estimate"], ascending=False, kind="stable").term_label.unique()
    d["term_label"] = _factor(d.term_label, list(reversed(ordered)))
    d["order_label"] = d.order.map(lambda v: f"Order {v:g}")

    columns = ["comparison", "order_label"] if d.comparison.nunique() > 1 else ["order_label"]
    color = meta.colors("interaction", ["Estimate"])["Estimate"]
    term_width = max(22, round(opts["width"] * 72 * .44 / (.54 * opts["base_size"])))
    p = (pn.ggplot(d, pn.aes("estimate", "term_label"))
         + pn.geom_vline(xintercept=0, color="#ADADAD", size=.4)
         + pn.geom_segment(pn.aes(x=0, xend="estimate", yend="term_label"), color="#BABABA", size=.55)
         + pn.geom_point(color=color, size=1.8)
         + pn.scale_x_continuous(breaks=breaks_extended(n=5),
                                 labels=lambda values: [f"{v:.3g}" for v in values])
         + pn.scale_y_discrete(labels=lambda values: [
             textwrap.fill(v, width=term_width, break_long_words=False, break_on_hyphens=False) for v in values
         ])
         + pn.labs(x="Squared norm" if "norm squared" in statistic else "Signed projection", y="")
         + pn.facet_grid(rows=columns, scales="free_y", space="free_y") + theme_scdecode(opts)
         + pn.theme(panel_grid_major_y=pn.element_blank(), strip_text_y=pn.element_text(rotation=0)))
    return labels(p, opts, "Higher-order source interactions")


def sc_plot_source_forest(tables, meta, opts):
    d = _table(tables, "sources", dict(lower=np.nan, upper=np.nan, share=np.nan, share_lower=np.nan,
                                       share_upper=np.nan, status="", cell_type="", state=""))
    shares = (opts.get("statistic") or "").lower() in ("share", "shares", "percentage share", "signed share")
    if shares:
        d[["estimate", "lower", "upper"]] = d[["share", "share_lower", "share_upper"]].to_numpy()
    _mask_unsupported(d)
    available = np.isfinite(d.estimate)
    interval = available & np.isfinite(d.lower) & np.isfinite(d.upper) & (d.lower <= d.upper)
    support = ["Interval reported", "Point estimate only", "Unavailable"]
    d["support"] = _factor(np.select([~available, interval], [support[2], support[0]], default=support[1]), support)
    d["cell_scope"] = cell_scope(d)
    d["context"] = _context(d, ["comparison", "cell_scope"], "Overall")
    levels = _source_levels(d.source)[::-1]
    d["source_label"] = _factor(d.source, levels, list(map(source_label, levels)))
    bounds = np.r_[0, d[available].estimate, d[interval].lower, d[interval].upper]
    missing = d[~available].assign(margin=bounds.min() - max(.04 * np.ptp(bounds), .01 if shares else 1e-8))
    colors = meta.colors("source", d.source.unique())
    d["point_fill"] = np.where(interval, d.source.map(colors), "none")
    observed = [s for s in support if s in d.support.to_numpy()]
    p = (pn.ggplot(d, pn.aes("estimate", "source_label"))
         + pn.geom_vline(xintercept=0, color="#858585", linetype="dashed", size=.43)
         + pn.geom_segment(pn.aes(x="lower", xend="upper", yend="source_label", color="source"), d[interval], size=.65)
         + pn.geom_point(pn.aes(shape="support", color="source", fill="point_fill"), data=d[available], size=2.85, stroke=.8)
         + pn.geom_point(pn.aes(x="margin", shape="support"), data=missing, color=NEUTRAL, size=2.5, stroke=.8)
         + pn.scale_fill_identity(guide=None)
         + pn.scale_color_manual(colors, guide=None)
         + pn.scale_shape_manual(dict(zip(support, ["o", "o", "x"])), name="", limits=observed)
         + pn.guides(shape=pn.guide_legend(title="", override_aes={"fill": ["black" if s == support[0] else "none" for s in observed]}))
         + pn.labs(x="Signed share of squared discordance" if shares else "Signed contribution to squared discordance", y="")
         + theme_scdecode(opts))
    # Express small/large estimates in a common unit printed once, rather
    # than repeating the same exponent at every tick in a narrow panel.
    maximum = max(abs(bounds))
    multiplier = 1.0
    if not shares and maximum and (maximum < .001 or maximum >= 10000):
        exponent = int(np.floor(np.log10(maximum)))
        multiplier = 10.0 ** exponent
        power = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        p += pn.labs(x=f"Signed contribution (×10{power})")
    tick_labels = label_percent() if shares else lambda values: [f"{v / multiplier:.4g}" for v in values]
    p += pn.scale_x_continuous(breaks=breaks_extended(n=4), labels=tick_labels)
    p = add_hierarchy_keys(_facets(p, d, ["context"]), d, meta, opts)
    return labels(p, opts, "Source contribution forest",
                  d.cell_scope.iloc[0] if d.context.nunique() == 1 else None)
