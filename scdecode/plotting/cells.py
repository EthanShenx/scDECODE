"""Cellular landscape plots from saved assignments and captured fractions."""

import re
import textwrap

import numpy as np
import pandas as pd
import plotnine as pn
from mizani.breaks import breaks_extended
from mizani.labels import label_percent

from .theme import labels, theme_scdecode


def context(data, keys=("comparison", "cell_type", "state")):
    fields = data.reindex(columns=keys).fillna("").astype(str)
    return fields.apply(lambda row: " / ".join(x for x in row if x), axis=1)


def display_label(value):
    value = str(value)
    for code, prefix in (("healthy_shared", "Shared control"), ("healthy_unmatched", "Unmatched control"),
                         ("novel_unmatched", "Unmatched emergent"), ("novel_shared", "Shared emergent")):
        value = re.sub(r"^.*::" + code + "::", prefix + " ", value)
    value = re.sub(r"^.*::unresolved$|^__unresolved(?:_type)?__$", "Unresolved", value)
    value = re.sub(r"^Unmatched\s*[·•]\s*none$", "No corresponding state", value)
    return re.sub(r"_+", " ", re.sub(r"\s*[·•]\s*", " / ", value))


def _status(value):
    if pd.isna(value):
        return "Unresolved"
    key = re.sub(r"[\s_-]+", " ", str(value).lower())
    return {
        "healthy matched": "Matched Control State", "novel matched": "Matched Emergent State",
        "novel unmatched": "Unmatched Emergent State", "healthy unmatched": "Unmatched Control State",
        "practically absent": "Practical Absence", "matched": "Reciprocal Match", "reciprocal": "Reciprocal Match",
    }.get(key, key.title())


def _condition(series):
    return pd.Categorical(series, categories=["Control", "Disease"], ordered=True)


def _shapes(values):
    markers = ("o", "s", "^", "D", "v", "+", "x", "*", r"$\circ$", r"$\triangle$", r"$\diamond$", r"$\triangledown$")
    shapes = {}
    for index, label in enumerate(pd.unique(values)):
        if re.search(r"^Unresolved|Unknown|Insufficient", label, re.I):
            shapes[label] = "x"
        elif re.match("Practical", label, re.I):
            shapes[label] = r"$\circ$"
        else:
            shapes[label] = markers[index % len(markers)]
    return shapes


def _wrapped(width):
    def wrap(value):
        return "\n".join(textwrap.fill(line, width=width, break_long_words=False, break_on_hyphens=False)
                         for line in str(value).splitlines())
    return wrap


def _donor_tick_labels(values):
    # Leave every tick at its sample position and thin text on crowded axes.
    longest = max((len(str(value)) for value in values), default=0)
    stride = max(1, (len(values) + 9) // 10, (longest + 17) // 18)
    return [value if i % stride == 0 else "" for i, value in enumerate(values)]


def sc_plot_cell_state_embedding(tables, meta, opts):
    saved = tables["embedding"]
    x = pd.to_numeric(saved.x, errors="coerce")
    y = pd.to_numeric(saved.y, errors="coerce")
    data = saved.assign(x=x, y=y).loc[np.isfinite(x) & np.isfinite(y)].copy()
    if data.empty:
        raise ValueError("No finite saved embedding coordinates match the filters")
    data["condition"] = _condition(data["condition"])
    data["point_symbol"] = data.status.map(_status)
    data["color_value"] = data.state.mask(data.point_symbol.str.contains("Unresolved", case=False), "Unresolved")
    field, legend = "state", "Cell state"
    if data.color_value.nunique(dropna=False) > 12:
        data["color_value"] = data.cell_type
        field, legend = "cell_type", "Parent cell type"
        if data.color_value.nunique(dropna=False) > 12:
            data["color_value"] = data.point_symbol
            field, legend = "status", "Assignment"
    if field == "status":
        # Translate the full saved status registry before assigning colours to the displayed statuses.
        status_meta = type(meta)({**meta.levels, "status": [_status(x) for x in meta.levels.get("status", [])]}, opts)
        palette = status_meta.colors(field, data.color_value)
        meta.used[field] = palette
    else:
        palette = meta.colors(field, data.color_value)
    same_hue = field != "status" and len(palette) == 2 and len(set(palette.values())) == 1
    late = data.point_symbol.str.contains("novel|emergent|unresolved", case=False)
    if same_hue:
        names = data.color_value.map(display_label)
        data["point_symbol"] = names if data.point_symbol.nunique() == 1 else names + " (" + data.point_symbol + ")"
    data = data.loc[late.sort_values(kind="stable").index].reset_index(drop=True)
    fill_order = sorted(palette, key=str.casefold)
    data["color_value"] = pd.Categorical(data.color_value, categories=fill_order, ordered=True)
    multiple = data.comparison.nunique() > 1
    if multiple:
        data["arm"] = data.species + " " + data.condition.astype(str)
    shape_guide = pn.guide_legend(order=2, override_aes={"fill": "none", "size": 2.6, "alpha": 1})
    fill_guide = pn.guide_legend(order=1, override_aes={"shape": "o", "size": 2.7, "alpha": 1})
    if field == "status":
        # Shape and fill share the same legend in the high-cardinality fallback.
        fill_guide = pn.guide_legend(override_aes={"size": 2.7, "alpha": 1})
        shape_guide = pn.guide_legend()
    p = (
        pn.ggplot(data, pn.aes("x", "y", fill="color_value", shape="point_symbol"))
        + pn.geom_point(size=.83, stroke=.2, alpha=.69, color="#29343A")
        + pn.scale_fill_manual(values=palette, name=legend, labels=lambda xs: [display_label(x) for x in xs])
        + pn.scale_shape_manual(values=_shapes(data.point_symbol), name=legend if same_hue else "Assignment")
        + pn.scale_x_continuous(breaks=breaks_extended(n=3))
        + pn.scale_y_continuous(breaks=breaks_extended(n=3))
        + pn.guides(fill="none" if same_hue else fill_guide, shape=shape_guide)
        + theme_scdecode(opts)
        + pn.theme(panel_grid_major=pn.element_blank())
    )
    if multiple:
        extent = []
        for comparison, block in data.groupby("comparison", observed=True):
            for arm in block.arm.unique():
                extent.extend([(comparison, arm, block.x.min(), block.y.min()),
                               (comparison, arm, block.x.max(), block.y.max())])
        bounds = pd.DataFrame(extent, columns=["comparison", "arm", "x", "y"])
        p += pn.geom_blank(data=bounds, mapping=pn.aes("x", "y"), inherit_aes=False)
        p += pn.facet_wrap(["comparison", "arm"], ncol=4, scales="free", labeller=_wrapped(22))
    else:
        p += pn.facet_grid("species", "condition", drop=False)
        p += pn.theme(strip_text_y=pn.element_text(rotation=0))
    return labels(p + pn.labs(x="Axis 1", y="Axis 2"), opts, "Cell state embedding")


def sc_plot_cell_composition(tables, meta, opts):
    data = tables["composition"]
    data = data.loc[data.level == "type"]
    if data.empty:
        raise ValueError("No saved cell-type composition estimates match the filters")
    view = opts.get("view")
    if not view or view == "type":
        view = "donor" if (data.view == "donor").any() else "group"
    data = data.loc[data.view == view].copy()
    if data.empty:
        raise ValueError("The requested composition view is absent from the bundle")
    data["condition"] = _condition(data.condition)
    data["category"] = data.cell_type.replace("", "Unresolved").fillna("Unresolved")
    data["column"] = data.donor.astype(str) if view == "donor" else data.condition.astype(str)
    keys = sorted(data.category.unique(), key=str.casefold)
    data["category"] = pd.Categorical(data.category, categories=keys, ordered=True)
    colors = meta.colors("cell_type", keys)
    universe = list(dict.fromkeys([*meta.levels.get("cell_type", []), *keys]))
    data["context"] = data.comparison if data.comparison.nunique() > 1 else ""
    blocks = len(universe) > 12
    if blocks:
        chromatic = [key for key in universe if not re.search("unresolved|^unknown$|^unassigned$", key, re.I)]
        block = {key: f"Category group {i // 12 + 1:02d}" for i, key in enumerate(chromatic)}
        default = "Category group 01" if chromatic else "Unresolved"
        data["display_block"] = [block.get(key, default) for key in data.category]
    key_labels = {key: _wrapped(21)(display_label(key)) for key in keys}
    data["arm"] = data.species.map(_wrapped(16)) + "\n" + data.condition.astype(str)
    p = pn.ggplot(data, pn.aes("column", "fraction", fill="category"))
    if len(colors) == 2 and len(set(colors.values())) == 1:
        p += pn.geom_col(pn.aes(linetype="category"), width=.82, color="#222B31", size=.34, na_rm=True)
        p += pn.scale_linetype_manual(values=dict(zip(keys, ["solid", "dashed"])), labels=key_labels, name="Cell type")
    else:
        p += pn.geom_col(width=.82, color="white", size=.15, na_rm=True)
    p += pn.scale_fill_manual(values=colors, labels=key_labels, name="Cell type")
    p += pn.scale_y_continuous(labels=label_percent(), breaks=np.linspace(0, 1, 5), expand=(0, 0, .06, 0))
    p += pn.coord_cartesian(ylim=(0, 1))
    p += theme_scdecode(opts)
    facets = ["arm"]
    if blocks or data.comparison.nunique() > 1:
        facets = ["context", "display_block", "species", "condition"] if blocks else ["context", "species", "condition"]
    group_sizes = data.groupby(facets, observed=True).column.transform("nunique")
    longest = data.column.str.len().max()
    rotate = view == "donor" and (group_sizes.max() > 4 or longest > 8)
    if view == "donor":
        p += pn.scale_x_discrete(labels=_donor_tick_labels)
    p += pn.theme(axis_text_x=pn.element_text(rotation=90 if rotate else 0, ha="center", va="top"),
                  panel_grid_major_x=pn.element_blank(), panel_spacing_x=.035)
    if blocks:
        p += pn.guides(fill=pn.guide_legend(ncol=2)) + pn.theme(legend_position="bottom")
    # ggplot2 pads a discrete axis by .6 on each side, including panels with
    # just one bar. Mizani otherwise expands such singleton axes by .5.
    singleton = group_sizes == 1
    if singleton.any():
        panels = data.loc[singleton, facets].drop_duplicates()
        bounds = pd.concat([panels.assign(edge=.4), panels.assign(edge=1.6)], ignore_index=True)
        p += pn.geom_blank(pn.aes(x="edge"), data=bounds, inherit_aes=False)
    p += pn.facet_wrap(facets, ncol=2, scales="free_x", labeller=_wrapped(30))
    return labels(p + pn.labs(x="Biological replicate" if view == "donor" else "", y="Captured cell fraction"),
                  opts, "Cell composition")
