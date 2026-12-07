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
    value = re.sub(r"^Unmatched\s*[,·•]\s*none$", "No corresponding subtype", value)
    return re.sub(r"_+", " ", re.sub(r"\s*[·•]\s*", " / ", value))


def cell_scope(data, separator="  |  "):
    """Display the saved cell type and subtype, including aggregate levels."""
    subtype = "state" if "state" in data else "subtype"
    fields = data.reindex(columns=["cell_type", subtype]).fillna("").astype(str)
    fields = fields.apply(hierarchy_display)
    def scope(kind, state):
        if kind in ("overall", "all"):
            kind = "All cell types"
        else:
            kind = f"Cell type = {kind}" if kind else "Cell type unreported"
        if state in ("overall", "all"):
            return kind if kind == "All cell types" else separator.join((kind, "All subtypes"))
        return separator.join((kind, f"Subtype = {state}")) if state else kind
    return pd.Series([scope(kind, state) for kind, state in fields.itertuples(index=False, name=None)],
                     index=data.index, dtype=str)


def _status(value):
    if pd.isna(value):
        return "Unresolved"
    key = re.sub(r"[\s_-]+", " ", str(value).lower())
    return {
        "healthy matched": "Matched Control Subtype", "novel matched": "Matched Emergent Subtype",
        "novel unmatched": "Unmatched Emergent Subtype", "healthy unmatched": "Unmatched Control Subtype",
        "practically absent": "Practical Absence", "matched": "Reciprocal Match", "reciprocal": "Reciprocal Match",
    }.get(key, key.title())


def _condition(series):
    return pd.Categorical(series, categories=["Control", "Disease"], ordered=True)


def hierarchy_labels(values):
    """Keep display labels readable and distinguish colliding saved identifiers."""
    values = list(values)
    displays = [display_label(value) for value in values]
    repeated = set(pd.Series(displays, dtype=str).loc[lambda x: x.duplicated(keep=False)])
    labels = [f"{display_label(str(raw).split('::')[0])} / {short}"
              if short in repeated and "::" in str(raw) else short for raw, short in zip(values, displays)]
    repeated = set(pd.Series(labels, dtype=str).loc[lambda x: x.duplicated(keep=False)])
    return [str(raw) if label in repeated else label for raw, label in zip(values, labels)]


def hierarchy_display(values):
    """Map a row-aligned Series onto distinct hierarchy labels, preserving missing values."""
    keys = values.dropna().unique()
    return values.map(dict(zip(keys, hierarchy_labels(keys))), na_action="ignore")


def _hierarchy_field(data, key):
    if key == "state" and key not in data:
        key = "subtype"
    if key not in data:
        raise ValueError(f"Saved subtype coordinates require a {key} column")
    return data[key].astype("string").fillna("Unresolved").replace("", "Unresolved")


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


def sc_plot_cell_subtype_embedding(tables, meta, opts):
    saved = tables["embedding"]
    x = pd.to_numeric(saved.x, errors="coerce")
    y = pd.to_numeric(saved.y, errors="coerce")
    data = saved.assign(x=x, y=y).loc[np.isfinite(x) & np.isfinite(y)].copy()
    if data.empty:
        raise ValueError("No finite saved embedding coordinates match the filters")
    data["condition"] = _condition(data["condition"])
    data["cell_type"] = _hierarchy_field(data, "cell_type")
    data["state"] = _hierarchy_field(data, "state")
    data["assignment"] = data.status.map(_status)
    late = data.assignment.str.contains("novel|emergent|unresolved", case=False)
    data = data.loc[late.sort_values(kind="stable").index].reset_index(drop=True)
    multiple = data.comparison.nunique() > 1
    if multiple:
        data["arm"] = data.species + " " + data.condition.astype(str)

    types = meta.colors("cell_type", data.cell_type)
    subtypes = meta.colors("state", data.state)
    assignments = sorted(data.assignment.unique(), key=str.casefold)
    markers = ("o", "s", "^", "D", "v")
    p = pn.ggplot(data, pn.aes("x", "y", color="cell_type", fill="state"))
    if len(assignments) <= len(markers):
        p += pn.geom_point(pn.aes(shape="assignment"), size=1.65, stroke=.5, alpha=.9)
    else:
        # R has five shapes supporting both a colored outline and fill. Keep both
        # channels on the outer circle and draw the assignment glyph in its center.
        markers += ("+", "x", "*", "<", ">", "p", "h")
        p += pn.geom_point(shape="o", size=2.5, stroke=.55, alpha=.9)
        p += pn.geom_point(pn.aes("x", "y", shape="assignment"), color="#333333",
                           size=.65, stroke=.3, inherit_aes=False)
    type_guide = pn.guide_legend(order=1, ncol=max(1, (len(types) + 11) // 12),
                                 override_aes={"fill": "white", "shape": "o", "size": 3, "stroke": 1, "alpha": 1})
    subtype_guide = pn.guide_legend(order=2, ncol=max(1, (len(subtypes) + 11) // 12),
                                    override_aes={"color": "#444444", "shape": "o", "size": 3, "stroke": .3, "alpha": 1})
    status_guide = pn.guide_legend(order=3, position="bottom",
                                   override_aes={"color": "#41474B", "fill": "white", "size": 2.5, "alpha": 1})
    p += pn.scale_color_manual(values=types, name="Cell type", labels=hierarchy_labels)
    p += pn.scale_fill_manual(values=subtypes, name="Subtype", labels=hierarchy_labels)
    p += pn.scale_shape_manual(values={label: markers[i % len(markers)] for i, label in enumerate(assignments)},
                               name="Assignment")
    p += pn.guides(color=type_guide, fill=subtype_guide, shape=status_guide)
    p += pn.scale_x_continuous(breaks=breaks_extended(n=3))
    p += pn.scale_y_continuous(breaks=breaks_extended(n=3))
    p += theme_scdecode(opts) + pn.theme(panel_grid_major=pn.element_blank(),
                                         legend_key_height=12, legend_key_width=15, legend_spacing=4)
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
    return labels(p + pn.labs(x="Axis 1", y="Axis 2"), opts, "Cell subtype embedding")


sc_plot_cell_state_embedding = sc_plot_cell_subtype_embedding


def _subtype_composition(data, meta, opts, view):
    data["cell_type"] = _hierarchy_field(data, "cell_type")
    data["state"] = _hierarchy_field(data, "state")
    types = meta.colors("cell_type", data.cell_type)
    subtypes = meta.colors("state", data.state)
    data["parent"] = data.cell_type.map(dict(zip(types, hierarchy_labels(types))))
    data["arm"] = data.species.astype(str) + "\n" + data.condition.astype(str)
    data["column"] = data.arm if view == "group" else data.donor.astype(str)
    facets = ["comparison", "parent"] if data.comparison.nunique() > 1 else ["parent"]
    breaks = [0, 1] if view == "donor" and len(types) > 4 else [0, .5, 1]
    p = (pn.ggplot(data, pn.aes("column", "fraction", color="cell_type", fill="state"))
         + pn.geom_col(width=.82, size=.55, na_rm=True)
         + pn.scale_color_manual(values=types, name="Cell type", labels=hierarchy_labels)
         + pn.scale_fill_manual(values=subtypes, name="Subtype", labels=hierarchy_labels)
         + pn.guides(color=pn.guide_legend(order=1, override_aes={"fill": "white", "size": 1.1}),
                     fill=pn.guide_legend(order=2, ncol=max(1, (len(subtypes) + 11) // 12),
                                          override_aes={"color": "white"}))
         + pn.scale_y_continuous(labels=label_percent(), breaks=breaks, expand=(0, 0, .05, 0))
         + pn.coord_cartesian(ylim=(0, 1))
         + theme_scdecode(opts) + pn.theme(panel_grid_major_x=pn.element_blank(), legend_key_height=12))
    if view == "donor":
        p += pn.facet_grid(facets, "arm", scales="free_x", labeller=_wrapped(17))
        p += pn.scale_x_discrete(labels=_donor_tick_labels)
        p += pn.theme(strip_text_y=pn.element_text(rotation=0), panel_spacing_y=.024,
                      axis_text_x=pn.element_text(rotation=90, va="top", ha="center"))
    else:
        p += pn.facet_wrap(facets, ncol=min(2, len(types)), scales="free_x", labeller=_wrapped(25))
    return labels(p + pn.labs(x="Biological replicate" if view == "donor" else "",
                              y="Fraction within cell type"), opts, "Subtype composition")


def sc_plot_cell_composition(tables, meta, opts):
    data = tables["composition"]
    view = opts.get("view")
    within_type = view == "subtype" or not (data.level == "type").any()
    data = data.loc[data.level.isin(("state", "subtype")) if within_type else data.level == "type"]
    if data.empty:
        raise ValueError("No saved composition estimates match the requested cell hierarchy level")
    if not view or view in ("type", "subtype"):
        view = "donor" if (data.view == "donor").any() else "group"
    data = data.loc[data.view == view].copy()
    if data.empty:
        raise ValueError("The requested composition view is absent from the bundle")
    data["condition"] = _condition(data.condition)
    if within_type:
        return _subtype_composition(data, meta, opts, view)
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
    key_labels = dict(zip(keys, map(_wrapped(21), hierarchy_labels(keys))))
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
