"""Common-resolution Hellinger energies and donor confidence intervals."""
from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd


# Display subtotal rows directly above their children.
_COMMON_ROWS = ("total", "occupancy", "type", "within_type", "molecular")
_BIOLOGICAL = ("molecular_location", "molecular_variability", "molecular_dependence")
_TRANSCRIPT = ("molecular_mean", "molecular_second_order", "molecular_higher_order")
_LABELS = {
    "total": "Total discrepancy", "occupancy": "Cell occupancy",
    "type": "Between cell types", "within_type": "Subtypes within types",
    "molecular": "Within-state expression",
    "molecular_location": "Mean expression",
    "molecular_variability": "Within-gene variability and shape",
    "molecular_dependence": "Gene–gene dependence",
    "molecular_mean": "One transcript",
    "molecular_second_order": "Added by a second transcript",
    "molecular_higher_order": "Added beyond two transcripts",
}


def _number(value, digits=3):
    return f"{float(value):.{digits}g}".replace("e-", "e−")


def _limits(low, high):
    if pd.isna(low) or pd.isna(high):
        return "—"
    if low == high:
        return _number(low)
    for digits in (3, 4, 6, 12, 17):
        lower, upper = _number(low, digits), _number(high, digits)
        if lower != upper:
            break
    return f"{lower}–{upper}"


def _source_units(data, opts):
    """Select fitted and donor bounds on a common scale within one confidence family."""
    data = data.copy()
    selected = opts.get("statistic")
    if selected not in (None, "finite-sample", "direct"):
        raise ValueError("Select 'finite-sample' or 'direct' donor intervals for population plots.")
    original_method = data["interval_method"].fillna("").str.lower()
    family = original_method if selected is None else pd.Series(selected, index=data.index)
    recorded = pd.Series(False, index=data.index)
    for regime in ("finite-sample", "direct"):
        active = family == regime
        prefix = regime.replace("-", "_")
        for end in ("low", "high"):
            field = f"{prefix}_{end}"
            # Older bundles contain only the originally selected interval family.
            fallback = data[f"interval_{end}"].where(original_method == regime)
            limits = pd.to_numeric(data.get(field, fallback))
            if end == "low":
                recorded |= active & limits.notna()
            if opts.get("view") == "share":
                limits = pd.to_numeric(data.get(f"{prefix}_share_{end}", pd.Series(np.nan, index=data.index)))
            data.loc[active, f"interval_{end}"] = limits[active]
    data["donor_recorded"] = recorded
    data["interval_method"] = family.map({"finite-sample": "Finite-sample", "direct": "Direct"})
    if opts.get("view") == "share":
        for field, name in (("estimate", "share"), ("fitted_low", "share_low"), ("fitted_high", "share_high")):
            data[field] = pd.to_numeric(data.get(name, np.nan))
    return data


def sc_plot_population_decomposition(tables: Mapping, meta, opts):
    """Draw measured ranges without assigning a centre to a partially identified source."""
    share = opts.get("view") == "share"
    data = _source_units(tables["population_components"], opts)
    comparisons = data["comparison"].unique()
    donor_rows = data.loc[data.donor_recorded]
    with_donors = not donor_rows.empty
    interval_specs = donor_rows[["confidence", "interval_method"]].drop_duplicates()
    donor_heading = "Donor interval"
    if len(interval_specs) == 1:
        confidence, method = interval_specs.iloc[0]
        if pd.notna(confidence):
            donor_heading = f"{100 * confidence:g}% donor interval"
        if pd.notna(method):
            donor_heading += f"\n{method}"

    size = opts["base_size"]
    dark, muted, faint = "#203640", "#52666D", "#D8E1E2"
    colors = {"total": dark, **meta.colors("population_family", ["occupancy", "molecular"])}
    fig = plt.figure(figsize=(opts["width"], opts["height"]), facecolor="white")
    left, right = .046, .96
    top, bottom = .77, .235 if opts.get("caption") else .195
    axis_left, axis_right = .328, .675 if with_donors else .78
    ax = fig.add_axes([axis_left, bottom, axis_right-axis_left, top-bottom])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EBEB", lw=.65)
    ax.tick_params(axis="x", colors=muted, labelsize=.83*size, length=3)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(faint)
    unit_label = "Fitted share of total (%)" if share else "Fitted squared Hellinger distance (H²)"
    ax.set_xlabel(opts.get("x_label") or unit_label, fontsize=size*.91,
                  labelpad=7, color=dark)
    coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    def row_text(x, y, text, **style):
        ax.text(x, y, text, transform=coordinates, va="center", clip_on=False, **style)

    ordered = []
    y = .0
    for comparison in comparisons:
        rows = data.loc[data.comparison == comparison].set_index("key")
        if rows.index.has_duplicates:
            raise ValueError(f"Duplicate population components in {comparison!r}. Select one fit per comparison.")
        if len(comparisons) > 1:
            ordered.append((y, None, comparison))
            y += 1.1
        molecular_sources = _BIOLOGICAL if any(key in rows.index for key in _BIOLOGICAL) else _TRANSCRIPT
        for key in (*_COMMON_ROWS, *molecular_sources):
            if key not in rows.index:
                continue
            parent = key in ("occupancy", "molecular")
            y += .25 if parent else 0
            ordered.append((y, key, rows.loc[key]))
            y += 1
        y += .6
    ax.set_ylim(y-1.0, -.65)
    endpoints = pd.to_numeric(data["fitted_high"]).max()
    cap = 100. if share else 1.
    maximum = cap if not np.isfinite(endpoints) or endpoints <= 0 else min(cap, float(endpoints))
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0., maximum)
    limit = min(cap, max(maximum, ticks[-1]))
    ax.set_xlim(-.015*limit, limit*1.015)
    ax.set_xticks(ticks[(ticks >= 0) & (ticks <= limit+1e-14)])

    fitted_x = axis_right+.032
    donor_x = .849
    for row_y, key, row in ordered:
        if key is None:
            row_text(left, row_y, row, color=muted, fontsize=.85*size, fontweight="bold")
            if len(interval_specs) > 1:
                spec = donor_rows.loc[donor_rows.comparison == row, ["confidence", "interval_method"]]
                if len(spec):
                    confidence, method = spec.iloc[0]
                    label = " ".join(part for part in (
                        f"{100 * confidence:g}%" if pd.notna(confidence) else "",
                        str(method).lower() if pd.notna(method) else "") if part)
                    row_text(donor_x, row_y, label, color=muted, fontsize=.78*size)
            continue
        parent = key in ("total", "occupancy", "molecular")
        family = key if parent else row.parent
        color = colors[family]
        if key in ("occupancy", "molecular"):
            ax.add_line(Line2D([left, right], [row_y-.67]*2, transform=coordinates,
                               color=faint, lw=.7, clip_on=False))
        row_text(left if parent else left+.022, row_y, _LABELS.get(key, row.label),
                 fontweight="bold" if parent else "normal", fontsize=size*(1.05 if parent else .91),
                 color=dark if parent else muted)
        if pd.notna(row.estimate):
            ax.plot(row.estimate, row_y, marker="o", ms=6.5 if parent else 5.2, color=color, zorder=4)
        elif pd.notna(row.fitted_low) and pd.notna(row.fitted_high):
            # End caps locate both fitted bounds, including very narrow ranges.
            ax.plot([row.fitted_low, row.fitted_high], [row_y]*2, color=color, lw=4,
                    marker="|", markersize=7, markeredgewidth=1.5, solid_capstyle="butt", zorder=3)
        row_text(fitted_x, row_y, _limits(row.fitted_low, row.fitted_high),
                 color=dark, fontsize=.91*size, fontweight="bold" if parent else "normal")
        if with_donors:
            row_text(donor_x, row_y, _limits(row.interval_low, row.interval_high), color=muted, fontsize=.9*size)
    fig.text(left, .94, opts.get("title") or "Population response decomposition", va="center", ha="left",
             color=dark, fontsize=1.77*size, fontweight="bold")
    subtitle = opts.get("subtitle") or (comparisons[0] if len(comparisons) == 1 else None)
    if subtitle:
        fig.text(left, .885, subtitle, va="center", color=muted, fontsize=size)
    for x, label in ((left, opts.get("y_label") or "Component"), (fitted_x, "Fitted share (%)" if share else "Fitted H²"),
                     (donor_x, donor_heading if with_donors else "")):
        fig.text(x, top+.016, label, color=muted, fontsize=.81*size, fontweight="bold", va="bottom")
    handles = []
    if data["estimate"].notna().any():
        handles.append(Line2D([], [], color=dark, marker="o", ms=5.5, linestyle="", label="Fitted point"))
    if (data["estimate"].isna() & data[["fitted_low", "fitted_high"]].notna().all(axis=1)).any():
        handles.append(Line2D([], [], color=dark, lw=4, solid_capstyle="butt", label="Fitted range"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left, .054 if opts.get("caption") else .031),
               borderaxespad=0, frameon=False, ncol=max(1, len(handles)), fontsize=size*.85, labelcolor=muted,
               handlelength=1.65, columnspacing=2)
    if not with_donors:
        info = "Donor shares unavailable" if share and data.confidence.notna().any() else "Descriptive fit"
        fig.text(right, .050 if not opts.get("caption") else .073, info,
                 color=muted, ha="right", fontsize=.85*size)
    if opts.get("caption"):
        fig.text(left, .016, opts["caption"], color=muted, fontsize=.77*size)
    return fig


_INK = "#203640"
_MUTED = "#52666D"
_RULE = "#D8E1E2"


def _population_figure(opts, title, rows, cols=1, **grid):
    fig, axes = plt.subplots(rows, cols, squeeze=False, constrained_layout=True,
                             figsize=(opts["width"], opts["height"]), gridspec_kw=grid or None)
    fig.set_facecolor("white")
    fig.suptitle(opts.get("title") or title, x=.015, ha="left", color=_INK,
                 fontsize=opts["base_size"]*1.55, fontweight="bold")
    if opts.get("caption"):
        fig.supxlabel(opts["caption"], x=.015, ha="left", fontsize=opts["base_size"]*.8, color=_MUTED)
    return fig, axes


def _source_axis(ax, opts, labels, upper, *, show_labels=True):
    size = opts["base_size"]
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EBEB", lw=.75)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(_RULE)
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=.9*size, color=_INK)
    ax.tick_params(axis="y", length=0, labelleft=show_labels, pad=6)
    ax.tick_params(axis="x", labelsize=.8*size, length=3, color=_RULE, labelcolor=_MUTED)
    ax.set_ylim(len(labels)-.45, -.55)
    ax.set_xlim(-.015*upper, 1.035*upper)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2, steps=[1, 2, 2.5, 5, 10],
                                          prune=None))
    ax.set_xticks([v for v in ax.get_xticks() if 0 <= v <= upper*1.035])


def _source_labels(rows):
    return [_LABELS.get(key, label) for key, label in zip(rows.key, rows.label, strict=True)]


def _range_mark(ax, y, low, high, point, color, *, donor=False):
    if pd.isna(low) or pd.isna(high):
        ax.text(.04, y, "Unavailable", va="center", ha="left", transform=ax.get_yaxis_transform(),
                color=_MUTED, fontsize="small", fontstyle="italic")
    elif pd.notna(point) or low == high:
        ax.plot(low if pd.isna(point) else point, y, "o", color=color, ms=5.5, clip_on=False)
    else:
        ax.plot([low, high], [y, y], color=color, lw=2.2 if donor else 4,
                marker="|", ms=7, markeredgewidth=1.3, solid_capstyle="butt")


def _facets(data, opts, *, total=False):
    frame = _source_units(data, opts)
    keep = frame["is_leaf"] | ((frame.key == "total") & total)
    subset = frame.loc[keep]
    if subset.empty:
        raise ValueError("Choose a reported source contribution for this plot.")
    if subset.duplicated(["comparison", "key"]).any():
        raise ValueError("Multiple population contributions have the same comparison and source. Select one fit.")
    return list(subset.groupby("comparison", sort=False))


def _upper(frames, column, share):
    values = pd.concat([pd.to_numeric(frame[column], errors="coerce") for _, frame in frames])
    high = values.max()
    return float(high) if pd.notna(high) and high > 0 else 100. if share else 1.


def _source_colors(meta):
    families = meta.colors("population_family", ["occupancy", "molecular"])
    return {key: families["occupancy"] if key in ("occupancy", "type", "within_type") else families["molecular"]
            for key in _LABELS} | {"total": _INK}


def sc_plot_population_source_forest(tables, meta, opts):
    """Plot the contributions and donor intervals on their own labelled axes."""
    share = opts.get("view") == "share"
    facets = _facets(tables["population_components"], opts)
    donor = any(frame.donor_recorded.any() for _, frame in facets)
    title = "Source contributions and donor uncertainty" if donor else "Fitted source contributions"
    fig, axes = _population_figure(opts, title, len(facets), 1+int(donor))
    colors = _source_colors(meta)
    units = "%" if share else "H²"
    fitted_upper = _upper(facets, "fitted_high", share)
    donor_upper = _upper(facets, "interval_high", share)
    for i, (comparison, rows) in enumerate(facets):
        ax = axes[i, 0]
        labels = _source_labels(rows)
        _source_axis(ax, opts, labels, fitted_upper)
        heading = opts.get("subtitle") if len(facets) == 1 else None
        ax.set_title(heading or str(comparison), loc="left", fontsize=opts["base_size"]*.95, color=_MUTED)
        ax.set_xlabel(opts.get("x_label") or f"Fitted contribution ({units})", color=_INK)
        if opts.get("y_label"):
            ax.set_ylabel(opts["y_label"])
        if donor:
            band = axes[i, 1]
            _source_axis(band, opts, labels, donor_upper, show_labels=False)
            method = rows.loc[rows.donor_recorded]
            levels = method.confidence.dropna().unique()
            methods = method.interval_method.dropna().unique()
            coverage = f"{100*levels[0]:g}% " if len(levels) == 1 else ""
            regime = f"{methods[0].lower()} " if len(methods) == 1 else ""
            band.set_xlabel(f"{coverage}{regime}donor interval ({units})", color=_INK)
            if share and not rows.interval_high.notna().any():
                band.set_title("Donor shares unavailable", fontsize=.88*opts["base_size"], color=_MUTED)
        for y, row in enumerate(rows.itertuples()):
            color = colors[row.key]
            _range_mark(ax, y, row.fitted_low, row.fitted_high, row.estimate, color)
            if donor:
                _range_mark(band, y, row.interval_low, row.interval_high, None, color, donor=True)
    if not donor and share and any(rows.confidence.notna().any() for _, rows in facets):
        axes[0, 0].set_xlabel(opts.get("x_label") or "Fitted share of total (%) · donor shares unavailable")
    return fig


def sc_plot_population_source_waterfall(tables, meta, opts):
    """Accumulate points only for a complete, identified decomposition of one total."""
    share = opts.get("view") == "share"
    facets = _facets(tables["population_components"], opts, total=True)
    fig, axes = _population_figure(opts, "Contributions to population discrepancy", len(facets))
    upper = _upper(facets, "fitted_high", share)
    colors = _source_colors(meta)
    for i, (comparison, block) in enumerate(facets):
        leaves = block.loc[block.is_leaf]
        totals = block.loc[block.key == "total"]
        rows = pd.concat([leaves, totals])
        complete = (len(totals) == 1 and len(leaves) == block.leaf_count.iloc[0]
                    and rows.estimate.notna().all()
                    and np.isclose(leaves.estimate.sum(), totals.estimate.iloc[0], atol=0, rtol=1e-12))
        ax = axes[i, 0]
        _source_axis(ax, opts, _source_labels(rows), upper)
        units = "%" if share else "H²"
        interpretation = "Cumulative contributions" if complete else "Individual contributions and fitted bounds"
        ax.set_xlabel(opts.get("x_label") or f"{interpretation} ({units})", color=_INK)
        if opts.get("y_label"):
            ax.set_ylabel(opts["y_label"])
        subtitle = opts.get("subtitle") if len(facets) == 1 else None
        ax.set_title(subtitle or str(comparison), loc="left", fontsize=opts["base_size"]*.95, color=_MUTED)
        running = 0.
        for y, row in enumerate(rows.itertuples()):
            color = colors[row.key]
            if complete:
                left = 0. if row.key == "total" else running
                if row.estimate == 0:
                    ax.plot(left, y, "|", color=color, markersize=8)
                else:
                    ax.barh(y, row.estimate, left=left, height=.5, color=color)
                running = left + row.estimate
                if y < len(leaves)-1:
                    ax.plot([running]*2, [y+.25, y+.75], color=_MUTED, lw=.9, linestyle=":")
            else:
                _range_mark(ax, y, row.fitted_low, row.fitted_high, row.estimate, color)
            if row.key == "total":
                ax.axhline(y-.52, lw=.8, color=_RULE)
            ax.text(1.025, y, _limits(row.fitted_low, row.fitted_high), transform=ax.get_yaxis_transform(),
                    fontsize=opts["base_size"]*.87, ha="left", va="center", color=_INK,
                    fontweight="bold" if row.key == "total" else "normal")
    return fig


_GRID_LABELS = {
    "type": "Cell-type\nabundance", "within_type": "Subtype\nabundance",
    "occupancy": "Cell\noccupancy", "molecular": "Within-state\nexpression",
    "molecular_location": "Mean\nexpression", "molecular_variability": "Variability\nand shape",
    "molecular_dependence": "Gene–gene\ndependence", "molecular_mean": "One\ntranscript",
    "molecular_second_order": "Added by second\ntranscript", "molecular_higher_order": "Added beyond\ntwo transcripts",
}


def sc_plot_population_source_heatmap(tables, meta, opts):
    """Map each source to a labelled type or state, separately for each correspondence."""
    data = tables["population_locations"]
    groups = list(data.groupby(["comparison", "mapping"], sort=False))
    have_range = (data[["fitted_low", "fitted_high"]].notna().all(axis=1) & data.estimate.isna()).any()
    panels = ("fitted_low", "fitted_high") if have_range else ("fitted_low",)
    maxima = pd.to_numeric(data.fitted_high).max()
    norm = Normalize(0, float(maxima) if pd.notna(maxima) and maxima > 0 else 1)
    cmap = LinearSegmentedColormap.from_list("expression_energy", meta.sequential)
    cmap.set_bad("#E6EBED")
    size = opts["base_size"]
    fig, axes = _population_figure(opts, "Source contributions by cell population", len(groups), len(panels))
    for r, ((comparison, mapping), rows) in enumerate(groups):
        state_level = rows.level.iloc[0] == "state"
        location = "state_label" if state_level else "cell_type"
        if rows.duplicated([location, "key"]).any():
            raise ValueError("Select one population level and unique aligned labels within each mapping.")
        labels = rows[location].drop_duplicates().tolist()
        sources = rows.key.drop_duplicates().tolist()
        for c, field in enumerate(panels):
            ax = axes[r, c]
            matrix = rows.pivot(index=location, columns="key", values=field).reindex(index=labels, columns=sources)
            values = matrix.to_numpy(dtype=float, na_value=np.nan)
            img = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
            subtitle = opts.get("subtitle") if len(groups) == 1 else None
            heading = (subtitle or f"{comparison} · {mapping}") if c == 0 else ""
            if have_range:
                endpoint = "Lower fitted bound" if c == 0 else "Upper fitted bound"
                heading = (heading + "\n" if heading else "") + endpoint
            ax.set_title(heading, loc="left", color=_MUTED, fontsize=.91*size)
            ax.set_xticks(np.arange(len(sources)), labels=[_GRID_LABELS.get(key, key) for key in sources],
                          fontsize=.85*size, color=_INK)
            ax.set_yticks(np.arange(len(labels)), labels=labels if c == 0 else [""]*len(labels),
                          fontsize=.86*size, color=_INK)
            ax.tick_params(length=0, pad=5)
            if opts.get("x_label"):
                ax.set_xlabel(opts["x_label"])
            if c == 0 and opts.get("y_label"):
                ax.set_ylabel(opts["y_label"])
            ax.spines[:].set_visible(False)
            ax.set_xticks(np.arange(.5, len(sources), 1), minor=True)
            ax.set_yticks(np.arange(.5, len(labels), 1), minor=True)
            ax.tick_params(which="minor", length=0)
            ax.grid(which="minor", color="white", lw=1.5)
            for (y, x), value in np.ndenumerate(values):
                rgb = np.asarray(cmap(norm(value))[:3])
                luminance = np.dot(rgb, [0.2126, .7152, .0722])
                ax.text(x, y, _number(value) if np.isfinite(value) else "—", ha="center", va="center",
                        color="white" if luminance < .51 else _INK, fontsize=.8*size)
    bar = fig.colorbar(img, ax=axes.ravel().tolist(), orientation="horizontal", aspect=48, shrink=.42, pad=.035)
    bar.set_label("Fitted contribution (H²)", color=_INK, fontsize=.88*size)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=.78*size, length=2, color=_MUTED)
    return fig
