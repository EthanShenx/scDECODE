"""Held-out reporter diagnostics and supplemental Monte Carlo calibration."""

import textwrap

import numpy as np
import pandas as pd
import plotnine as pn
from mizani.breaks import breaks_extended
from mizani.labels import label_percent

from .theme import NEUTRAL, labels, theme_scdecode


_PANEL = {
    "faithful": "Attribution only", "reconstruction": "Reconstruction only", "joint": "Joint candidate",
}
_SOURCE = {
    "overall": "Overall", "total": "Overall", "global": "Global panel", "composition": "Cell type",
    "state": "Cell state", "mean": "Mean expression", "variability": "Marginal variability",
    "dependence": "Gene dependence",
}


def _translated(values, lookup):
    return values.map(lambda value: lookup.get(str(value).lower(), value))


def _true(values):
    # Saved bundles use JSON booleans; legacy exports may serialize their string forms.
    return values.fillna(False).astype(str).str.lower().isin(["true", "t", "1", "1.0"])


def _finite(values):
    return np.isfinite(pd.to_numeric(values, errors="coerce"))


def sc_plot_attribution_reconstruction_pareto(tables, meta, opts):
    saved = tables["panel_pareto"]
    data = saved.loc[_finite(saved.coverage) & _finite(saved.improvement)].copy()
    if data.empty:
        raise ValueError("No panel has both direct coverage and a reporter reconstruction estimate.")
    data["phase"] = data.get("phase", "Evaluation phase unspecified")
    data["phase"] = data.phase.fillna("Evaluation phase unspecified").replace(
        {"heldout": "Independent holdout", "tuning": "Tuning evaluation"})
    data["lower"] = data.get("lower", np.nan)
    data["upper"] = data.get("upper", np.nan)
    marked = _true(data["pareto"]) if "pareto" in data else pd.Series(False, index=data.index)
    intervals = data[_finite(data.lower) & _finite(data.upper)]
    kinds = {"attribution": "Attribution only", **_PANEL}
    key_labels = {key: kinds.get(str(key).lower(), key) for key in data.kind.unique()}
    symbols = ("o", "^", "D", "s", "+", "*", r"$\square$", r"$\circ$", r"$\triangle$", "x",
               r"$\diamond$", r"$\triangledown$", "P", "X", "h", "H", "d", "p", "v")
    shapes = {k: symbols[i % len(symbols)] for i, k in enumerate(data.kind.unique())}
    colors = meta.colors("kind", data.kind)
    counts = np.sort(data.loc[_finite(data["size"]), "size"].unique())
    if len(counts) > 5:
        counts = counts[np.linspace(0, len(counts) - 1, 5, dtype=int)]
    p = (
        pn.ggplot(data, pn.aes("coverage", "improvement"))
        + pn.geom_hline(yintercept=0, color=NEUTRAL, linetype="dashed", size=.42)
        + pn.geom_errorbar(pn.aes(ymin="lower", ymax="upper", color="kind"), data=intervals,
                           width=.018, size=.48, show_legend=False)
        + pn.geom_point(pn.aes(size="size"), data=data[marked], shape="o", color="black", stroke=1.6,
                        fill="none", show_legend=False)
        + pn.geom_point(pn.aes(size="size", color="kind", shape="kind"), alpha=.85)
        + pn.scale_color_manual(values=colors, labels=key_labels, name="Panel criterion")
        + pn.scale_shape_manual(values=shapes, labels=key_labels, name="Panel criterion")
        + pn.scale_size_continuous(name="Genes", range=(2.6, 5.5), breaks=counts)
        + pn.guides(color=pn.guide_legend(order=1), shape=pn.guide_legend(order=1), size=pn.guide_legend(order=2))
        + pn.scale_x_continuous(labels=label_percent(accuracy=1), breaks=np.linspace(0, 1, 6),
                                expand=(.025, 0, .04, 0))
        + pn.scale_y_continuous(labels=label_percent(accuracy=1))
        + pn.expand_limits(x=[0, 1], y=[0, 0])
        + theme_scdecode(opts)
        + pn.labs(x="Direct molecular discordance retained", y="Reporter error reduction\nversus design baseline")
    )
    if data.comparison.nunique() > 1:
        p += pn.facet_wrap(["comparison", "phase"])
    elif data.phase.nunique() > 1:
        p += pn.facet_wrap("phase")
    return labels(p, opts, "Attribution and reconstruction trade-off")


def sc_plot_observed_reconstructed(tables, meta, opts):
    saved = tables["reconstruction"]
    data = saved.loc[_true(saved.independent) & _finite(saved.observed) & _finite(saved.reconstructed)].copy()
    if data.empty:
        raise ValueError("No compatible independent reporter measurements and predictions were saved.")
    if opts.get("view") != "all-sources" and data.source.eq("overall").any():
        data = data.loc[data.source == "overall"].copy()
    data["source"] = _translated(data.source, _SOURCE)
    data["panel"] = _translated(data.panel, _PANEL)
    data["improvement"] = data.get("improvement", np.nan)
    groups = ["comparison", "panel", "source"]
    notes = data.loc[_finite(data.improvement), [*groups, "improvement"]].drop_duplicates()
    notes = notes.loc[~notes.duplicated(groups, keep=False)].copy()
    notes["label"] = notes.improvement.map(lambda value: f"{100*value:.1f}% error reduction")
    data = data.merge(notes[[*groups, "label"]], on=groups, how="left")
    data["panel"] = data.panel.fillna("Unspecified panel").map(lambda name: textwrap.fill(str(name), width=20))
    # Put the diagnostic in the facet header so it cannot hide predictions.
    labeled = data.label.notna()
    data.loc[labeled, "panel"] += "\n" + data.loc[labeled, "label"]
    baseline = data.loc[_finite(data.baseline)]
    series = ["Selected panel", "Design baseline"]
    curves = data.assign(series=series[0], predicted=data.reconstructed)
    present = series[:1] if baseline.empty else series
    if not baseline.empty:
        curves = pd.concat([curves, baseline.assign(series=series[1], predicted=baseline.baseline)], ignore_index=True)
    curves["series"] = pd.Categorical(curves.series, categories=present, ordered=True)
    values = np.r_[0, curves.observed, curves.predicted]
    pad = max(np.ptp(values) * .07, 1e-6)
    limits = (values.min() - pad, values.max() + pad)
    colors = meta.colors("reporter_series", series)
    marker_fills = {series[0]: colors[series[0]], series[1]: "none"}
    p = (
        pn.ggplot(curves, pn.aes("observed", "predicted", color="series", fill="series"))
        + pn.geom_abline(slope=1, intercept=0, color=NEUTRAL, linetype="dashed", size=.48)
        + pn.geom_segment(pn.aes(x="observed", xend="observed", y="baseline", yend="reconstructed"),
                          data=baseline, inherit_aes=False, color=NEUTRAL, alpha=.24, size=.42)
        + pn.geom_point(size=2.2)
        + pn.scale_color_manual(name="", values=[colors[k] for k in present], breaks=present)
        + pn.scale_fill_manual(name="", values=[marker_fills[k] for k in present], breaks=present)
        + pn.scale_x_continuous(breaks=breaks_extended(n=4))
        + pn.scale_y_continuous(breaks=breaks_extended(n=4))
        + pn.coord_equal(xlim=limits, ylim=limits, expand=False)
        + theme_scdecode(opts)
        + pn.labs(x="Observed", y="Predicted", color="", fill="")
        + pn.theme(legend_title=pn.element_blank(), legend_position="bottom", panel_spacing_x=.025)
    )
    facets = (["comparison"] if data.comparison.nunique() > 1 else []) + ["panel"]
    if set(data.source) != {"Overall"}:
        facets.append("source")
    columns = max(1, min(3, int(opts.get("width", 8) / 2.1)))
    return labels(p + pn.facet_wrap(facets, ncol=columns), opts, "Held-out reporter discordance")


def sc_plot_null_calibration(tables, meta, opts):
    data = tables["calibration"].copy()
    metrics = {"False-positive rate": "False-positive rate (5% nominal)", "Interval coverage": "Coverage (95% nominal)"}
    data["metric"] = pd.Categorical(data.metric.map(metrics), categories=metrics.values(), ordered=True)
    scenarios = sorted(data.scenario.unique(), key=lambda key: {"No disease response": 0, "Equal disease responses": 1}.get(key, 2))
    data["scenario"] = pd.Categorical(data.scenario, categories=scenarios, ordered=True)
    donors = np.sort(data.donors.unique())
    dodge = pn.position_dodge(width=.28 * np.diff(donors).min() if len(donors) > 1 else .3)
    benchmark = data[["metric", "nominal"]].drop_duplicates()
    p = (
        pn.ggplot(data, pn.aes("donors", "estimate", color="scenario", shape="scenario", linetype="scenario"))
        + pn.geom_hline(pn.aes(yintercept="nominal"), data=benchmark, color=NEUTRAL, linetype="dotted", size=.46)
        + pn.geom_line(size=.69, position=dodge)
        + pn.geom_errorbar(pn.aes(ymin="lower", ymax="upper"), width=.8, size=.49, position=dodge)
        + pn.geom_point(size=2.4, position=dodge)
        + pn.scale_color_manual(name="", values=meta.colors("scenario", scenarios))
        + pn.scale_shape_discrete(name="")
        + pn.scale_linetype_discrete(name="")
        + pn.scale_x_continuous(breaks=donors)
        + pn.scale_y_continuous(labels=label_percent(accuracy=1))
        + pn.facet_wrap("metric", scales="free_y")
        + pn.labs(x="Donors per species arm", y="")
        + theme_scdecode(opts)
        + pn.theme(legend_position="bottom", legend_title=pn.element_blank(), panel_grid_major_x=pn.element_blank())
    )
    return labels(p, opts, "Interior null calibration")
