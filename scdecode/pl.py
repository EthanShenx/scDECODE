"""One figure per function for notebooks, scripts, and saved analyses.

Pass a step result, plotting bundle, plotting-table mapping, or saved results
path. Fitted profiles contain arm estimates; passing AnnDataResult also shows
saved donor observations in baseline calibration. Pass donors= with stepwise
profiles to include the corresponding original donor observations. Each Python function returns a Matplotlib Figure. Set output to a PDF,
SVG, or PNG filename to save it as well. The optional R backend writes the
named file and returns its Path. Common options include cell_type, subtype,
source, gene, module, comparison, width, height, dpi, title, and palette.
"""

from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory

from . import viz
from . import viz_data as data


_CALIBRATION = viz.PlotSpec(
    "robustness", "calibration",
    ("scenario", "donors", "metric", "nominal", "estimate", "lower", "upper"), 8.8, 3.8,
)


def _analysis_tables(result, spec, uncertainty, donors):
    """Adapt only the scientific coordinates needed by this figure."""
    from .analysis import (
        ConditionProfiles, DiseaseResponses, StepwiseDecomposition, TransportedResponses, _check_donor_inputs,
    )
    from .core import Decomposition
    from .estimate import Fit
    from .pipeline import AnnDataResult, DonorStateProfiles

    table = spec.table
    include = {table, *spec.optional}
    fitted = None
    point = None
    weight = 0.5
    summaries = None
    if isinstance(result, DonorStateProfiles) and table == "composition" and uncertainty is None:
        comparison = result.comparison or " vs ".join(result.species)
        tables, put = data._collector(comparison)
        data._composition_rows(result.summaries, result.schema, put)
        return dict(tables), _fit_metadata(result.species, result.schema)
    if isinstance(result, AnnDataResult):
        fitted, summaries = result.fit, result.summaries
    elif isinstance(result, StepwiseDecomposition):
        fitted, weight = result.fit, result.weight
    elif isinstance(result, Fit):
        fitted = result
        if weight not in fitted.reference_results:
            if len(fitted.reference_results) != 1:
                raise ValueError("Select a reference using a stepwise decomposition.")
            weight = next(iter(fitted.reference_results))
    elif isinstance(result, Decomposition):
        point = result
    if fitted is not None:
        point = fitted.reference_results[weight]
    profiles = None
    transported = None
    if isinstance(result, ConditionProfiles):
        profiles = result
    elif isinstance(result, DiseaseResponses):
        profiles = result.profiles
    elif isinstance(result, TransportedResponses):
        transported = result
        profiles = result.responses.profiles
        weight = result.reference.weight

    if fitted is None and point is None and profiles is None:
        raise TypeError(f"Expected a calculation result, plotting tables, or a saved bundle for {table}.")
    if donors is not None:
        if not isinstance(donors, DonorStateProfiles):
            raise TypeError("donors must be the result of summarize_donor_state_profiles().")
        design = fitted if fitted is not None else profiles
        if design is None:
            raise ValueError("Supply adjusted profiles, transported responses, or a fitted comparison with donors.")
        fingerprint = getattr(result, "donor_fingerprint", None) or getattr(profiles, "donor_fingerprint", None)
        _check_donor_inputs(donors, design, fingerprint)
        summaries = donors.summaries
    if uncertainty is not None:
        if table != "sources" or fitted is None:
            raise ValueError("Supply uncertainty with a fitted source contribution result.")
        if weight != 0.5:
            raise ValueError("Bootstrap source intervals are available for the balanced reference (weight=0.5).")

    species = ()
    if fitted is not None:
        species = fitted.species
    elif profiles is not None:
        species = profiles.species
    comparison = (getattr(result, "comparison", None) or getattr(profiles, "comparison", None)
                  or " vs ".join(species) or "Comparison")
    if weight != 0.5:
        comparison = f"{comparison} (reference weight {weight:g})"
    tables, put = data._collector(comparison)
    if table in {"profiles", "responses", "correlations"}:
        if fitted is not None:
            data._response_tables(fitted, summaries, put, weight=weight, include=include)
        elif profiles is not None:
            arms = {s: (profiles.controls[s], profiles.cases[s]) for s in species}
            if transported is not None:
                for s in species:
                    arms[s] += (transported.reference.parameters, transported.by_species[s])
            data._arm_tables(profiles.schema, species, arms, summaries, put, include=include)
    elif table == "composition" and summaries is not None:
        data._composition_rows(summaries, fitted.schema, put)
    elif point is not None:
        if table == "sources":
            intervals = uncertainty.confidence.get("signed_contributions", {}) if uncertainty else {}
            signal = uncertainty and uncertainty.p_value is not None and uncertainty.p_value <= 0.05
            shares = (point.signed_shares or {}) if signal else {}
            status = uncertainty.status if uncertainty else "descriptive"
            data._source_rows(put, point.signed_contributions, shares, intervals, status)
        elif table == "interactions":
            data._factorial_projections(point, put)
            for terms, estimate in point.interactions.items():
                data._interaction(put, terms, estimate, "Shapley energy cross term")
            for terms, vector in point.factorial_interactions.items():
                data._interaction(put, terms, float(vector @ vector), "Factorial vector norm squared")
        elif table in {"contextual_sources", "attribution", "network"}:
            data._vector_tables(point, put, include=include)
    schema = point.metric.schema if point is not None else profiles.schema
    return dict(tables), _fit_metadata(species, schema)


def _fit_metadata(species, schema):
    return {"label_orders": data.schema_label_orders(species, schema)}


def _input_table(spec, columns):
    if {"key", "label", "fitted_low", "fitted_high"} <= set(columns):
        return "population_locations" if {"mapping", "level", "cell_type"} <= set(columns) else "population_components"
    return spec.table


def _bundle(result, spec, uncertainty, donors=None):
    import pandas as pd

    if donors is not None and spec.table != "profiles":
        raise ValueError("Only baseline calibration accepts donor observations.")
    if uncertainty is not None and spec.table != "sources":
        raise ValueError("Only source contribution plots accept bootstrap uncertainty.")
    if isinstance(result, (PathLike, str)):
        path = Path(result)
        import h5py

        if path.is_file() and h5py.is_hdf5(path):
            from .checkpoints import load_checkpoint

            return _bundle(load_checkpoint(path), spec, uncertainty, donors)
        if uncertainty is not None or donors is not None:
            raise ValueError("Pass a calculation result when supplying separate uncertainty or donor observations.")
        if spec is _CALIBRATION and path.is_file():
            record = viz._read_json(path)
            if "results" in record and "schema_version" not in record:
                result = record
            else:
                return viz.load_plot_data(path)
        else:
            return viz.load_plot_data(path)

    metadata = {}
    if isinstance(result, pd.DataFrame):
        metadata = {"label_orders": result.attrs.get("label_orders", {})}
        result = {_input_table(spec, result.columns): result}
    elif isinstance(result, (list, tuple)):
        columns = result[0] if result and isinstance(result[0], Mapping) else ()
        result = {_input_table(spec, columns): list(result)}
    else:
        from .downstream import GeneAttribution
        if isinstance(result, GeneAttribution):
            metadata = _fit_metadata((), result.decomposition.metric.schema)
        result = getattr(result, "plot_tables", result)
    if isinstance(result, Mapping):
        if uncertainty is not None or donors is not None:
            raise ValueError("Pass a calculation result when supplying separate uncertainty or donor observations.")
        if result.get("scale") == "squared_hellinger" and "rows" in result:
            result = {"method": "labelled_population_hellinger", "decomposition": result}
        if "schema_version" in result:
            return viz._validate_bundle(result, "in-memory plotting bundle")
        if spec is _CALIBRATION and "results" in result:
            result = {"calibration": data.calibration_rows(result)}
        if (result.get("method") == "labelled_population_hellinger" or
                {"species_order", "schema", "references"} <= result.keys() or "fixed_panel_validation" in result):
            adapted = data.adapt_saved_result(result, Path("fit.json"))
            if adapted is not None:
                return adapted
        tables = {name: (rows.astype(object).where(rows.notna(), None).to_dict("records")
                         if isinstance(rows, pd.DataFrame) else rows) for name, rows in result.items()}
    else:
        tables, metadata = _analysis_tables(result, spec, uncertainty, donors)
    return viz._validate_bundle({"schema_version": viz.SCHEMA_VERSION, "metadata": metadata, "tables": tables},
                                "in-memory plotting tables")


def _figure(
    result, name, *, output=None, backend=None, rscript=None, uncertainty=None, donors=None,
    width=None, height=None, base_size=11, dpi=300, timeout=300, top_genes=20,
    title=None, subtitle=None, caption=None, x_label=None, y_label=None, view=None, statistic=None,
    palette=None, categorical_palette=None, diverging_palette=None, sequential_palette=None,
    cell_type=(), subtype=(), state=(), source=(), gene=(), module=(), comparison=(), mapping=(), resolution=None,
):
    spec = _CALIBRATION if name == "null-calibration" else viz.PLOTS[name]
    backend = viz._backend_name(backend, rscript)
    path = Path(output) if output is not None else None
    if backend == "r" and path is None:
        raise ValueError("Set output to a PDF, SVG, or PNG filename for the R backend.")
    if path is not None and path.suffix.lower() not in {".pdf", ".svg", ".png"}:
        raise ValueError("output requires a PDF, SVG, or PNG filename.")
    if not (1 <= (width if width is not None else 7) <= 40 and 1 <= (height if height is not None else 5) <= 40
            and 40 <= dpi <= 2400 and 5 <= base_size <= 40):
        raise ValueError("Invalid figure dimensions, DPI, or font size.")
    if top_genes < 1 or timeout <= 0:
        raise ValueError("top_genes and timeout must be positive.")
    if view is not None and view not in viz.PLOT_VIEWS:
        raise ValueError(f"Unknown plot view {view!r}. Choose from {', '.join(viz.PLOT_VIEWS)}.")
    bundle = _bundle(result, spec, uncertainty, donors)
    filters = viz._plot_filters(cell_type, state, source, gene, module, comparison, subtype=subtype, mapping=mapping)
    renderer = name
    if name != "null-calibration":
        variants = viz._plot_variants(name, bundle["tables"], filters, view, resolution)
        if len(variants) != 1:
            raise viz.VisualizationError("This selection includes both population and moment fits. "
                                         "Select a comparison or pass a single fit.")
        renderer, spec = variants[0]
    if spec.table not in bundle["tables"] and name != "top-discordance-genes":
        prerequisites = {
            "embedding": "coordinates from compute_cell_subtype_embedding() (compute_cell_state_embedding() in older code)",
            "composition": "captured fractions from summarize_cell_type_composition()",
            "reconstruction": "independent reporter coordinates from evaluate_heldout_reporter_reconstruction()",
            "panel_pareto": "panel coverage and held-out reporter reconstruction evaluations",
            "calibration": "saved Monte Carlo false-positive rates and interval coverage",
        }
        requirement = prerequisites.get(spec.table, f"the {spec.table!r} plotting table")
        raise viz.VisualizationError(f"{name} requires {requirement}.")
    selected = viz._selected_tables(bundle["tables"], renderer, spec, filters, view, resolution)
    default = viz._figure_size(renderer, spec, backend, selected)
    opts = dict(width=default[0] if width is None else width, height=default[1] if height is None else height,
                dpi=dpi, base_size=base_size, title=title, subtitle=subtitle, caption=caption,
                x_label=x_label, y_label=y_label, view=view, statistic=statistic, top_genes=top_genes,
                palette=palette, categorical_palette=categorical_palette,
                diverging_palette=diverging_palette, sequential_palette=sequential_palette)
    job = {"name": name, "renderer": renderer, "category": spec.category, "opts": opts, "data": selected}
    levels = viz._color_levels(bundle)
    if backend == "python":
        import matplotlib as mpl

        from .plotting.colorbars import draw_with_colorbars
        from .plotting.render import build_plot
        from .plotting.theme import PaletteMeta

        with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
            figure = draw_with_colorbars(build_plot(job, PaletteMeta(levels, opts)), opts)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as directory:
                    temp = Path(directory) / path.name
                    figure.savefig(temp, format=path.suffix[1:].lower(), dpi=dpi, facecolor="white")
                    temp.replace(path)
        return figure

    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = {path.suffix[1:].lower(): str(path.resolve())}
    if spec is _CALIBRATION:
        viz._render_request({"settings": opts, "rows": selected["calibration"], "outputs": outputs},
                            backend, rscript, timeout, calibration=True)
    else:
        job["outputs"] = outputs
        report = viz._render_request({"jobs": [job], "metadata": bundle.get("metadata", {}), "levels": levels},
                                     backend, rscript, timeout)
        if name in report["failed"]:
            raise viz.VisualizationError(report["failed"][name])
    return path


def plot_disease_response_concordance(responses, **options):
    """Compare the two species' adjusted disease changes for matched molecular coordinates."""
    return _figure(responses, "disease-response-concordance", **options)


def plot_baseline_calibration(profiles, *, donors=None, **options):
    """Show original and shared-reference profiles. Supply donor subtype profiles to overlay observations."""
    return _figure(profiles, "baseline-calibration", donors=donors, **options)


def plot_population_decomposition(result, **options):
    """Show fitted Hellinger contributions and available donor intervals at the reported resolution.

    Supply a population fit dictionary or its saved JSON. Count fits show the
    mean, within-gene variability and joint dependence components of expression.
    Historical fits display the transcript-depth components recorded in the file.
    Width and height are in inches. An optional output path saves the returned figure.
    """
    return _figure(result, "population-decomposition", **options)


population_decomposition = plot_population_decomposition


def plot_source_contribution_waterfall(discordance, *, uncertainty=None, **options):
    """Accumulate identified source contributions; show fitted component bounds for partial population fits.

    Use view="share" for percentages on population fits. Moment fits display signed contributions.
    """
    return _figure(discordance, "source-waterfall", uncertainty=uncertainty, **options)


def plot_source_contribution_forest(discordance, *, uncertainty=None, **options):
    """Show source estimates and their uncertainty. Population fits also support view="share"."""
    return _figure(discordance, "source-forest", uncertainty=uncertainty, **options)


def plot_cell_type_source_heatmap(discordance, **options):
    """Show each cell type’s contributions. On population fits, view="subtype" displays aligned states.

    Use mapping= to select correspondences. Heatmap values are fitted energies on the fit's scale.
    """
    return _figure(discordance, "cell-type-source-heatmap", **options)


def plot_pairwise_source_interaction_heatmap(discordance, *, statistic=None, **options):
    """Compare interactions between pairs of discordance sources."""
    return _figure(discordance, "source-interaction-heatmap", statistic=statistic, **options)


def plot_higher_order_source_interactions(discordance, *, statistic=None, **options):
    """Show factorial interactions involving three to five sources."""
    return _figure(discordance, "source-higher-order-interactions", statistic=statistic, **options)


def plot_cell_subtype_embedding(embedding, **options):
    """Display cell types and subtypes on shared embedding coordinates."""
    return _figure(embedding, "cell-state-embedding", **options)

plot_cell_state_embedding = plot_cell_subtype_embedding

def plot_cell_type_composition(composition, *, view=None, **options):
    """Show captured cell-type proportions by group or biological donor."""
    if view not in (None, "group", "donor", "type", "subtype"):
        raise ValueError("For cell type composition choose group, donor, type, or subtype.")
    return _figure(composition, "cell-composition", view=view, **options)


def plot_source_gene_heatmap(attribution, **options):
    """Display signed attribution across genes and sources of discordance."""
    return _figure(attribution, "source-gene-heatmap", **options)


def plot_top_discordance_genes(responses, **options):
    """Rank gene–subtype pairs by the absolute gap between species' disease responses.

    Mean expression is the default. Set source="variability" for log standard
    deviation. The figure requires both species' fitted within-subtype changes.
    """
    return _figure(responses, "top-discordance-genes", **options)


def plot_gene_dependence_network(attribution, **options):
    """Display evaluated within-module gene pairs and their dependence contributions."""
    return _figure(attribution, "dependency-network", **options)


def plot_correlation_response_heatmap(responses, **options):
    """Compare within-subtype gene correlation changes and their species difference."""
    return _figure(responses, "correlation-response-heatmap", **options)


def plot_panel_coverage_reconstruction_tradeoff(evaluation, **options):
    """Compare candidate panels' direct coverage and held-out reporter error reduction."""
    return _figure(evaluation, "attribution-reconstruction-pareto", **options)


def plot_observed_vs_reconstructed_reporters(evaluation, **options):
    """Compare independent reporter measurements with panel and design-only predictions."""
    return _figure(evaluation, "observed-reconstructed", **options)


def plot_null_calibration(calibration, **options):
    """Display Monte Carlo false-positive rates and interval coverage with their intervals."""
    return _figure(calibration, "null-calibration", **options)
