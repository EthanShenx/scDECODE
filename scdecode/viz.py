"""Render versioned scDECODE plotting data with Python or the optional system R backend."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ._runtime import SYSTEM_R as SYSTEM_R
from ._runtime import find_rscript, rscript_command

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class PlotSpec:
    category: str
    table: str
    columns: tuple[str, ...]
    width: float = 7.5
    height: float = 5.0
    optional: tuple[str, ...] = ()


PLOTS = {
    "disease-response-concordance": PlotSpec("overall", "responses", ("response_a", "response_b", "species_a", "species_b", "component", "gene"), 5.8, 5.3),
    "baseline-calibration": PlotSpec("overall", "profiles", ("gene", "species", "condition", "profile", "estimate", "scale"), 8.6, 5.5),
    "population-decomposition": PlotSpec("decomposition", "population_components",
                                         ("key", "label", "parent", "fitted_low", "fitted_high"), 9.8, 6.2),
    "source-waterfall": PlotSpec("decomposition", "sources", ("source", "estimate"), 4.4, 5.0),
    "cell-type-source-heatmap": PlotSpec("decomposition", "contextual_sources", ("cell_type", "state", "source", "estimate", "status"), 7.5, 3.35),
    "source-interaction-heatmap": PlotSpec("decomposition", "interactions", ("source_a", "source_b", "order", "estimate", "statistic"), 7.0, 5.6),
    "source-higher-order-interactions": PlotSpec("decomposition", "interactions", ("terms", "order", "estimate", "statistic"), 9.3, 8.5),
    "source-forest": PlotSpec("decomposition", "sources", ("source", "estimate", "status"), 6.3, 2.4),
    "cell-state-embedding": PlotSpec("landscape", "embedding", ("x", "y", "species", "condition", "cell_type", "state", "status"), 8.5, 5.6),
    "cell-composition": PlotSpec("landscape", "composition", ("species", "condition", "donor", "cell_type", "fraction", "level", "view"), 5.0, 4.25),
    "source-gene-heatmap": PlotSpec("attribution", "attribution", ("source", "gene", "estimate"), 5.8, 5.35, ("gene_free",)),
    "top-discordance-genes": PlotSpec("attribution", "responses",
                                     ("comparison", "cell_type", "state", "gene", "component",
                                      "species_a", "species_b", "response_a", "response_b"), 5.8, 6.6),
    "dependency-network": PlotSpec("attribution", "network", ("gene", "gene_b", "estimate", "magnitude", "module"), 5.0, 4.0, ("attribution",)),
    "correlation-response-heatmap": PlotSpec("attribution", "correlations", ("gene", "gene_b", "panel", "estimate", "status", "order_a", "order_b"), 7.6, 3.0),
    "attribution-reconstruction-pareto": PlotSpec("panels", "panel_pareto", ("panel", "size", "coverage", "improvement", "kind", "pareto"), 6.2, 4.0),
    "observed-reconstructed": PlotSpec("robustness", "reconstruction", ("coordinate", "source", "observed", "reconstructed", "baseline", "panel", "independent"), 8.0, 4.25),
}

CATEGORIES = tuple(dict.fromkeys(spec.category for spec in PLOTS.values()))
PLOT_VIEWS = ("type", "group", "donor", "subtype", "state", "share", "all-sources")
_POPULATION_NAMES = {
    "population-decomposition": "population-decomposition",
    "source-forest": "population-source-forest",
    "source-waterfall": "population-source-waterfall",
    "cell-type-source-heatmap": "population-source-heatmap",
}
_COMPONENT_COLS = PLOTS["population-decomposition"].columns
_POPULATION_SPECS = {
    "population-decomposition": PLOTS["population-decomposition"],
    "population-source-forest": PlotSpec("decomposition", "population_components", _COMPONENT_COLS, 9.0, 3.8),
    "population-source-waterfall": PlotSpec("decomposition", "population_components", _COMPONENT_COLS, 9.0, 4.3),
    "population-source-heatmap": PlotSpec("decomposition", "population_locations",
                                         ("key", "label", "level", "cell_type", "mapping", "fitted_low", "fitted_high"),
                                         11.4, 3.7),
}

# The on-disk identifier is shared with plotting bundles written before the terminology change.
SUBTYPE_EMBEDDING = "cell-subtype-embedding"
EMBEDDING_ID = "cell-state-embedding"
_PYTHON_PLOT_SIZES = {
    "disease-response-concordance": (6.0, 5.0),
    "baseline-calibration": (8.6, 5.5),
    "source-waterfall": (4.9, 5.0),
    "cell-type-source-heatmap": (7.8, 3.7),
    "source-interaction-heatmap": (7.5, 5.8),
    "cell-composition": (5.8, 4.6),
    "source-gene-heatmap": (7.3, 6.0),
    "dependency-network": (7.1, 5.7),
    "correlation-response-heatmap": (8.6, 3.7),
}


class VisualizationError(RuntimeError):
    """A saved bundle or rendering environment cannot produce the requested plot."""


def _figure_size(name, spec, backend, tables):
    if name == "population-source-heatmap":
        rows = tables[spec.table]
        locations = {(r["comparison"], r["mapping"], r["cell_type"], r.get("state")) for r in rows}
        groups = {(r["comparison"], r["mapping"]) for r in rows}
        return spec.width, max(spec.height, 2.75 + .43 * len(locations) + .85 * (len(groups) - 1))
    if name in _POPULATION_SPECS:
        count = len({row["comparison"] for row in tables[spec.table]})
        extra = {"population-decomposition": 4.1, "population-source-forest": 2.7,
                 "population-source-waterfall": 3.1}[name]
        return spec.width, spec.height + extra * max(0, count - 1)
    if name == "cell-composition" and any(row.get("level") in ("state", "subtype") for row in tables["composition"]):
        return 8.5, 6.5
    default = spec.width, spec.height
    return _PYTHON_PLOT_SIZES.get(name, default) if backend == "python" else default


@dataclass(frozen=True)
class RenderResult:
    rendered: dict[str, tuple[Path, ...]]
    skipped: dict[str, str]
    manifest: Path
    gallery: Path | None


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise VisualizationError(f"Cannot read plotting data from {path}: {error}") from error


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_plot_bundle(path, tables, *, metadata=None):
    """Save interoperable tidy plotting tables. Missing values use JSON null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema_version": SCHEMA_VERSION, "metadata": metadata or {}, "tables": tables}
    _write_json(path, _validate_bundle(data, path))
    return path


def _validate_bundle(data, path):
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise VisualizationError(f"{path}: unsupported plotting schema. Expected {SCHEMA_VERSION}.")
    if not isinstance(data.get("tables"), dict) or not isinstance(data.get("metadata", {}), dict):
        raise VisualizationError(f"{path}: expected table and metadata objects.")
    tables = dict(data["tables"])
    for name, rows in data["tables"].items():
        if name in {"panel_membership", "panel_coverage", "stability"}:
            del tables[name]
            continue
        if not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get("comparison"), str) or not row["comparison"] for row in rows):
            raise VisualizationError(f"{path}: table {name} must contain objects with nonempty comparison labels.")
        for row in rows:
            if any(not isinstance(value, (str, bool, int, float, type(None))) for value in row.values()):
                raise VisualizationError(f"{path}: table {name} contains a non-scalar cell value.")
        if any("subtype" in row for row in rows):
            if any("subtype" in row and "state" in row and row["subtype"] != row["state"] for row in rows):
                raise VisualizationError(f"{path}: table {name} has conflicting subtype and state labels.")
            rows = [{**row, "state": row["subtype"]} if "subtype" in row else row for row in rows]
            tables[name] = rows
        # In legacy gene and edge tables these booleans marked optimizer membership.
        # Other tables use 'panel' for a supplied predictor or a correlation facet.
        if name in {"attribution", "network"} and any("panel" in r or "panel_b" in r for r in rows):
            tables[name] = [{k: v for k, v in row.items() if k not in {"panel", "panel_b"}} for row in rows]
    return {**data, "tables": tables}


def load_plot_data(results):
    """Load a bundle, saved fit JSON, or directory of versioned/scDECODE results."""
    from .viz_data import adapt_saved_result

    path = Path(results)
    if path.is_file():
        candidates = [path]
        sidecar = path.with_suffix(".plot-data.json")
        if sidecar.is_file():
            # A path reused for a population fit may retain an older moment
            # sidecar. The population record contains its own decomposition.
            try:
                source = _read_json(path)
            except VisualizationError:
                source = None
            if not isinstance(source, dict) or source.get("method") != "labelled_population_hellinger":
                candidates = [sidecar]
    elif path.is_dir():
        candidates = sorted(set(path.rglob("plot-data.json")) | set(path.rglob("*.plot-data.json")))
        candidates += sorted((*path.rglob("atlas_feasibility.json"), *path.rglob("panel_validation.json")))
        for fit in sorted({f for filename in ("fit.json", "population.json", "simulation.json")
                           for f in path.rglob(filename)}):
            try:
                record = _read_json(fit)
            except VisualizationError:
                if candidates:
                    continue
                raise
            if isinstance(record, dict) and record.get("method") == "labelled_population_hellinger":
                sidecar = fit.with_suffix(".plot-data.json")
                if sidecar in candidates:
                    candidates.remove(sidecar)
                candidates.append(fit)
    else:
        raise VisualizationError(f"Results path does not exist: {path}")
    tables, inputs, comparisons = {}, [], {}
    prior_bundle_tables = {}
    label_orders = {}
    for candidate in candidates:
        result = _read_json(candidate)
        versioned = "schema_version" in result
        bundle = _validate_bundle(result, candidate) if versioned else adapt_saved_result(result, candidate)
        if bundle is None:
            continue
        inputs.append(str(candidate.resolve()))
        for key, value in bundle.get("metadata", {}).get("comparisons", {}).items():
            comparisons.setdefault(key, value)
        for key, values in bundle.get("metadata", {}).get("label_orders", {}).items():
            label_orders.setdefault(key, [])
            label_orders[key].extend(item for item in values if item not in label_orders[key])
        for name, records in bundle["tables"].items():
            included = [row for row in records if versioned or row["comparison"] not in prior_bundle_tables.get(name, ())]
            tables.setdefault(name, []).extend(included)
            if versioned:
                prior_bundle_tables.setdefault(name, set()).update(row["comparison"] for row in records)
    if not inputs:
        raise VisualizationError("No recognized results found. Supply a fit JSON, plot-data.json, or a result directory.")
    return {"schema_version": SCHEMA_VERSION, "metadata": {"inputs": inputs, "comparisons": comparisons, "label_orders": label_orders}, "tables": tables}


def _filter(tables, filters, name):
    result = {}
    for table, rows in tables.items():
        filtered = list(rows)
        for field, terms in filters.items():
            if not terms:
                continue
            values = {str(value).casefold() for value in terms}
            selector = "component" if field == "source" and table in ("profiles", "responses") else field
            if not any(selector in row for row in rows):
                continue
            # Network and correlation gene selection keeps edges touching the genes.
            filtered = [
                row for row in filtered
                if str(row.get(selector, "")).casefold() in values
                or (field == "gene" and str(row.get("gene_b", "")).casefold() in values)
            ]
        if table == "interactions":
            # With five sources, factorial terms have orders one through five.
            orders = (2, "2") if name == "source-interaction-heatmap" else (3, 4, 5, "3", "4", "5")
            filtered = [row for row in filtered if row.get("order") in orders]
        if name == "observed-reconstructed" and table == "reconstruction":
            filtered = [row for row in filtered if row.get("independent") is True]
        result[table] = filtered
    return result


def _view(tables, filters, view=None):
    """Keep default figures legible while retaining all data in the analysis bundle."""
    context = filters["cell_type"] or filters["state"]
    for table, source in tables.items():
        if table == "composition":
            named_subtype = any(str(label).casefold() not in {"all", "overall"} for label in filters["state"])
            use_subtypes = view == "subtype" or named_subtype or not any(row.get("level") == "type" for row in source)
            levels = {"state", "subtype"} if use_subtypes else {"type"}
            source = [row for row in source if row.get("level") in levels]
        series = {}
        for row in source:
            series.setdefault(row["comparison"], []).append(row)
        if len(series) > 1 and table == "embedding":
            # Embeddings have separate axes.
            series = {next(iter(series)): next(iter(series.values()))}
        chosen = []
        for rows in series.values():
            if table in ("attribution", "gene_free") and not context:
                whole = [row for row in rows if row.get("cell_type") == "overall"]
                if whole:
                    rows = whole
            if table == "contextual_sources":
                rows = [row for row in rows if row.get("cell_type") != "overall"]
                if not filters["state"] and any(row.get("state") == "overall" for row in rows):
                    rows = [row for row in rows if row.get("state") == "overall"]
            if table in ("profiles", "responses") and not filters["source"]:
                mean = [row for row in rows if row.get("component") == "mean"]
                if mean:
                    rows = mean
            if table in ("profiles", "responses", "network", "correlations"):
                partitions = {}
                for row in rows:
                    key = (
                        row.get("cell_type"), row.get("state"),
                        row.get("module") if table in ("network", "correlations") else None,
                        row.get("gene") if table == "profiles" else None,
                        row.get("gene_b") if table == "profiles" else None,
                    )
                    partitions.setdefault(key, []).append(row)
                def salience(part):
                    if table == "profiles":
                        estimates = [r["estimate"] for r in part if isinstance(r.get("estimate"), (float, int))]
                        return max(estimates) - min(estimates) if estimates else 0
                    if table == "responses":
                        return sum(abs(r["response_a"] - r["response_b"]) for r in part
                                   if r.get("response_a") is not None and r.get("response_b") is not None)
                    return sum(abs(r.get("estimate") or 0) for r in part)
                limit = (3 if table == "profiles" else 1) if not all((filters["cell_type"], filters["state"], filters["gene"])) else len(partitions)
                if table == "profiles" and filters["gene"]:
                    limit = max(limit, len(filters["gene"]))
                ranked = sorted(partitions.values(), key=salience, reverse=True)
                rows = [row for part in ranked[:limit] for row in part]
            chosen.extend(rows)
        tables[table] = chosen
    return tables



def _plot_filters(cell_type, state, source, gene, module, comparison, *, subtype=(), mapping=()):
    filters = {key: [value] if isinstance(value, str) else list(value) for key, value in
               {"cell_type": cell_type, "state": state, "source": source, "gene": gene,
                "module": module, "comparison": comparison, "mapping": mapping}.items()}
    labels = [subtype] if isinstance(subtype, str) else subtype
    filters["state"] = list(dict.fromkeys([*filters["state"], *labels]))
    filters["source"] = ["state" if str(value).casefold() == "subtype" else value for value in filters["source"]]
    return filters



def _plot_variants(name, tables, filters, view, resolution):
    """Select the estimator represented by the data, including mixed result directories."""
    if name in _POPULATION_SPECS:
        return [(name, _POPULATION_SPECS[name])]
    default = (name, PLOTS[name])
    if name not in _POPULATION_NAMES:
        return [default]
    renderer = _POPULATION_NAMES[name]
    population = (renderer, _POPULATION_SPECS[renderer])
    if filters["mapping"] or resolution or view == "share":
        return [population]
    comparisons = {str(v).casefold() for v in filters["comparison"]}
    def present(table):
        return any(not comparisons or r["comparison"].casefold() in comparisons for r in tables.get(table, ()))
    if present(population[1].table):
        return [default, population] if present(default[1].table) else [population]
    if present("population_components") and not present(default[1].table):
        return [population]
    return [default]


def _select_population(tables, name, spec, filters, view, resolution):
    if resolution not in (None, "common", "fine"):
        raise VisualizationError("Choose common or fine population resolution.")
    locations = spec.table == "population_locations"
    allowed_views = (None, "type", "state", "subtype") if locations else (None, "share")
    if view not in allowed_views:
        raise VisualizationError(f"{name} supports " + ", ".join(str(v) for v in allowed_views if v) + " views.")
    if filters["gene"] or filters["module"]:
        raise VisualizationError("Population contributions use the full scored gene panel.")
    if not locations and (filters["state"] or filters["cell_type"]):
        raise VisualizationError("Use cell-type-source-heatmap to select cell types or aligned states.")
    if locations and resolution == "fine":
        raise VisualizationError("The saved cell-type and state contributions describe common-resolution mappings.")
    selected_filters = dict(filters)
    aliases = {"composition": "type", "state": "within_type", "mean": "molecular_location",
               "variability": "molecular_variability", "dependence": "molecular_dependence"}
    sources = {aliases.get(str(v).casefold(), str(v).casefold()) for v in filters["source"]}
    selected_filters["source"] = []
    specific_map = not locations and (filters["mapping"] or resolution)
    table = "population_mapping_components" if specific_map else spec.table
    raw = tables.get(table, [])
    if specific_map and not raw:
        # A saved per-figure data bundle contains the already selected table.
        raw = [r for r in tables.get(spec.table, ()) if "mapping" in r and "resolution" in r]
    rows = _filter({table: raw}, selected_filters, name)[table]
    if locations:
        if view == "type" and filters["state"]:
            raise VisualizationError("Choose the subtype view when filtering aligned subtypes.")
        use_states = (view in ("state", "subtype") or filters["state"] or
                      (view is None and rows and not any(r["level"] == "type" for r in rows)))
        rows = [r for r in rows if r["level"] == ("state" if use_states else "type")]
    if specific_map:
        rows = [{**r, "fit_comparison": r.get("fit_comparison", r["comparison"]),
                 "comparison": f'{r.get("fit_comparison", r["comparison"])} / {r["mapping"]} ({r["resolution"]})'}
                for r in rows if r["resolution"] == (resolution or "common")]
    if not locations and any("is_leaf" not in r for r in rows):
        # Older plotting bundles predate leaf metadata. Recover the hierarchy
        # before source filtering and only from components present in each fit.
        grouped = {}
        for r in rows:
            grouped.setdefault(r["comparison"], []).append(r)
        rows = []
        for group in grouped.values():
            parents = {r.get("parent") for r in group}
            leaves = {r["key"] for r in group if r["key"] != "total" and r["key"] not in parents}
            rows.extend({**r, "is_leaf": r["key"] in leaves, "leaf_count": len(leaves)} for r in group)
    if sources:
        rows = [r for r in rows if r["key"].casefold() in sources or r.get("parent") in sources
                or str(r.get("label", "")).casefold() in sources]
    if not rows:
        raise VisualizationError(f"No saved {table} rows match the requested population sources, mapping, or annotation level.")
    if view == "share" and all("share_low" not in r for r in rows):
        raise VisualizationError("This saved plotting table lacks percentage bounds. Use the original fit JSON.")
    absent = set(spec.columns) - set.intersection(*(set(r) for r in rows))
    if absent:
        raise VisualizationError(f"Saved {table} lacks {', '.join(sorted(absent))}.")
    if not locations:
        optional = dict.fromkeys(("estimate", "interval_low", "interval_high", "confidence", "interval_method"))
        rows = [{**optional, **r} for r in rows]
    return {spec.table: rows}


def _selected_tables(available, name, spec, filters, view=None, resolution=None):
    if name in _POPULATION_SPECS:
        return _select_population(available, name, spec, filters, view, resolution)
    if view == "state":
        raise VisualizationError("The state view is available for population source heatmaps. Use subtype for cell composition.")
    if resolution or filters.get("mapping") or view == "share":
        raise VisualizationError("Population mappings, resolutions and percentage views require a population fit.")
    all_tables = {key: available.get(key, []) for key in (spec.table, *spec.optional)}
    selected = _filter(all_tables, filters, name)
    if name == "top-discordance-genes":
        if not available.get("responses"):
            raise VisualizationError("The gene ranking requires paired within-subtype disease responses. "
                                     "Use a fit with a responses table or supply adjusted condition profiles.")
        components = {str(source).lower() for source in filters["source"]} or {"mean"}
        if len(components) != 1 or not components <= {"mean", "variability"}:
            raise VisualizationError("For the gene ranking choose one component, mean or variability.")
        selected["responses"] = [row for row in selected["responses"] if row.get("component") in components]
    else:
        selected = _view(selected, filters, view)
    if name == "correlation-response-heatmap" and any("species_a" not in r for r in selected["correlations"]):
        # Older correlation tables store "Difference"; their paired responses record the subtraction order.
        pairs = {}
        for row in available.get("responses", ()):
            if row.get("species_a") and row.get("species_b"):
                pairs.setdefault(row["comparison"], set()).add((row["species_a"], row["species_b"]))
        for i, row in enumerate(selected["correlations"]):
            order = pairs.get(row["comparison"], ())
            if "species_a" not in row and len(order) == 1:
                a, b = next(iter(order))
                selected["correlations"][i] = {**row, "species_a": a, "species_b": b}
    rows = selected[spec.table]
    if not rows:
        raise VisualizationError(f"No eligible saved rows in {spec.table} after filters.")
    columns = set().union(*(row.keys() for row in rows))
    absent = set(spec.columns) - columns
    if absent:
        raise VisualizationError(f"Saved {spec.table} lacks {', '.join(sorted(absent))}.")
    return selected


def _color_levels(bundle):
    color_tables = bundle["tables"]
    color_levels = {}
    for key in ("species", "condition", "cell_type", "state", "source", "module", "comparison",
                "status", "panel", "basis", "kind", "method"):
        orders = bundle.get("metadata", {}).get("label_orders", {})
        values = list(orders.get(key, ()))
        if key == "state":
            values = list(dict.fromkeys([*values, *orders.get("subtype", ())]))
        seen = set(values)
        for rows in color_tables.values():
            for row in rows:
                for name in (key, key + "_a", key + "_b"):
                    value = row.get(name)
                    if isinstance(value, str) and value and value not in seen:
                        values.append(value)
                        seen.add(value)
        color_levels[key] = values
    return color_levels


def _backend_name(backend, rscript):
    if backend is None:
        return "r" if rscript is not None else "python"
    if backend not in ("python", "r"):
        raise ValueError("backend must be 'python' or 'r'.")
    if backend == "python" and rscript is not None:
        raise ValueError("An explicit Rscript path requires the R backend.")
    return backend


def _render_request(payload, backend, rscript, timeout, *, calibration=False):
    env = None
    if backend == "r":
        executable = find_rscript(rscript)
        if executable is None:
            raise VisualizationError(f"Rscript unavailable at {rscript_command(rscript)}. Install R or supply --rscript.")
        script = "calibration.R" if calibration else "render.R"
        command = [executable, "--vanilla", str(Path(__file__).with_name("visualization") / script)]
    else:
        command = [sys.executable, "-m", "scdecode.plotting.render"]
        package_root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": os.pathsep.join(
            filter(None, (package_root, os.environ.get("PYTHONPATH"))))}
    with TemporaryDirectory(prefix="scdecode-plot-") as temp:
        request, response = Path(temp) / "request.json", Path(temp) / "response.json"
        _write_json(request, payload)
        try:
            execution = subprocess.run([*command, str(request), str(response)], capture_output=True,
                                       text=True, timeout=timeout, check=False, env=env)
        except subprocess.TimeoutExpired as error:
            raise VisualizationError(f"{backend} rendering exceeded {timeout} seconds.") from error
        if execution.returncode or not response.is_file():
            raise VisualizationError(execution.stderr.strip() or execution.stdout.strip() or f"{backend} rendering failed.")
        return _read_json(response)


def plot(
    results, *, plot_type=None, category=None, all_plots=False, output=None,
    formats=("pdf",), width=None, height=None, dpi=300, base_size=11,
    title=None, subtitle=None, caption=None, x_label=None, y_label=None,
    top_genes=20, view=None, statistic=None,
    palette=None, categorical_palette=None, diverging_palette=None, sequential_palette=None,
    cell_type=(), subtype=(), state=(), source=(), gene=(), module=(), comparison=(),
    mapping=(), resolution=None, backend=None, rscript=None, timeout=300,
):
    """Render saved analysis results with optional RColorBrewer color scales.

    Python is the default renderer. Select backend="r" for ggplot2. An
    explicit rscript also selects R when backend is omitted.
    Set palette to use one named palette throughout. categorical_palette,
    diverging_palette and sequential_palette override the colors for groups,
    signed values and nonnegative values, respectively.
    """
    backend = _backend_name(backend, rscript)
    if sum((plot_type is not None, category is not None, bool(all_plots))) != 1:
        raise ValueError("Specify exactly one plot_type, category, or all_plots=True.")
    if plot_type == SUBTYPE_EMBEDDING:
        plot_type = EMBEDDING_ID
    if plot_type is not None and plot_type not in PLOTS and plot_type not in _POPULATION_SPECS:
        raise ValueError(f"Unknown plot type {plot_type}.")
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown plot category {category}.")
    if plot_type == "cell-composition" and view == "state":
        raise ValueError("Choose the subtype view for cell composition.")
    if view and view not in PLOT_VIEWS:
        raise ValueError(f"Unknown plot view {view!r}. Choose from {', '.join(PLOT_VIEWS)}.")
    if isinstance(formats, str):
        formats = (formats,)
    formats = tuple(dict.fromkeys(formats))
    if not formats or set(formats) - {"pdf", "svg", "png"}:
        raise ValueError("Use one or more of pdf, svg, png.")
    if not 1 <= (width if width is not None else 7) <= 40 or not 1 <= (height if height is not None else 5) <= 40:
        raise ValueError("Width and height must be between 1 and 40 inches.")
    if not 40 <= dpi <= 2400 or not 5 <= base_size <= 40 or top_genes < 1 or timeout <= 0:
        raise ValueError("Invalid DPI, font size, top-gene limit, or timeout.")
    palette_options = {"palette": palette, "categorical_palette": categorical_palette,
                       "diverging_palette": diverging_palette, "sequential_palette": sequential_palette}
    for key, value in palette_options.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be an RColorBrewer palette name.")
    bundle = load_plot_data(results)
    choices = [plot_type] if plot_type is not None else [name for name, spec in PLOTS.items() if category is None or category == spec.category]
    root = Path(results)
    destination = Path(output) if output else (root if root.is_dir() else root.parent) / f"figures-{backend}"
    available = bundle["tables"]
    if plot_type is None:
        if not any(t.startswith("population_") for t in available):
            choices = [name for name in choices if name != "population-decomposition"]
        elif all(table.startswith("population_") for table in available):
            choices = [name for name in choices if name in _POPULATION_NAMES]
    filters = _plot_filters(cell_type, state, source, gene, module, comparison, subtype=subtype, mapping=mapping)
    jobs, skipped = [], {}
    variants = []
    for name in choices:
        resolved = _plot_variants(name, available, filters, view, resolution)
        variants.extend((renderer if len(resolved) > 1 else name, renderer, spec) for renderer, spec in resolved)
    for name, renderer, spec in variants:
        try:
            selected = _selected_tables(available, renderer, spec, filters, view, resolution)
        except VisualizationError as error:
            skipped[name] = str(error)
            continue
        directory = destination / spec.category
        default_size = _figure_size(renderer, spec, backend, selected)
        opts = {"title": title, "subtitle": subtitle, "caption": caption, "base_size": base_size,
                **palette_options,
                "x_label": x_label, "y_label": y_label,
                "top_genes": top_genes, "view": view, "resolution": resolution, "statistic": statistic, "dpi": dpi,
                "width": default_size[0] if width is None else width,
                "height": default_size[1] if height is None else height}
        jobs.append({"name": name, "renderer": renderer, "data": selected, "opts": opts, "category": spec.category,
                     "outputs": {fmt: str((directory / f"{name}.{fmt}").resolve()) for fmt in formats}})
    if plot_type is not None and not jobs:
        raise VisualizationError(skipped[plot_type])

    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.json"
    gallery = None
    rendered = {}
    if jobs:
        color_levels = _color_levels(bundle)
        report = _render_request({"jobs": jobs, "metadata": bundle["metadata"], "levels": color_levels,
                                  "skipped": skipped, "gallery": str((destination / "index.html").resolve())},
                                 backend, rscript, timeout)
        gallery = destination / "index.html"
        for job in jobs:
            name = job["name"]
            failures = report["failed"]
            if name in failures:
                skipped[name] = failures[name]
                continue
            paths = tuple(Path(job["outputs"][fmt]) for fmt in formats)
            directory = paths[0].parent
            _write_json(directory / f"{name}.data.json", {"schema_version": SCHEMA_VERSION,
                         "metadata": {**bundle["metadata"], "label_orders": color_levels}, "tables": job["data"]})
            _write_json(directory / f"{name}.plot.json", {"schema_version": SCHEMA_VERSION, "plot_type": name,
                        "settings": job["opts"], "renderer": job["renderer"], "filters": filters, "formats": formats,
                        "backend": backend, backend: report[backend],
                        "palette_names": report["palette_names"],
                        "palettes": report.get("plot_palettes", {}).get(name, report["palettes"]),
                        "warnings": report["warnings"].get(name, []) if isinstance(report["warnings"], dict) else [],
                        "plot_data": f"{name}.data.json"})
            rendered[name] = paths
    _write_json(manifest, {"schema_version": SCHEMA_VERSION, "backend": backend,
                "inputs": bundle["metadata"]["inputs"],
                "rendered": {name: list(map(str, paths)) for name, paths in rendered.items()}, "skipped": skipped})
    if plot_type is not None and not rendered:
        raise VisualizationError(skipped[plot_type])
    return RenderResult(rendered, skipped, manifest, gallery)
