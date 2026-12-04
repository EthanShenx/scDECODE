"""Command-line entry points for audited analysis and reproducible simulation."""

import argparse
from contextlib import ExitStack, contextmanager
from inspect import signature
import logging
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from .estimate import bootstrap, fit


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FitConfig:
    path: Path
    species: tuple[str, str]
    datasets: dict[str, Path]
    orthologs: Path
    analysis: dict
    comparison: str | None
    bootstrap_draws: int
    bootstrap_seed: int


def json_compatible(value):
    if is_dataclass(value):
        return json_compatible(asdict(value))
    if isinstance(value, dict):
        return {
            (" / ".join(map(str, key)) if isinstance(key, tuple) else str(key)): json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_compatible(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_record(fitted, inference=None, *, vectors=False):
    report = {}
    for weight, result in fitted.reference_results.items():
        signal = inference is not None and inference.p_value is not None and inference.p_value <= .05
        report[weight] = {
            "energy": result.energy,
            "signed_source_energy": result.signed_contributions,
            "signed_shares": result.signed_shares if signal and weight == .5 else None,
            "component_energies": result.component_energies,
            "pairwise_energy_interactions": result.interactions,
            "factorial_interaction_energies": {names: float(effect @ effect) for names, effect in result.factorial_interactions.items()},
            "projection_l1_changes": result.projection_changes,
        }
        if vectors:
            report[weight].update(delta=result.delta, source_vectors=result.source_vectors,
                                  factorial_interactions=result.factorial_interactions)
    return {
        "species_order": fitted.species, "transport": fitted.transport, "schema": fitted.schema,
        "design": {"covariates": fitted.covariates, "study": fitted.study, "min_donors_per_arm": fitted.min_donors,
                   "uses_frozen_controls": fitted.fixed_controls is not None},
        "support": fitted.support, "references": report, "inference": inference,
        "metric": {"coordinate_multipliers": fitted.metric.weights, "families": fitted.metric.families,
                   "gene_owners": fitted.metric.owners} if vectors else None,
    }


def _load_fit_config(path):
    from .pipeline import run_anndata

    path = path.resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path.name} at line {error.lineno}, column {error.colno}: {error.msg}") from error
    if not isinstance(raw, dict):
        raise ValueError("The fit configuration must be a JSON object.")
    required = {"species", "datasets", "orthologs", "analysis"}
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"Fit configuration is missing {', '.join(missing)}.")
    unknown = sorted(raw.keys() - required - {"comparison", "bootstrap_draws", "bootstrap_seed"})
    if unknown:
        raise ValueError(f"Unknown fit configuration fields: {', '.join(unknown)}.")
    species = raw["species"]
    if (not isinstance(species, list) or len(species) != 2
            or any(not isinstance(name, str) or not name.strip() or name == "ortholog_id" for name in species)
            or species[0] == species[1]):
        raise ValueError("'species' must be an array of two distinct species labels.")
    paths = raw["datasets"]
    if not isinstance(paths, dict) or set(paths) != set(species):
        raise ValueError("'datasets' must map each configured species to one H5AD file.")
    options = raw["analysis"]
    if not isinstance(options, dict):
        raise ValueError("'analysis' must be a JSON object.")
    try:
        signature(run_anndata).bind(None, None, None, species=species, **options)
    except TypeError as error:
        raise ValueError(f"Invalid 'analysis' options: {error}") from error
    for key in ("molecular_genes", "normalization_genes", "anchor_genes", "covariates"):
        if key not in options:
            continue
        values = options[key]
        if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"'analysis.{key}' must be an array of nonblank strings.")
        if key in ("molecular_genes", "normalization_genes") and not values:
            raise ValueError(f"'analysis.{key}' must contain at least one ortholog ID.")
    for key in ("fit_options", "state_options", "summary_options", "state_levels"):
        if options.get(key) is not None and not isinstance(options[key], dict):
            raise ValueError(f"'analysis.{key}' must be a JSON object.")
    if "min_donors" in options and (type(options["min_donors"]) is not int or options["min_donors"] < 2):
        raise ValueError("'analysis.min_donors' must be an integer of at least two.")
    if "learn_states" in options and type(options["learn_states"]) is not bool:
        raise ValueError("'analysis.learn_states' must be true or false.")
    comparison = raw.get("comparison")
    if comparison is not None and (not isinstance(comparison, str) or not comparison.strip()):
        raise ValueError("'comparison' must be a nonblank label.")
    draws = raw.get("bootstrap_draws", 199)
    if type(draws) is not int or draws < 1:
        raise ValueError("'bootstrap_draws' must be a positive integer. Use --no-bootstrap for point estimates.")
    seed = raw.get("bootstrap_seed", 42)
    if type(seed) is not int or seed < 0:
        raise ValueError("'bootstrap_seed' must be a nonnegative integer.")

    def input_path(value, key):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{key}' must be a file path.")
        target = (path.parent / Path(value).expanduser()).resolve()
        if not target.is_file():
            raise ValueError(f"Input '{key}' does not exist: {target}")
        return target

    return _FitConfig(
        path, tuple(species), {name: input_path(paths[name], f"datasets.{name}") for name in species},
        input_path(raw["orthologs"], "orthologs"), options, comparison, draws, seed,
    )


@contextmanager
def _fit_inputs(config):
    from anndata import read_h5ad
    import pandas as pd

    with ExitStack() as stack:
        datasets = []
        for name, path in config.datasets.items():
            LOGGER.info("Opening %s counts from %s", name, path)
            try:
                dataset = read_h5ad(path, backed="r")
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Could not read the {name} H5AD file {path}: {error}") from error
            stack.callback(dataset.file.close)
            datasets.append(dataset)
        try:
            orthologs = pd.read_csv(config.orthologs, sep="\t", dtype=str, keep_default_na=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not read the ortholog TSV {config.orthologs}: {error}") from error
        yield datasets, orthologs


def _fit(config_path, output, *, save_plot_data=True):
    from anndata import read_h5ad
    import pandas as pd
    from .pipeline import run_anndata

    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    species = tuple(config["species"])
    paths = [config_path.parent / config["datasets"][name] for name in species]
    ortho = config_path.parent / config["orthologs"]
    datasets = [read_h5ad(path, backed="r") for path in paths]
    options = config["analysis"]
    try:
        run = run_anndata(*datasets, pd.read_csv(ortho, sep="\t"), species=species, **options)
        uncertainty = bootstrap(
            run.summaries, run.fit, iterations=config.get("bootstrap_draws", 199),
            seed=config.get("bootstrap_seed", 42), covariates=options.get("covariates", ()),
            study=options.get("study", "study"), min_donors=options.get("min_donors", 3),
        )
        result = fit_record(run.fit, uncertainty, vectors=True)
        result["qc"] = run.qc.to_dict(orient="records")
        result["provenance"] = {
            "inputs": {path.name: file_digest(path) for path in [config_path, *paths, ortho]},
            "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "anndata", "scikit-learn")},
        }
        write_json(output, result)
        if save_plot_data:
            _save_fit_plot_data(output, run.fit, run.summaries, result, config.get("comparison"))
    finally:
        for dataset in datasets:
            dataset.file.close()


def _save_fit_plot_data(output, fitted, summaries, record, comparison=None):
    from .viz import write_plot_bundle
    from .viz_data import fitted_plot_tables

    name = comparison or " vs ".join(fitted.species)
    data = fitted_plot_tables(fitted, summaries, json_compatible(record), name)
    write_plot_bundle(output.with_suffix(".plot-data.json"), data, metadata={
        "comparisons": {name: {"species": list(fitted.species), "source": str(output)}},
        "label_orders": {"species": list(fitted.species), "condition": ["Control", "Disease"],
                         "cell_type": list(fitted.schema.types)},
    })


def _audit(metadata, manifest, output):
    import pandas as pd
    from .atlas import audit_cohorts

    audit = audit_cohorts(pd.read_csv(metadata), pd.read_csv(manifest))
    write_json(output, {"ready": audit.ready, "issues": audit.issues,
                         "donors": audit.donor_counts.to_dict(orient="records"),
                         "cohorts": audit.cohort_counts.to_dict(orient="records")})


def add_palette_arguments(parser):
    parser.add_argument("--palette", metavar="NAME",
                        help="RColorBrewer palette for all color scales (e.g. Set2, RdBu, or Blues)")
    for role, use, default in (("categorical", "groups", "Dark2"), ("diverging", "signed values", "RdBu"),
                               ("sequential", "nonnegative values", "Blues")):
        parser.add_argument(f"--{role}-palette", metavar="NAME",
                            help=f"override --palette for {use} (defaults to {default} when --palette is omitted)")


def main():
    from .simulate import null_benchmark, SCENARIOS, simulate_cells
    from .summaries import summarize

    parser = argparse.ArgumentParser(prog="scdecode", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    application = commands.add_parser("fit", help="fit two backed AnnData inputs")
    application.add_argument("config", type=Path)
    application.add_argument("--output", type=Path, required=True)
    application.add_argument("--no-plot-data", dest="save_plot_data", action="store_false",
                             help="omit the detailed plotting tables for this fit")
    audit = commands.add_parser("audit", help="audit a curated atlas cohort manifest")
    audit.add_argument("metadata", type=Path)
    audit.add_argument("manifest", type=Path)
    audit.add_argument("--output", type=Path, required=True)
    simulation = commands.add_parser("simulate", help="estimate discordance on simulated cells")
    simulation.add_argument("--scenario", choices=SCENARIOS, default="mixed")
    simulation.add_argument("--seed", type=int, default=42)
    simulation.add_argument("--donors", type=int, default=12)
    simulation.add_argument("--output", type=Path, required=True)
    calibration = commands.add_parser("null-benchmark", help="run the mean-only Monte Carlo calibration check")
    calibration.add_argument("--runs", type=int, default=500)
    calibration.add_argument("--output", type=Path, required=True)
    from .viz import CATEGORIES, PLOT_VIEWS, PLOTS, VisualizationError, plot

    graphics = commands.add_parser("plot", help="render saved results with Python or R")
    selection = graphics.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="list available figure types")
    selection.add_argument("--type", dest="plot_type", choices=PLOTS)
    selection.add_argument("--category", choices=CATEGORIES)
    selection.add_argument("--all", dest="all_plots", action="store_true")
    graphics.add_argument("--results", type=Path, help="saved result JSON or a results directory")
    graphics.add_argument("--output", type=Path, help="figure directory (default: figures-python or figures-r alongside the data)")
    graphics.add_argument("--format", dest="formats", action="append", choices=("pdf", "svg", "png"))
    for name in ("cell-type", "state", "source", "gene", "module", "comparison"):
        graphics.add_argument("--" + name, action="append", default=[])
    for name in ("title", "subtitle", "caption", "x-label", "y-label", "statistic"):
        graphics.add_argument("--" + name)
    graphics.add_argument("--view", choices=PLOT_VIEWS,
                          help="use type, group, or donor for cell composition, or all-sources for reporter reconstruction")
    graphics.add_argument("--width", type=float)
    graphics.add_argument("--height", type=float)
    graphics.add_argument("--dpi", type=int, default=300)
    graphics.add_argument("--font-size", dest="base_size", type=float, default=11)
    add_palette_arguments(graphics)
    graphics.add_argument("--top-genes", type=int, default=20)
    graphics.add_argument("--backend", choices=("python", "r"), help="plotting backend (default: python)")
    graphics.add_argument("--rscript", help="select the R renderer and use this Rscript executable")
    graphics.add_argument("--timeout", type=float, default=300, help="maximum rendering time in seconds (default: 300)")
    args = parser.parse_args()
    if args.command == "fit":
        _fit(args.config, args.output, save_plot_data=args.save_plot_data)
    elif args.command == "audit":
        _audit(args.metadata, args.manifest, args.output)
    elif args.command == "simulate":
        simulated = simulate_cells(args.scenario, seed=args.seed, donors=args.donors)
        summaries = summarize(simulated.matrix, simulated.obs, simulated.schema)
        fitted = fit(summaries, simulated.schema)
        recorded = {"scenario": args.scenario, "seed": args.seed, **fit_record(fitted, vectors=True)}
        write_json(args.output, recorded)
        _save_fit_plot_data(args.output, fitted, summaries, recorded, f"Simulation ({args.scenario})")
    elif args.command == "null-benchmark":
        write_json(args.output, null_benchmark(runs=args.runs))
    elif args.list:
        for name, specification in PLOTS.items():
            print(f"{specification.category:14s} {name}")
    else:
        options = vars(args).copy()
        options.pop("command")
        options.pop("list")
        options["formats"] = options["formats"] or ("pdf",)
        if options["results"] is None:
            graphics.error("--results is required for rendering")
        try:
            rendered = plot(**options)
        except (VisualizationError, ValueError) as error:
            graphics.exit(2, f"scdecode plot: {error}\n")
        for name, reason in rendered.skipped.items():
            print(f"Skipped {name}: {reason}")
        print(f"Rendered {len(rendered.rendered)} figure types. Manifest: {rendered.manifest}")
        if not rendered.rendered:
            graphics.exit(2)


if __name__ == "__main__":
    main()
