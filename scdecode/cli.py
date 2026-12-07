"""Command-line entry points for audited analysis and reproducible simulation."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
import json
import logging
from pathlib import Path
import subprocess

import numpy as np

from . import __version__
from ._runtime import find_rscript, rscript_command
from .estimate import bootstrap, fit


LOGGER = logging.getLogger(__name__)
PYTHON_DEPENDENCIES = ("numpy", "scipy", "pandas", "anndata", "h5py", "scikit-learn", "threadpoolctl", "plotnine")
R_DEPENDENCIES = ("ggplot2", "jsonlite", "RColorBrewer", "svglite")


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
    method: str = "population"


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
    from .pipeline import run_moment_anndata
    from .population_inputs import run_population_anndata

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
    unknown = sorted(raw.keys() - required - {"method", "comparison", "bootstrap_draws", "bootstrap_seed"})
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
    method = raw.get("method", "population")
    if method not in ("population", "moment"):
        raise ValueError("Choose 'population' or 'moment' as the fit method.")
    entry = run_population_anndata if method == "population" else run_moment_anndata
    try:
        signature(entry).bind(None, None, None, species=species, **options)
    except TypeError as error:
        legacy_keys = set(signature(run_moment_anndata).parameters) - set(signature(run_population_anndata).parameters)
        hint = (" Set the top-level 'method' to 'moment' to reproduce a five-source fit."
                if method == "population" and legacy_keys.intersection(options) else "")
        raise ValueError(f"Invalid 'analysis' options: {error}.{hint}") from error
    for key in ("molecular_genes", "normalization_genes", "anchor_genes", "covariates"):
        if key not in options:
            continue
        values = options[key]
        if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"'analysis.{key}' must be an array of nonblank strings.")
        if key in ("molecular_genes", "normalization_genes") and not values:
            raise ValueError(f"'analysis.{key}' must contain at least one ortholog ID.")
    for key in ("fit_options", "state_options", "summary_options", "state_levels", "resolution_options"):
        if options.get(key) is not None and not isinstance(options[key], dict):
            raise ValueError(f"'analysis.{key}' must be a JSON object.")
    if "min_donors" in options and (type(options["min_donors"]) is not int or options["min_donors"] < 2):
        raise ValueError("'analysis.min_donors' must be an integer of at least two.")
    if "learn_states" in options and type(options["learn_states"]) is not bool:
        raise ValueError("'analysis.learn_states' must be true or false.")
    comparison = raw.get("comparison")
    if comparison is not None and (not isinstance(comparison, str) or not comparison.strip()):
        raise ValueError("'comparison' must be a nonblank label.")
    draws = raw.get("bootstrap_draws", 32 if method == "population" else 199)
    if type(draws) is not int or draws < 1:
        raise ValueError("'bootstrap_draws' must be a positive integer. Use --no-bootstrap to skip resampling.")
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
        input_path(raw["orthologs"], "orthologs"), options, comparison, draws, seed, method,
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


def _validate(config_path):
    from .pipeline import _analysis_obs, _matrix, _ortholog_columns, _unique_roles
    from .population_inputs import _occupancy_rows

    config = _load_fit_config(config_path)
    opts = config.analysis
    roles = _unique_roles((opts["molecular_genes"], opts["normalization_genes"], opts.get("anchor_genes", ())))
    fields = list(opts.get("covariates", ()))
    study = opts.get("study", "study" if config.method == "moment" else None)
    if study:
        fields.append(study)
    with _fit_inputs(config) as (datasets, orthologs):
        _ortholog_columns(orthologs, [dataset.var_names for dataset in datasets], roles, config.species)
        for name, dataset in zip(config.species, datasets, strict=True):
            _matrix(dataset, opts.get("layer"))
            selected = dataset
            if config.method == "population" and opts.get("occupancy_qc_column") is not None:
                selected = dataset[_occupancy_rows(dataset, opts["occupancy_qc_column"]), :]
            obs = _analysis_obs(selected, name, fields, opts.get("state_column", "state"), opts.get("learn_states", False))
            counts = obs.groupby("condition", observed=True)["donor_id"].nunique()
            if not {0, 1} <= set(counts.index):
                raise ValueError(f"{name} requires control and disease cells.")
            LOGGER.info("%s has %d cells, %d features, %d control donors, and %d disease donors",
                        name, selected.n_obs, selected.n_vars, counts.loc[0], counts.loc[1])
    print(f"Input structure is valid. Selected method is {config.method}.")


def _print_population_decomposition(result):
    def display(bounds, point=None, *, percent=False):
        if bounds is None:
            return "—"
        spec = ".1f" if percent else ".5g"
        if point is not None or bounds[0] == bounds[1]:
            return format(bounds[0] if point is None else point, spec)
        return f"[{bounds[0]:{spec}}, {bounds[1]:{spec}}]"

    def print_lines(lines):
        widths = [max(map(len, column)) for column in zip(*lines)]
        for line in lines:
            print("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())

    def table(heading, rows):
        print(heading)
        confidence = decomposition["confidence"]
        donor_bounds = confidence is not None and any(row.get("finite_sample_interval") is not None for row in rows)
        direct_bounds = confidence is not None and any(
            row.get("direct_interval") is not None and row["direct_interval"] != row.get("finite_sample_interval")
            for row in rows)
        header = ["Component", "Fitted H²", "Share of total (%)"]
        if donor_bounds:
            header.append(f"{confidence:.0%} finite-sample H²")
        if direct_bounds:
            header.append(f"{confidence:.0%} direct H²")
        lines = [header]
        indents = {None: "", "total": "  ", "occupancy": "    ", "molecular": "    "}
        for row in rows:
            if row.get("component_status") == "outside_measured_depth":
                continue
            cells = [indents[row["parent"]] + row["label"], display(row["fitted_bounds"], row["estimate"]),
                     display(row["percent_of_total_bounds"], row["percent_of_total"], percent=True)]
            if donor_bounds:
                cells.append(display(row.get("finite_sample_interval")))
            if direct_bounds:
                cells.append(display(row.get("direct_interval")))
            lines.append(cells)
        print_lines(lines)

    decomposition = result["decomposition"]
    table("Discrepancy decomposition at the declared common resolution", decomposition["rows"])
    responses = decomposition.get("cell_type_response", [])
    if responses:
        print("\nDonor-standardized share of captured cells by condition")
        header = ["Cell type", "Species", "Control (%)", "Disease (%)", "Change (pp)"]
        confidence = decomposition["confidence"]
        show_interval = confidence is not None and any(row["finite_sample_interval_pp"] is not None for row in responses)
        if show_interval:
            header.append(f"{confidence:.0%} donor interval (pp)")
        lines = [header]
        for row in responses:
            change = round(row["change_pp"], 2)
            cells = [row["cell_type"], row["species"], f"{row['control_percent']:.2f}",
                     f"{row['disease_percent']:.2f}", f"{change:+.2f}" if change else "0.00"]
            if show_interval:
                cells.append(display(row["finite_sample_interval_pp"], percent=True))
            lines.append(cells)
        print_lines(lines)
        print("Change is disease minus control in percentage points.")
        if show_interval:
            print("A donor interval extending below and above zero allows either direction.")
    for name, mapping in decomposition["by_mapping"].items():
        if mapping["shallow_model_status"] == "first_moment_relaxation":
            print(f"Mapping {name} uses a one-transcript constraint for shallow groups whose pair counts "
                  "admit no verified extension to the requested depth.")
        if mapping.get("fine_rows") and result["resolution_analysis"][name]["ambiguous_common_columns"]:
            table(f"\nDiscrepancy decomposition over finer assignments ({name})", mapping["fine_rows"])
            if mapping["fine_optimization_status"] == "no_verified_shallow_completion":
                print("The exact shallow-count constraints have no verified fine-resolution completion. "
                      "The occupancy rows remain estimable.")
            elif mapping["fine_optimization_status"] == "residual_gap_reported":
                print("The fine-resolution ranges enclose the extrema. The saved endpoint decompositions "
                      "give feasible allocations and their remaining numerical gaps.")
    if any(row["estimate"] is None for row in decomposition["rows"]) or result.get("resolution_analysis"):
        print("Each fitted range bounds one component. The contributions add to the total for each shared allocation.")


def _fit(config_path, output, *, save_plot_data=True, use_bootstrap=True, draws=None, seed=None):
    from .pipeline import run_moment_anndata
    from .population_inputs import run_population_anndata

    config = _load_fit_config(config_path)
    targets = [output.resolve()]
    if save_plot_data and config.method == "moment":
        targets.append(output.with_suffix(".plot-data.json").resolve())
    if set(targets) & {config.path, *config.datasets.values(), config.orthologs}:
        raise ValueError("Choose an output path separate from the configuration and input data.")
    with _fit_inputs(config) as (datasets, orthologs):
        LOGGER.info("Fitting the %s contrast for %s", config.method, " vs ".join(config.species))
        if config.method == "population":
            options = dict(config.analysis)
            options.setdefault("cell_draws", config.bootstrap_draws)
            options.setdefault("seed", config.bootstrap_seed)
            if not use_bootstrap:
                options["cell_draws"] = 0
            if draws is not None:
                options["cell_draws"] = draws
            if seed is not None:
                options["seed"] = seed
            result = run_population_anndata(*datasets, orthologs, species=config.species, **options)
            result["comparison"] = config.comparison or " vs ".join(config.species)
        else:
            run = run_moment_anndata(*datasets, orthologs, species=config.species, **config.analysis)
            uncertainty = None
            if use_bootstrap:
                requested_draws = config.bootstrap_draws if draws is None else draws
                LOGGER.info("Assessing inference support for %d bootstrap draws", requested_draws)
                uncertainty = bootstrap(
                    run.summaries, run.fit, iterations=requested_draws,
                    seed=config.bootstrap_seed if seed is None else seed,
                )
                LOGGER.info("Inference status is %s", uncertainty.status)
            result = fit_record(run.fit, uncertainty, vectors=True)
            result["method"] = "moment"
            result["qc"] = run.qc.to_dict(orient="records")
        LOGGER.info("Writing the analysis to %s", output)
        inputs = {"configuration": config.path, "orthologs": config.orthologs,
                  **{f"anndata:{species}": path for species, path in config.datasets.items()}}
        result["provenance"] = {
            "inputs": {role: {"filename": path.name, "sha256": file_digest(path)} for role, path in inputs.items()},
            "versions": {"scdecode": __version__, **{name: version(name) for name in PYTHON_DEPENDENCIES}},
        }
        write_json(output, result)
        if config.method == "population":
            _print_population_decomposition(result)
        if save_plot_data and config.method == "moment":
            _save_fit_plot_data(output, run.fit, run.summaries, result, config.comparison)


def _doctor(rscript=None, *, require_r=False):
    print(f"scDECODE {__version__}")
    for name in PYTHON_DEPENDENCIES:
        try:
            print(f"{name} {version(name)}")
        except PackageNotFoundError as error:
            raise ValueError(f"Python package {name} is missing. Reinstall scDECODE and its dependencies.") from error
    executable = find_rscript(rscript)
    if executable is None:
        message = f"Rscript unavailable at {rscript_command(rscript)}. Install R or supply --rscript."
        if require_r:
            raise ValueError(message)
        print(message)
        return
    names = ", ".join(json.dumps(name) for name in R_DEPENDENCIES)
    check = (
        f"packages <- c({names}); cat(R.version.string, '\\n'); "
        "for (p in packages) { "
        "if (requireNamespace(p, quietly = TRUE)) cat(p, as.character(packageVersion(p)), '\\n') "
        "else cat(paste0('MISSING ', p), '\\n') }"
    )
    try:
        probe = subprocess.run([executable, "--vanilla", "-e", check], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Could not check R at {executable}: {error}") from error
    if probe.returncode:
        raise ValueError(f"R at {executable} failed its dependency check: {probe.stderr.strip()}")
    print(f"Rscript {executable}")
    print(probe.stdout.strip())
    missing = [line.removeprefix("MISSING ") for line in probe.stdout.splitlines() if line.startswith("MISSING ")]
    if missing and require_r:
        raise ValueError(f"Install the missing R packages ({', '.join(missing)}) described in the visualization guide.")


def _save_fit_plot_data(output, fitted, summaries, record, comparison=None):
    from .viz import write_plot_bundle
    from .viz_data import fitted_plot_tables, schema_label_orders

    name = comparison or " vs ".join(fitted.species)
    data = fitted_plot_tables(fitted, summaries, json_compatible(record), name)
    write_plot_bundle(output.with_suffix(".plot-data.json"), data, metadata={
        "comparisons": {name: {"species": list(fitted.species), "source": output.name}},
        "label_orders": schema_label_orders(fitted.species, fitted.schema),
    })


def _audit(metadata, manifest, output):
    import pandas as pd
    from .atlas import audit_cohorts

    if output.resolve() in {metadata.resolve(), manifest.resolve()}:
        raise ValueError("Choose an output path separate from the input CSV files.")
    LOGGER.info("Checking metadata and cohort manifest")
    audit = audit_cohorts(pd.read_csv(metadata), pd.read_csv(manifest))
    write_json(output, {"ready": audit.ready, "issues": audit.issues,
                         "donors": audit.donor_counts.to_dict(orient="records"),
                         "cohorts": audit.cohort_counts.to_dict(orient="records")})
    LOGGER.info("Audit report written to %s", output)
    for issue in audit.issues:
        LOGGER.warning("%s", issue)
    return audit.ready


def _integer_at_least(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError("enter an integer") from error
        if value < minimum:
            raise argparse.ArgumentTypeError(f"enter an integer of at least {minimum}")
        return value
    return parse


def add_palette_arguments(parser):
    parser.add_argument("--palette", metavar="NAME",
                        help="RColorBrewer palette for all color scales (e.g. Set2, RdBu, or Blues)")
    for role, use, default in (("categorical", "groups", "Dark2"), ("diverging", "signed values", "RdBu"),
                               ("sequential", "nonnegative values", "Blues")):
        parser.add_argument(f"--{role}-palette", metavar="NAME",
                            help=f"override --palette for {use} (defaults to {default} when --palette is omitted)")


def _parser():
    from .simulate import SCENARIOS
    from .viz import CATEGORIES, PLOT_VIEWS, PLOTS, SUBTYPE_EMBEDDING, _POPULATION_SPECS

    parser = argparse.ArgumentParser(prog="scdecode", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO",
                        help="stderr log level (default: INFO)")
    commands = parser.add_subparsers(dest="command", required=True)
    application = commands.add_parser("fit", help="fit two backed AnnData inputs")
    application.add_argument("config", type=Path, help="JSON configuration with paths relative to this file")
    application.add_argument("--output", type=Path, default=Path("results/fit.json"),
                             help="analysis JSON (default: results/fit.json)")
    application.add_argument("--no-plot-data", dest="save_plot_data", action="store_false",
                             help="omit the detailed plotting tables for this fit")
    boot = application.add_mutually_exclusive_group()
    boot.add_argument("--no-bootstrap", dest="use_bootstrap", action="store_false",
                      help="skip donor bootstrap (moment fit) or cell resampling (population fit)")
    boot.add_argument("--bootstrap-draws", type=_integer_at_least(1),
                      help="override the configured resampling count (defaults: 32 cell draws for population, 199 donor draws for moment)")
    application.add_argument("--bootstrap-seed", type=_integer_at_least(0),
                             help="override the configured bootstrap seed (default: 42)")
    validation = commands.add_parser("validate", help="check fit configuration, H5AD metadata and ortholog mapping")
    validation.add_argument("config", type=Path, help="the same JSON configuration accepted by fit")
    doctor = commands.add_parser("doctor", help="check the Python installation and R plotting dependencies")
    doctor.add_argument("--rscript", help="Rscript executable (default: SCDECODE_RSCRIPT or PATH)")
    doctor.add_argument("--require-r", action="store_true", help="return an error if R or a plotting package is unavailable")
    audit = commands.add_parser("audit", help="audit a curated atlas cohort manifest")
    audit.add_argument("metadata", type=Path, help="cell metadata CSV")
    audit.add_argument("manifest", type=Path, help="library cohort manifest CSV")
    audit.add_argument("--output", type=Path, default=Path("results/audit.json"),
                       help="audit JSON (default: results/audit.json)")
    simulation = commands.add_parser("simulate", help="estimate discordance on simulated cells")
    simulation.add_argument("--method", choices=("population", "moment"), default="population",
                            help="estimator for the simulated cells (default: population)")
    simulation.add_argument("--scenario", choices=SCENARIOS, default="mixed")
    simulation.add_argument("--seed", type=_integer_at_least(0), default=42, help="random seed (default: 42)")
    simulation.add_argument("--donors", type=_integer_at_least(3), default=12,
                            help="independent biological units per species and condition (default: 12)")
    simulation.add_argument("--cells", type=_integer_at_least(10), default=220,
                            help="target cells per biological unit (default: 220)")
    simulation.add_argument("--output", type=Path, default=Path("results/simulation.json"),
                            help="simulation JSON (default: results/simulation.json)")
    calibration = commands.add_parser("null-benchmark", help="run the mean-only Monte Carlo calibration check")
    calibration.add_argument("--runs", type=_integer_at_least(2), default=500, help="replicates per scenario (default: 500)")
    calibration.add_argument("--draws", type=_integer_at_least(2), default=199, help="bootstrap draws per replicate (default: 199)")
    calibration.add_argument("--donors", type=_integer_at_least(2), default=12,
                             help="independent biological units per species and condition (default: 12)")
    calibration.add_argument("--seed", type=_integer_at_least(0), default=873)
    calibration.add_argument("--output", type=Path, default=Path("results/calibration.json"),
                             help="calibration JSON (default: results/calibration.json)")

    graphics = commands.add_parser("plot", help="render saved results with Python or R")
    selection = graphics.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="list available figure types")
    selection.add_argument("--type", dest="plot_type", choices=(*dict.fromkeys((*PLOTS, *_POPULATION_SPECS)), SUBTYPE_EMBEDDING))
    selection.add_argument("--category", choices=CATEGORIES)
    selection.add_argument("--all", dest="all_plots", action="store_true")
    graphics.add_argument("--results", type=Path, help="saved result JSON or a results directory")
    graphics.add_argument("--output", type=Path, help="figure directory (default: figures-python or figures-r alongside the data)")
    graphics.add_argument("--format", dest="formats", action="append", choices=("pdf", "svg", "png"))
    graphics.add_argument("--subtype", "--state", dest="subtype", action="append", default=[],
                          help="keep this subtype (repeat for multiple labels)")
    for name in ("cell-type", "source", "gene", "module", "comparison", "mapping"):
        graphics.add_argument("--" + name, action="append", default=[])
    for name in ("title", "subtitle", "caption", "x-label", "y-label", "statistic"):
        graphics.add_argument("--" + name)
    graphics.add_argument("--resolution", choices=("common", "fine"), help="select population bounds for this annotation resolution")
    graphics.add_argument("--view", choices=PLOT_VIEWS,
                          help="share for population contributions, type or subtype for population heatmaps, group or donor for composition, all-sources for reporters")
    graphics.add_argument("--width", type=float)
    graphics.add_argument("--height", type=float)
    graphics.add_argument("--dpi", type=int, default=300)
    graphics.add_argument("--font-size", dest="base_size", type=float, default=11)
    add_palette_arguments(graphics)
    graphics.add_argument("--top-genes", type=int, default=20)
    graphics.add_argument("--backend", choices=("python", "r"), help="plotting backend (default: python)")
    graphics.add_argument("--rscript", help="select the R renderer and use this Rscript executable")
    graphics.add_argument("--timeout", type=float, default=300, help="maximum rendering time in seconds (default: 300)")
    return parser


def _run(args):
    from .viz import EMBEDDING_ID, PLOTS, SUBTYPE_EMBEDDING, plot

    if args.command == "fit":
        _fit(args.config, args.output, save_plot_data=args.save_plot_data, use_bootstrap=args.use_bootstrap,
             draws=args.bootstrap_draws, seed=args.bootstrap_seed)
    elif args.command == "validate":
        _validate(args.config)
    elif args.command == "doctor":
        _doctor(args.rscript, require_r=args.require_r)
    elif args.command == "audit":
        if not _audit(args.metadata, args.manifest, args.output):
            raise ValueError(f"The cohort audit found design issues. See {args.output}.")
    elif args.command == "simulate":
        from .simulate import simulate_cells, fit_simulated_population
        from .summaries import summarize

        LOGGER.info("Simulating %s with %d donors per species and condition", args.scenario, args.donors)
        simulated = simulate_cells(args.scenario, seed=args.seed, donors=args.donors, cells=args.cells)
        recorded = {"scenario": args.scenario, "seed": args.seed, "donors_per_arm": args.donors,
                    "target_cells_per_donor": args.cells}
        if args.method == "population":
            recorded.update(fit_simulated_population(simulated, args.seed))
            recorded["measurement"] = "32 multinomial UMIs per cell from simulated log abundances and a constant reference"
        else:
            summaries = summarize(simulated.matrix, simulated.obs, simulated.schema)
            fitted = fit(summaries, simulated.schema)
            recorded.update(fit_record(fitted, vectors=True))
            _save_fit_plot_data(args.output, fitted, summaries, recorded, f"Simulation ({args.scenario})")
        write_json(args.output, recorded)
        if args.method == "population":
            _print_population_decomposition(recorded)
        LOGGER.info("Simulation results written to %s", args.output)
    elif args.command == "null-benchmark":
        from .simulate import null_benchmark

        LOGGER.info("Running %d Monte Carlo replicates per scenario", args.runs)
        write_json(args.output, null_benchmark(runs=args.runs, draws=args.draws, donors=args.donors, seed=args.seed))
        LOGGER.info("Calibration written to %s", args.output)
    elif args.list:
        for name, specification in PLOTS.items():
            print(f"{specification.category:14s} {SUBTYPE_EMBEDDING if name == EMBEDDING_ID else name}")
    else:
        options = vars(args).copy()
        for key in ("command", "list", "log_level"):
            options.pop(key)
        options["formats"] = options["formats"] or ("pdf",)
        if options["results"] is None:
            raise ValueError("--results is required for rendering.")
        LOGGER.info("Rendering saved results from %s", args.results)
        rendered = plot(**options)
        for name, reason in rendered.skipped.items():
            LOGGER.warning("Skipped %s. %s", name, reason)
        if not rendered.rendered:
            raise ValueError(f"No figures could be rendered. See {rendered.manifest}.")
        print(f"Rendered {len(rendered.rendered)} figure types. Manifest: {rendered.manifest}")


def main(argv=None):
    from .viz import VisualizationError

    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    try:
        _run(args)
    except (OSError, ValueError, TypeError, KeyError, VisualizationError) as error:
        LOGGER.debug("Command failed", exc_info=True)
        parser.exit(2, f"scdecode {args.command}: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"scdecode {args.command}: interrupted.\n")


if __name__ == "__main__":
    main()
