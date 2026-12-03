"""Reproduce R figures from saved gallery data and supplemental calibration."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from scdecode import viz
from scdecode.cli import add_palette_arguments


SUPPLEMENT = "null-calibration"


def calibration_rows(record):
    """Adapt the stored Monte Carlo point estimates and intervals."""
    metrics = {
        "type_i_error": ("False-positive rate", 0.05),
        "coverage": ("Interval coverage", 0.95),
    }
    names = {"baseline_only": "No disease response", "equal_response": "Equal disease responses"}
    rows = []
    for size, by_scenario in record["results"].items():
        for scenario, measurements in by_scenario.items():
            for field, (metric, nominal) in metrics.items():
                measurement = measurements[field]
                lower, upper = measurement["mc95"]
                rows.append({
                    "comparison": "Interior Monte Carlo calibration",
                    "scenario": names.get(scenario, scenario),
                    "donors": int(size), "metric": metric, "nominal": nominal,
                    "estimate": measurement["estimate"], "lower": lower, "upper": upper,
                })
    return rows


def render_calibration(source, output, *, formats, rscript, dpi, base_size, width, height,
                       palette=None, categorical_palette=None, diverging_palette=None, sequential_palette=None):
    source = Path(source)
    record = json.loads(source.read_text(encoding="utf-8"))
    data = {"calibration": calibration_rows(record)}
    if not data["calibration"]:
        raise viz.VisualizationError(f"No calibration measurements saved in {source}.")
    executable = shutil.which(str(rscript))
    if executable is None:
        raise viz.VisualizationError(f"Rscript unavailable at {rscript}. Install system R or supply --rscript.")
    options = {"width": width, "height": height, "dpi": dpi, "base_size": base_size,
               "palette": palette, "categorical_palette": categorical_palette,
               "diverging_palette": diverging_palette, "sequential_palette": sequential_palette}
    metadata = {
        "input": str(source.resolve()), "scenario_scope": record.get("scenario_scope"),
        "runs_per_scenario_and_arm_size": record.get("runs_per_scenario_and_arm_size"),
        "bootstrap_draws": record.get("bootstrap_draws"), "seed": record.get("seed"),
    }
    output = Path(output) / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    destinations = {fmt: str((output / f"{SUPPLEMENT}.{fmt}").resolve()) for fmt in formats}
    backend = Path(viz.__file__).with_name("visualization") / "calibration.R"
    with TemporaryDirectory(prefix="scdecode-calibration-plot-") as directory:
        request = Path(directory) / "request.json"
        response = Path(directory) / "response.json"
        payload = {"settings": options, "rows": data["calibration"], "outputs": destinations}
        request.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        status = subprocess.run(
            [executable, "--vanilla", str(backend), str(request), str(response)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        if status.returncode or not response.is_file():
            raise viz.VisualizationError(status.stderr.strip() or status.stdout.strip() or "Calibration figure could not be rendered.")
        report = json.loads(response.read_text(encoding="utf-8"))
    viz.write_plot_bundle(output / f"{SUPPLEMENT}.data.json", data, metadata=metadata)
    settings = {
        "schema_version": viz.SCHEMA_VERSION, "plot_type": SUPPLEMENT, "settings": options,
        "plot_data": f"{SUPPLEMENT}.data.json", "formats": list(formats), **report,
    }
    (output / f"{SUPPLEMENT}.plot.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return tuple(Path(path) for path in destinations.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("pdf", "svg", "png"), action="append", dest="formats")
    parser.add_argument("--rscript", default=viz.SYSTEM_R)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--font-size", type=float, default=11, dest="base_size")
    add_palette_arguments(parser)
    parser.add_argument("--calibration-only", action="store_true", help="render only the supplemental Monte Carlo figure")
    args = parser.parse_args()
    if not 40 <= args.dpi <= 2400 or not 5 <= args.base_size <= 40:
        parser.error("DPI must be 40–2400 and font size must be 5–40.")
    formats = tuple(dict.fromkeys(args.formats or ("pdf", "svg", "png")))
    output = args.output or args.results / "figures-r"
    options = {"formats": formats, "rscript": args.rscript, "dpi": args.dpi, "base_size": args.base_size,
               "palette": args.palette, "categorical_palette": args.categorical_palette,
               "diverging_palette": args.diverging_palette, "sequential_palette": args.sequential_palette}
    try:
        if not args.calibration_only:
            gallery = viz.plot(args.results, all_plots=True, output=output, **options)
            print(f"Rendered {len(gallery.rendered)} core plot types. Manifest at {gallery.manifest}")
        source = args.results / "calibration" / "interior_monte_carlo.json"
        if source.is_file():
            output_paths = render_calibration(source, output, width=8.8, height=3.8, **options)
            print("Rendered supplemental calibration: " + ", ".join(str(path) for path in output_paths))
        elif args.calibration_only:
            raise viz.VisualizationError(f"Calibration result not found at {source}.")
    except (viz.VisualizationError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f"scdecode figures: {error}\n")


if __name__ == "__main__":
    main()
