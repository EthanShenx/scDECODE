"""Fit the bundled example, render its figures, and optionally export the gallery."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


GALLERY_FIGURES = (
    ("overall", "disease-response-concordance"),
    ("decomposition", "source-waterfall"),
    ("attribution", "source-gene-heatmap"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/tutorial"))
    parser.add_argument("--gallery", type=Path, help="directory for the three curated SVGs")
    parser.add_argument("--rscript", help="override the Rscript executable used for plotting")
    args = parser.parse_args()
    config = Path(__file__).with_name("demo") / "config.json"
    fit_path = args.output / "fit.json"
    figure_dir = args.output / "figures"
    command = [sys.executable, "-m", "scdecode.cli"]
    subprocess.run([*command, "fit", str(config), "--output", str(fit_path)], check=True)
    plot_command = [
        *command, "plot", "--results", str(fit_path), "--all", "--output", str(figure_dir),
        "--format", "svg", "--format", "png", "--caption", "",
    ]
    if args.rscript:
        plot_command.extend(("--rscript", args.rscript))
    subprocess.run(plot_command, check=True)
    if args.gallery is not None:
        args.gallery.mkdir(parents=True, exist_ok=True)
        for category, plot in GALLERY_FIGURES:
            shutil.copyfile(figure_dir / category / f"{plot}.svg", args.gallery / f"{plot}.svg")


if __name__ == "__main__":
    main()
