# Visualize saved scDECODE analyses

The CLI and Python API render saved estimates with plotnine and Matplotlib
by default. All 15 built-in plot types also have a ggplot2 implementation.
Both backends use the same plotting data, filters, and display options and
export PDF, SVG, PNG, and a browsable HTML gallery.

## Installation

Installing the Python package also installs the default plotting dependencies.
Use `--backend r` on the CLI or `backend="r"` in Python to select ggplot2.
An explicit `--rscript` or Python `rscript` path also selects R when the
backend is omitted. The R backend locates `Rscript` on `PATH` or uses the path
in `SCDECODE_RSCRIPT`.

```sh
/usr/local/bin/Rscript --vanilla -e 'install.packages(c("ggplot2", "jsonlite", "RColorBrewer", "svglite", "ragg"), repos = "https://cloud.r-project.org")'
```

The R backend was tested with ggplot2 4.0.1,
jsonlite 2.0.0, RColorBrewer 1.1.3, svglite 2.2.1, and ragg 1.4.0.
The first three are required. `svglite` is required for SVG. PNG uses `ragg`
when present, and falls back to the system R PNG device. PDF uses Cairo when
available. Every rendered plot records its backend and package
versions in its configuration. Dependencies may be installed in an isolated R
library by setting `R_LIBS_USER` before invoking the CLI.

## Figure notes in R

The `scdecodePlots` help topics explain how to read each figure, including
symbols for panel membership and missing estimates. From the repository root,
install the bundled help pages once into a project-local R library.

```r
lib <- "results/plot-studio/R-library"
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
install.packages("scdecode/visualization/scdecodePlots", repos = NULL,
                 type = "source", lib = lib)
```

In R or RStudio, open a topic using the plotting function's name.

```r
help(sc_plot_source_gene_heatmap, package = "scdecodePlots",
     lib.loc = "results/plot-studio/R-library")
help(scdecode_palettes, package = "scdecodePlots",
     lib.loc = "results/plot-studio/R-library")
```

## CLI and Python

```sh
scdecode plot --list
scdecode plot --results results --category decomposition --format pdf
scdecode plot --results results --all --format svg --format png --dpi 600
scdecode plot --results results --type source-waterfall --backend r --format svg
scdecode plot --results results --type correlation-response-heatmap \
  --cell-type keratinocyte --state basal_like --module 'Module 2'
scdecode plot --results results --type cell-composition --view donor \
  --comparison 'Psoriasis atlas feasibility' --width 11 --font-size 12
scdecode plot --results results --type observed-reconstructed \
  --source mean --title 'Held-out reporter mean response'
```

Selectors are case-insensitive and repeatable. Multiple values for one selector
match any supplied value. Different selectors are intersected. Use '--source'
to filter source vectors and to select 'mean', 'variability', or 'dependence'
for molecular response profiles. Other options include '--output', '--height',
'--subtitle', '--caption', '--x-label', '--y-label', '--top-genes', '--view',
and '--statistic'. Dimensions are in inches. The DPI applies to raster export.
Repeat '--format' for a single analysis exported to multiple devices.

Cell composition shows captured cell-type fractions. Use `--view group` for
group means or `--view donor` for individual biological units.
Use '--statistic shares'
for the forest plot when signed shares were reported. Use `--type source-interaction-heatmap` for two-source terms and
`--type source-higher-order-interactions` for terms involving three to five
sources. Both use the same saved fit and keep signed projections, Shapley
cross terms, and unsigned squared norms on distinct scales. Use '--view all-sources' on reporter reconstruction
to show every saved source.

```python
from scdecode.viz import plot

report = plot(
    "results",
    plot_type="source-gene-heatmap",
    cell_type=("keratinocyte",),
    top_genes=15,
    formats=("pdf", "svg"),
)
print(report.rendered, report.skipped, report.gallery)
```

## Draw a single figure in Python

The `scdecode.pl` functions return a Matplotlib figure for inline display,
editing, or export. Each function also accepts a saved plot-data bundle or
a fit JSON with its adjacent bundle. Set `output=` to save an individual
PNG, SVG, or PDF. With `backend="r"`, supply an output filename and the
function returns the path to the saved ggplot2 figure.

```python
import scdecode as scd

fig = scd.pl.plot_source_contribution_waterfall("results/demo/fit.json")
scd.pl.plot_source_gene_heatmap(
    "results/demo/fit.json", cell_type="Epithelial", top_genes=5,
    output="results/demo/epithelial-genes.svg",
)
```

| Function in `scdecode.pl` | In-memory input |
|---|---|
| `plot_disease_response_concordance()` | Species disease responses |
| `plot_baseline_calibration()` | Transported responses for original and calibrated profiles. Pass `donors=donors` to include per-donor observations. |
| `plot_source_contribution_waterfall()` | Decomposition |
| `plot_source_contribution_forest()` | Decomposition and optional `uncertainty=` |
| `plot_cell_type_source_heatmap()` | Decomposition |
| `plot_pairwise_source_interaction_heatmap()` | Decomposition |
| `plot_higher_order_source_interactions()` | Decomposition |
| `plot_cell_state_embedding()` | Cell-state embedding coordinates |
| `plot_cell_type_composition()` | Composition table with group and donor views |
| `plot_source_gene_heatmap()` | Gene attribution or decomposition |
| `plot_top_discordance_genes()` | Gene attribution or decomposition |
| `plot_gene_dependence_network()` | Gene attribution or decomposition |
| `plot_correlation_response_heatmap()` | Species disease responses or fitted comparison |
| `plot_panel_coverage_reconstruction_tradeoff()` | Held-out reconstruction with direct panel coverage |
| `plot_observed_vs_reconstructed_reporters()` | Held-out reconstruction with observed and predicted coordinates |

The Monte Carlo benchmark also has a `plot_null_calibration()` function.
To export several figure types together and write a gallery, use the existing
`scdecode.viz.plot()` batch interface. [Stepwise calculation examples](workflow.md#run-the-calculations-in-python)

## Choose a color palette

Set `--palette` to any ColorBrewer palette name to use it throughout a figure
or gallery. For example, this renders the saved figures
using `Set2` for categories and unsigned values, and `BrBG` for signed values.

```sh
scdecode plot --results results --all --format png --palette Set2 --diverging-palette BrBG
```

| Scale | Default | CLI option | Python keyword |
|---|---|---|---|
| Categories such as species, cell types and sources | `Dark2` | `--categorical-palette` | `categorical_palette` |
| Signed values such as source contributions in a heatmap | `RdBu` (blue for negative, red for positive) | `--diverging-palette` | `diverging_palette` |
| Unsigned values such as squared interaction norms | `Blues` (light to dark) | `--sequential-palette` | `sequential_palette` |

A scale-specific choice overrides `--palette` for that scale. Both backends
accept all 35 qualitative, diverging and sequential Brewer palettes. For example,
in Python use `plot("results", all_plots=True, palette="Set2", diverging_palette="BrBG")`.
To browse swatches in R, run `RColorBrewer::display.brewer.all()`. To list
palette names and their native color counts, print `RColorBrewer::brewer.pal.info`.
For signed heatmaps, read the legend at zero and at both ends, especially
when choosing a sequential or qualitative palette.

Each figure’s `.plot.json` records the requested options in `settings` and
the three effective Brewer names in `palette_names`.

### Preview palettes in Plot Studio

Plot Studio opens the 14 psoriasis case figures for interactive editing. From
the repository root, use the saved plotting data from the final fit to produce
the group and donor views that the editor reads. If you have the prepared
cohort archive, generate the bundle first with the commented command below. [Psoriasis cohort and data preparation](research.md#psoriasis-feasibility-cohort)

```sh
case_dir=results/psoriasis/scsaid-analysis
bundle="$case_dir/fit.plot-data.json"
# python -m experiments.psoriasis --input data/psoriasis_subset.npz --output "$case_dir/fit.json" --plot-data "$bundle"
scdecode plot --results "$bundle" --all --view group --backend r --format png --output "$case_dir/figures"
scdecode plot --results "$bundle" --type cell-composition --view donor --backend r --subtitle '' --caption '' --format png --output "$case_dir/replicate-composition"
```

Install the optional R package with `install.packages("shiny")`, then run
`shiny::runApp("tools/plot-studio", host = "127.0.0.1", launch.browser = TRUE)`
in R from the repository root. Choose a palette to preview it on the figure,
or expand the scale controls to change one role. The export button downloads
an R script containing the edited function and palette settings. Run the
script from the same repository root to reproduce the preview.

## Saved data and reproducibility

The renderer accepts a 'plot-data.json' or '*.plot-data.json' file, a fit JSON
with its adjacent bundle, or a results directory. New 'fit' and 'simulate'
commands save an adjacent versioned bundle. For large analyses, 'fit
--no-plot-data' omits the detailed sidecar. New bundles use within-species
donor pseudonyms in plotted observations. Some earlier JSON files contain
aggregate values only. Their adapter renders available plots and identifies
missing measurements. For example, a reporter error ratio alone cannot produce
an observed-versus-reconstructed scatterplot.

The '1.0' bundle consists of 'schema_version', 'metadata', and 'tables'. Each
table is an array of tidy records. Every record requires a 'comparison' label.
Cell entries are JSON scalars, with 'null' for a missing value. Booleans retain
their type. 'metadata.comparisons' stores analysis identifiers, species,
provenance, and support limitations. 'metadata.label_orders' freezes category
order. Python writes bundles using 'scdecode.viz.write_plot_bundle()'.

| Category | Plot data tables and quantities |
|---|---|
| Overall | 'responses' contains paired adjusted disease changes and molecular units. 'profiles' contains original and transported arm summaries and optional donor observations. |
| Decomposition | 'sources' contains signed Shapley inner products, intervals and eligible shares. 'contextual_sources' partitions the same inner products by stored state coordinates. 'interactions' identifies the order, statistic, and participating sources. |
| Landscape | 'embedding' contains already-projected coordinates from one frozen embedding. 'composition' supplies cell-type fractions for biological replicates and group means. |
| Attribution | 'attribution' and 'gene_free' account for owned and structural coordinates separately. 'network' contains evaluated edges with source-specific signed contributions. 'correlations' stores ordered within-module changes and unsupported cells. |
| Panels | 'panel_pareto' contains panel sizes, retained molecular energy, held-out reporter error reduction, and Pareto flags. |
| Robustness | 'reconstruction' supplies independent reporter measurements and predictions for both the gene panel and the design-only baseline. |

Default views show whole-comparison attribution and a bounded selection of
gene or molecular contexts. Abundance panels use captured proportions and retain
the sample denominator. An embedding shows one comparison at a time, because
separately fitted PC axes are distinct. Source partitions distinguish unsupported
molecular estimates from zero-valued coordinates. The R help for each figure
explains its visual encodings, and the saved table records the measurements.

Figure text uses a single point size (11 by default), regular weight, and
black lettering. Set `--font-size` to change the size throughout a figure.
Python plots use full-height Matplotlib colorbars for continuous color
scales. On dense axes, tick marks can appear between the printed labels.
Shortened gene labels retain their full identifiers in the saved plot data.
Gray marks unavailable estimates. Both backends use the same five source
names on axes and in legends. Cell-type composition, State occupancy, Mean
expression, Marginal variability, and Within-state dependence retain their
full wording when wrapped to fit the figure.

The renderer writes subdirectories by category, with one '.data.json' file
and one '.plot.json' file per figure. The data file contains the submitted
rows after Python filtering. Presentation settings such as 'top_genes'
remain in the configuration. The 'manifest.json' and 'index.html' describe
the current invocation. The default output directory is `figures-python` for
Python and `figures-r` for R. To repeat a source waterfall, use
`source-waterfall.data.json` with `--type source-waterfall` and the recorded
settings.

## Recreate the example data

```sh
python -m experiments.psoriasis --plot-data results/psoriasis/atlas_feasibility.plot-data.json
python -m experiments.plot_bundles
python -m experiments.validation --repeats 8
python -m experiments.figures
```

The first three commands regenerate analysis data only when you intend to
rebuild the example results. Once the files exist, 'scdecode plot' and
'experiments.figures' work directly from the serialized results. The example
uses a descriptive psoriasis feasibility cohort, a simulated disease-emergent
state, and simulated independent reporter validation. The feasibility
estimates are limited by mouse pooling and the sampled biological units.
