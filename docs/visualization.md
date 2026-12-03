# Visualize saved scDECODE analyses

The visualization backend uses system R. The Python CLI and API prepare
plot-specific data, filters, and configuration. R handles styling, figure
composition, vector and raster export, and an HTML gallery. Rendering reads
saved estimates and does not fit or bootstrap the statistical model.

## Installation

The core estimator installs independently of R. On this workspace the default
executable is '/usr/local/bin/Rscript' (R 4.4.0). Use '--rscript' or the
'rscript' API argument to choose another system R installation.

```sh
/usr/local/bin/Rscript --vanilla -e 'install.packages(c("ggplot2", "jsonlite", "RColorBrewer", "svglite", "ragg"), repos = "https://cloud.r-project.org")'
```

For exact dependency reproduction, the gallery was tested with ggplot2 4.0.1,
jsonlite 2.0.0, RColorBrewer 1.1.3, svglite 2.2.1, and ragg 1.4.0.
The first three are required. 'svglite' is required for SVG. PNG uses 'ragg'
when present, and falls back to the system R PNG device. PDF uses Cairo when
available. Every rendered plot records the R version and installed package
versions in its configuration. Dependencies may be installed in an isolated R
library by setting 'R_LIBS_USER' before invoking the CLI.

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
```

## CLI and Python

```sh
scdecode plot --list
scdecode plot --results results --category decomposition --format pdf
scdecode plot --results results --all --format svg --format png --dpi 600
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

Figure text uses a single point size (11 by default), regular weight, and black lettering. Set `--font-size` to change the size throughout a figure. Categorical palettes
for up to five groups follow the colors below in order. Two-group plots
distinguish groups by shape, line type, labels, or position. Larger palettes
use RColorBrewer Paired or grouping. Gray marks unavailable data.

| Groups | Colors |
|---:|---|
| 1 | '#39A2CE' |
| 2 | '#39A2CE', '#39A2CE' |
| 3 | '#9EC9E2', '#E893B5', '#39A2CE' |
| 4 | '#9EC9E2', '#E893B5', '#39A2CE', '#D8197E' |
| 5 | '#9EC9E2', '#E893B5', '#39A2CE', '#D8197E', '#000000' |

The renderer writes subdirectories by category, with one '.data.json' file
and one '.plot.json' file per figure. The data file contains the submitted
rows after Python filtering. Presentation settings such as 'top_genes'
remain in the configuration. The 'manifest.json' and 'index.html' describe
the current invocation. For example, a rendered source waterfall can be
repeated directly from 'source-waterfall.data.json' with '--type source-waterfall'
and the recorded settings. Packaged R functions serve as the reusable
plotting script.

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
