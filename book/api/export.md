# Checkpoints and export

Save an HDF5 checkpoint to resume calculations in Python. Save a fit and
its plot-data JSON together when you need to regenerate figures. The
[Python notebook](../python.ipynb) demonstrates both formats.

## Save a calculation

Continue from `donors` and `comparison` in the [analysis example](analysis.md).
`scd.save_checkpoint(result, path)` creates missing parent directories,
replaces any existing file at that path and returns a `pathlib.Path`.

```python
scd.save_checkpoint(donors, "results/demo/donors.h5")
scd.save_checkpoint(comparison, "results/demo/comparison.h5")
```

| Checkpoint | What you can do after reloading |
| --- | --- |
| `DonorStateProfiles` | Inspect counts and donor metadata, change adjustment using recorded covariates, or fit a new metric. This file also stores discovery summaries when present. |
| `StepwiseDecomposition` | Inspect the fitted profiles, metric and reference results, evaluate new reference weights, or redraw a source plot. |

Keep the H5AD inputs and ortholog map for work that needs cell-level
measurements, such as changing state assignments or computing a new embedding.

## Resume in a new session

`scd.load_checkpoint(path)` restores the saved object. A comparison alone
suffices for the waterfall. To repeat the bootstrap, load the donor
checkpoint from the same analysis and keep the balanced reference in the grid.

```python
import scdecode as scd

comparison = scd.load_checkpoint("results/demo/comparison.h5")
fig = scd.pl.plot_source_contribution_waterfall(comparison)
donors = scd.load_checkpoint("results/demo/donors.h5")
uncertainty = scd.bootstrap_donor_uncertainty(donors, comparison)
print(uncertainty.status)
```

## Export a gallery

To start from scratch, run this command in the folder containing
`examples/demo/` in the [quick start](../quick-start.md) download or repository. It writes
`fit.json` with the estimates and `fit.plot-data.json` with the figure data.
Skip this step if the files are already available.

```bash
scdecode fit examples/demo/config.json --output results/demo/fit.json
```

`scdecode.viz.plot(results, ...)` accepts a plot-data file, a fit JSON
with its adjacent plot-data file, or a results directory. Choose exactly one
of `plot_type="source-waterfall"`, `category="decomposition"` or
`all_plots=True`. To list the available names, run `scdecode plot --list`.

```python
from scdecode.viz import plot

report = plot(
    "results/demo/fit.json",
    all_plots=True,
    formats=("svg", "png"),
    output="results/demo/gallery",
)
print(report.gallery)
for name, reason in report.skipped.items():
    print(name, reason)
```

The returned `RenderResult` maps plot names to output paths in `.rendered`
and explains omissions in `.skipped`. This command renders **12 of 15**
figure types on the demo. The CLI fit omits cell embedding coordinates, and
two validation plots need independent reporter measurements. To generate
the embedding from the original cells, see [plotting](plotting.md).

Open `.gallery` in a browser to inspect the figures. The `.manifest` path
points to a JSON record of the inputs and render results.

For each figure, the renderer writes a `.data.json` file with filtered
measurements and a `.plot.json` file with settings and backend versions.
Use a separate output directory for each gallery to preserve its index
and manifest.

:::{note} Before sharing results
Review donor metadata in checkpoints and donor IDs in the fit’s quality
control table. Check output paths in the manifest and labels in the figures
before publishing a gallery from your own data.
:::
