# Plotting

Each `scdecode.pl` function draws one figure. With the default Python backend
you get a Matplotlib `Figure` for display or editing. Set `output=` to also
save a PNG, PDF or SVG. For a gallery of several figures, use
[batch export](export.md).

## Plot a result in memory

Run this example from the folder containing `examples/demo/` in the
[quick start](../quick-start.md) download or repository. The composition
table gives each donor equal weight in its group mean.

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
composition = scd.summarize_cell_type_composition(donors)
fig = scd.pl.plot_cell_type_composition(
    composition, view="donor", output="results/demo/donors.svg"
)
```

Switch to `view="group"` to compare average fractions. The fractions describe
the cells captured by the experiment. Inspect the donor view before concluding
that a group difference is consistent across samples.

## Choose a figure

Use the names below after `scd.pl.`. The input names follow the
[analysis examples](analysis.md). For a saved analysis, pass the plot-data
JSON path in place of the first argument when it contains the required table.

### Cells and species

| Function | Input and interpretation |
| --- | --- |
| `plot_cell_type_composition` | Pass `composition` to compare captured fractions. |
| `plot_cell_state_embedding` | Pass `scd.compute_cell_state_embedding(states)` for cell coordinates on donor-balanced control PCA axes. |
| `plot_disease_response_concordance` | Pass `responses` to compare adjusted changes across species. |
| `plot_baseline_calibration` | Pass `transported` to see original and calibrated profiles. Add `donors=donors` for individual observations. |

### Sources of discordance

| Function | What to read from `comparison` |
| --- | --- |
| `plot_source_contribution_waterfall` | Follow the signed contributions as they accumulate to total squared discordance. |
| `plot_source_contribution_forest` | Compare signed estimates. Add `uncertainty=uncertainty` for available balanced-reference intervals. |
| `plot_cell_type_source_heatmap` | Locate the cell types and states that contribute to each source. |
| `plot_pairwise_source_interaction_heatmap` | Compare interactions between pairs of sources. |
| `plot_higher_order_source_interactions` | Inspect interactions involving three to five sources. |

### Genes and dependence

The first three plots accept `comparison` directly. To highlight a panel,
prepare an attribution object with its ortholog IDs.

```python
# Continue from the comparison in the Analysis chapter.
attribution = scd.attribute_discordance_to_genes(
    comparison, panel_genes=("response_1", "response_2")
)
fig = scd.pl.plot_source_gene_heatmap(
    attribution, cell_type="Epithelial", top_genes=5
)
```

| Function | Input and interpretation |
| --- | --- |
| `plot_source_gene_heatmap` | Read across a gene’s row in `attribution` to compare signed source estimates. |
| `plot_top_discordance_genes` | Rank genes by their contribution to discordance in `attribution`. |
| `plot_gene_dependence_network` | Follow the gene pairs in `attribution` that contribute to within-state dependence. |
| `plot_correlation_response_heatmap` | Pass `responses` or `comparison` to compare changes in correlations within a module. |

### Independent validation

`plot_observed_vs_reconstructed_reporters(evaluation)` requires observations
and predictions from `scd.evaluate_heldout_reporter_reconstruction`. Pass
matching `direct_coverage=` results during evaluation to also use
`plot_panel_coverage_reconstruction_tradeoff(evaluation)`. The demo fit
alone lacks these independent reporter measurements.

For the separate simulation benchmark, run this from the repository root with
the [calibration results](../benchmark/calibration.md) available locally.

```python
fig = scd.pl.plot_null_calibration(
    "results/calibration/interior_monte_carlo.json"
)
```

## Control the output

- Filter compatible plots with `cell_type`, `state`, `source`, `gene`,
  `module` or `comparison`. Use a tuple for multiple values of one filter.
- Set `width` and `height` in inches, `base_size` in points and `dpi` for
  raster output. The defaults are 11 points and 300 dpi.
- Use `categorical_palette` for groups, `diverging_palette` for signed
  estimates and `sequential_palette` for magnitudes. The default ColorBrewer
  palettes are `Dark2`, `RdBu` and `Blues`, respectively.
- The optional `backend="r"` uses ggplot2, requires `output=` and returns
  the saved file’s `Path`. See the [R setup guide](https://github.com/EthanShenx/scDECODE/blob/main/docs/visualization.md#installation).
