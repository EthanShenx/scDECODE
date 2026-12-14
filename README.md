# scDECODE

scDECODE estimates how the transcriptional response to disease differs between
two species. It standardizes disease–control responses on shared controls and
decomposes the contrast into cell-type composition, state occupancy, mean
expression, marginal variability, and within-state dependence.

The Python package accepts count-like AnnData matrices and an explicit one-to-one
ortholog registry. The biological unit is the donor or animal, plus any
independently processed pool whose constituent animals cannot be resolved.

[Tutorial website](https://ethanshenx.github.io/scDECODE/) · [Quick start](https://ethanshenx.github.io/scDECODE/quick-start/) · [View the scSAID psoriasis case study](#scsaid-psoriasis-case-study)

## Run the analysis step by step

For an interactive analysis, start with donor summaries. This example produces
its first figure before any disease model or bootstrap runs.

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
composition = scd.summarize_cell_type_composition(donors)
figure = scd.pl.plot_cell_type_composition(composition, view="donor")
```

[Continue the stepwise analysis and resume from checkpoints](docs/workflow.md#run-the-calculations-in-python) · [Named plotting functions](docs/visualization.md#draw-a-single-figure-in-python)

## Reproduce the experiments

```sh
python -m pip install -e '.[research]'
python -m pytest -q
python -m experiments.calibration
python -m experiments.validation
python -m scdecode.cli simulate --scenario mixed --output results/example_fit.json
```

The full-map calibration simulation and cell-level validation use fixed seeds.
Results are under `results/`. The bench harmonizes native methods at the
donor-pseudobulk level and documents each comparison's estimand.

| Figure | Data |
|---|---|
| Null calibration | [Monte Carlo estimates and 95% Wilson intervals](results/calibration/interior_monte_carlo.json) |
| Attribution–reconstruction Pareto | [Frozen-panel validation and donor-bootstrap intervals](results/simulation/panel_validation.json) |
| Psoriasis reference sensitivity | Local atlas estimates in `results/psoriasis/atlas_feasibility.json` |

## Visualize saved results

```sh
scdecode plot --list
scdecode plot --results results/ --all --format pdf --format svg
scdecode plot --results results/ --type source-gene-heatmap --cell-type keratinocyte --top-genes 15
```

The default Python backend renders all 15 plot types and generates a browsable
report in `results/figures-python/index.html`. Select `--backend r` to render
the same saved results with ggplot2. [Visualization guide and optional R setup](docs/visualization.md)

Choose any RColorBrewer palette with `--palette`, for example
`scdecode plot --results results/simulation/state.plot-data.json --all --palette Set2`.
You can also choose separate palettes for categories, signed estimates and
unsigned magnitudes. [Palette options and defaults](docs/visualization.md#choose-a-color-palette)

## Analyze two AnnData objects

The notebook takes two annotated H5AD files and an ortholog TSV through
input checks, model fitting, and the built-in figure gallery. It includes a
runnable synthetic example and one settings cell for your own inputs.
[H5AD-to-figures notebook](tutorials/getting-started.ipynb)

```python
import pandas as pd
from anndata import read_h5ad
from scdecode.pipeline import run_anndata

human = read_h5ad("human.h5ad", backed="r")
mouse = read_h5ad("mouse.h5ad", backed="r")
orthologs = pd.read_csv("orthologs.tsv", sep="\t")
analysis = run_anndata(
    human,
    mouse,
    orthologs,
    molecular_genes=("KRT16", "KRT17", "STAT1", "ISG15"),
    normalization_genes=("RPL13A", "RPS18", "RPLP0"),
    modules=(("KRT16", "KRT17"), ("STAT1", "ISG15")),
    state_levels={"keratinocyte": ("basal", "differentiated")},
    covariates=("sex", "age"),
)
print(analysis.fit.primary.signed_contributions)
human.file.close()
mouse.file.close()
```

The registry columns are `ortholog_id`, `human`, and `mouse`. The two
species columns contain the exact input feature IDs. AnnData `.obs` contains
`donor_id`, integer `condition` (0 control, 1 disease), `study`,
`cell_type`, `state`, and declared covariates. Normalize or harmonize age
units within species before fitting. Choose capture-compatible study subsets
and maintain stable donor identifiers across repeated libraries.

For a held-out analysis pass declared `discovery_units` as
`(species, donor_id)` pairs. To learn a state dictionary, also pass
`learn_states=True` with a separate ortholog anchor panel. Both the discovery
metric and control references stay fixed during evaluation. The CLI accepts
the same options in a JSON `analysis` object along with `species`, a
`datasets` mapping, and the `orthologs` TSV path.

[Methods and limitations](docs/methods.md) · [Reproducibility and data](docs/research.md)

## scSAID psoriasis case study

How closely does the mouse skin response to imiquimod resemble the response in human lesional psoriasis? scDECODE compared lesional and healthy human skin (GSE162183, three donors per arm) with imiquimod-treated and sham mouse skin (GSE165021, two independent pools per arm). At the balanced control reference, differences in captured cell-type composition accounted for 4.687 of the 8.375 total squared discordance. The small number of independent units makes these estimates descriptive. [Cohort details](docs/research.md#psoriasis-feasibility-cohort)

The default Python backend rendered the 14 PNGs below from the same final fit. This cohort supports 13 of the 15 built-in plot types. The cell composition plot is shown twice, with one bar per group (`--view group`) and one per biological replicate (`--view donor`). The two reporter plots require independent held-out measurements that this cohort lacks.

### Disease response and source contributions

**Human and mouse disease-response concordance**

![Human and mouse disease-response concordance](docs/gallery/psoriasis/figures/overall/disease-response-concordance.png)

The upper-left IL1B point shows opposite myeloid responses relative to each species’ controls, with mean normalized expression falling in human lesions (−0.57) and rising in imiquimod-treated mice (+1.54).

**Baseline expression calibration by species**

![Baseline expression calibration by species](docs/gallery/psoriasis/figures/overall/baseline-calibration.png)

After both species are aligned to the same control baseline, S100A8 expression in differentiated-like keratinocytes still rises more in human lesions (+6.77) than in imiquimod-treated mice (+5.51).

**How the five sources add to psoriasis discordance**

![How the five sources add to psoriasis discordance](docs/gallery/psoriasis/figures/decomposition/source-waterfall.png)

The steps sum to 8.375 units of squared discordance, with differences in captured cell-type composition accounting for 4.687 units, or 56% of the total.

**Signed source estimates at the balanced reference**

![Signed source estimates at the balanced reference](docs/gallery/psoriasis/figures/decomposition/source-forest.png)

The points for variability (1.47) and mean expression (1.43) nearly coincide, while the dependence contribution is smaller (0.054) on the same scale.

**Source contributions by cell type and state**

![Source contributions by cell type and state](docs/gallery/psoriasis/figures/decomposition/cell-type-source-heatmap.png)

The keratinocyte row contributes 3.80 of the 4.69 units in the cell-type composition column, locating most of this difference in one captured lineage.

**Pairwise source interactions**

![Pairwise source interactions](docs/gallery/psoriasis/figures/decomposition/source-interaction-heatmap.png)

The interaction between cell-type composition and state occupancy reinforces the overall contrast (+0.41), while the interaction between composition and mean expression partly offsets it (−0.10).

**Higher-order source interactions**

![Higher-order source interactions](docs/gallery/psoriasis/figures/decomposition/source-higher-order-interactions.png)

The largest higher-order projection combines cell-type composition, state occupancy, and variability (+0.0037), much smaller than the +0.41 projection for composition and state occupancy alone.

### Cells, states and biological replicates

**Cell states in the human and mouse skin samples**

![Cell states in the human and mouse skin samples](docs/gallery/psoriasis/figures/landscape/cell-state-embedding.png)

Both species have cells labeled as basal-like and differentiated-like keratinocytes, while the hair-follicle label appears only among the captured mouse cells.

**Captured cell-type composition by species and condition**

![Captured cell-type composition by species and condition](docs/gallery/psoriasis/figures/landscape/cell-composition.png)

The mean captured keratinocyte fraction falls from 38.7% in sham skin to 11.3% after imiquimod in mice, compared with a smaller shift from 34.9% in healthy skin to 31.5% in human lesions.

**Captured cell-type composition by biological replicate**

![Captured cell-type composition by biological replicate](docs/gallery/psoriasis/replicate-composition/landscape/cell-composition.png)

Keratinocytes account for 13.0% to 49.8% of the captured cells across the three human lesion donors, showing how much individual samples vary around the group mean.

### Gene attribution and coexpression

**Psoriasis gene attribution by source**

![Psoriasis gene attribution by source](docs/gallery/psoriasis/figures/attribution/source-gene-heatmap.png)

Reading across the source columns shows that captured cell-type composition makes the largest contribution for S100A8 (0.54), while mean expression contributes most for LCN2 (0.53).

**Genes with the largest contributions to psoriasis discordance**

![Genes with the largest contributions to psoriasis discordance](docs/gallery/psoriasis/figures/attribution/top-discordance-genes.png)

Among the 38 orthologs, S100A8 (0.99), PDGFRA (0.77), and LCN2 (0.71) rank highest, with the left-hand color markers identifying cell-type composition as the largest source for the first two genes and mean expression for LCN2.

**Changes in within-state gene correlations**

![Changes in within-state gene correlations](docs/gallery/psoriasis/figures/attribution/correlation-response-heatmap.png)

In differentiated-like keratinocytes, the IL36G–LCN2 correlation rises by 0.34 in human lesions and falls by 0.03 in treated mice relative to controls, giving a human-minus-mouse difference of 0.37.

**Gene pairs contributing to dependence discordance**

![Gene pairs contributing to dependence discordance](docs/gallery/psoriasis/figures/attribution/dependency-network.png)

The thickest edge in fibroblast module 1 links KRT16 and KRT17, the pair with the largest difference in coexpression response shown in this network.
