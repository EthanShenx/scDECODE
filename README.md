# scDECODE

scDECODE estimates how the transcriptional response to disease differs between
two species. It standardizes disease–control responses on shared controls and
decomposes the contrast into cell-type composition, state occupancy, conditional
mean expression, marginal variability, and within-state coexpression.

The Python package accepts count-like AnnData matrices and an explicit one-to-one
ortholog registry. The biological unit is the donor or animal, plus any
independently processed pool whose constituent animals cannot be resolved.

[View the scSAID psoriasis case study](#scsaid-psoriasis-case-study)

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

The R backend renders 23 plot types and generates a browsable report. The
[visualization guide](docs/visualization.md) documents the CLI, Python API,
R dependencies, and plotting data contract. The rendered report is available
locally at `results/figures-r/index.html`.

## Analyze two AnnData objects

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

All 23 PNGs below come from the same final fit. The built-in `scdecode plot --all` command rendered 21 plot types. Two additional views of cell composition show individual replicates and state proportions within each cell type. The two reporter-reconstruction plots in the catalog require held-out reporter measurements, which were unavailable for this cohort.

### Disease response and source contributions

**Human and mouse disease-response concordance**

![Human and mouse disease-response concordance](docs/gallery/psoriasis/figures/overall/disease-response-concordance.png)

**Overall psoriasis discordance at the balanced reference**

![Overall psoriasis discordance at the balanced reference](docs/gallery/psoriasis/figures/overall/overall-discordance.png)

**Baseline expression calibration by species**

![Baseline expression calibration by species](docs/gallery/psoriasis/figures/overall/baseline-calibration.png)

**How the five sources add to psoriasis discordance**

![How the five sources add to psoriasis discordance](docs/gallery/psoriasis/figures/decomposition/source-waterfall.png)

**Signed source estimates at the balanced reference**

![Signed source estimates at the balanced reference](docs/gallery/psoriasis/figures/decomposition/source-forest.png)

**Source contributions by cell type and state**

![Source contributions by cell type and state](docs/gallery/psoriasis/figures/decomposition/cell-type-source-heatmap.png)

**Pairwise and higher-order source interactions**

![Pairwise and higher-order source interactions](docs/gallery/psoriasis/figures/decomposition/source-interaction-heatmap.png)

### Cells, states and biological replicates

**Cell states in the human and mouse skin samples**

![Cell states in the human and mouse skin samples](docs/gallery/psoriasis/figures/landscape/cell-state-embedding.png)

**Captured cell-type composition by species and condition**

![Captured cell-type composition by species and condition](docs/gallery/psoriasis/figures/landscape/cell-composition.png)

**Captured cell-type composition by biological replicate**

![Captured cell-type composition by biological replicate](docs/gallery/psoriasis/replicate-composition/landscape/cell-composition.png)

**State proportions within each captured cell type**

![State proportions within each captured cell type](docs/gallery/psoriasis/within-type-composition/landscape/cell-composition.png)

**Prespecified state labels shared across species**

![Prespecified state labels shared across species](docs/gallery/psoriasis/figures/landscape/state-matching-sankey.png)

**Bounds on unresolved state occupancy**

![Bounds on unresolved state occupancy](docs/gallery/psoriasis/figures/landscape/emergent-state.png)

**Biological replicate support by cell type and state**

![Biological replicate support by cell type and state](docs/gallery/psoriasis/figures/robustness/support-missingness.png)

### Genes, panels and reference sensitivity

**Psoriasis gene attribution by source**

![Psoriasis gene attribution by source](docs/gallery/psoriasis/figures/attribution/source-gene-heatmap.png)

**Genes with the largest contributions to psoriasis discordance**

![Genes with the largest contributions to psoriasis discordance](docs/gallery/psoriasis/figures/attribution/top-discordance-genes.png)

**Gene expression profiles across biological replicates**

![Gene expression profiles across biological replicates](docs/gallery/psoriasis/figures/attribution/gene-response-profile.png)

**Changes in within-state gene correlations**

![Changes in within-state gene correlations](docs/gallery/psoriasis/figures/attribution/correlation-response-heatmap.png)

**Gene pairs contributing to dependence discordance**

![Gene pairs contributing to dependence discordance](docs/gallery/psoriasis/figures/attribution/dependency-network.png)

**Psoriasis discordance covered as panel size increases**

![Psoriasis discordance covered as panel size increases](docs/gallery/psoriasis/figures/panels/panel-size-coverage.png)

**Genes shared across source-specific and global panels**

![Genes shared across source-specific and global panels](docs/gallery/psoriasis/figures/panels/source-panel-upset.png)

**Gene selection across shared control references**

![Gene selection across shared control references](docs/gallery/psoriasis/figures/panels/gene-selection-stability.png)

**Psoriasis discordance across shared control references**

![Psoriasis discordance across shared control references](docs/gallery/psoriasis/figures/robustness/reference-sensitivity.png)
