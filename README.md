# scDECODE

scDECODE estimates how the transcriptional response to disease differs between
two species. It standardizes disease–control responses on shared controls and
decomposes the contrast into cell-type composition, state occupancy, conditional
mean expression, marginal variability, and within-state coexpression.

The Python package accepts count-like AnnData matrices and an explicit one-to-one
ortholog registry. The biological unit is the donor or animal, plus any
independently processed pool whose constituent animals cannot be resolved.

[View all output figures](#output-gallery)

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

## Output gallery

[Synthetic example](#synthetic-example) · [scSAID psoriasis cohort](#scsaid-psoriasis-cohort) · [Research and validation figures](#research-and-validation-figures)

### Synthetic example

In this simulation, disease changes the captured epithelial fraction and basal epithelial expression of `response_1` differently in the two species. The four panels trace those changes from the overall response to individual genes.

**Disease responses in Species A and Species B**

![Disease responses in Species A and Species B](docs/gallery/demo/disease-response-concordance.png)

**Contribution of each source to synthetic discordance**

![Contribution of each source to synthetic discordance](docs/gallery/demo/source-waterfall.png)

**Synthetic gene contributions by source**

![Synthetic gene contributions by source](docs/gallery/demo/source-gene-heatmap.png)

**Synthetic discordance across five shared control references**

![Synthetic discordance across five shared control references](docs/gallery/demo/reference-sensitivity.png)

### scSAID psoriasis cohort

The human comparison includes three donors per arm (lesional psoriasis and healthy skin). The mouse comparison includes two pools per arm (imiquimod and untreated sham skin). The small number of independent units limits these figures to descriptive estimates. [Cohort details](docs/research.md#psoriasis-feasibility-cohort)

#### Disease response and source contributions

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

#### Cells, states and biological replicates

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

#### Genes, panels and reference sensitivity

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

### Research and validation figures

The research report combines the atlas feasibility fit with state-emergence and held-out reporter simulations. Figures shared with the psoriasis cohort appear above. [Experiment designs and results](docs/research.md)

#### Calibration and feasibility

**False-positive rate and interval coverage by donor count**

![False-positive rate and interval coverage by donor count](docs/gallery/experiments/calibration.png)

**Held-out molecular energy and reporter error reduction for three panel designs**

![Held-out molecular energy and reporter error reduction for three panel designs](docs/gallery/experiments/gene_panel_tradeoff.png)

**Psoriasis source contributions and sensitivity to the human control weight**

![Psoriasis source contributions and sensitivity to the human control weight](docs/gallery/experiments/psoriasis_feasibility.png)

**Monte Carlo calibration under two null scenarios**

![Monte Carlo calibration under two null scenarios](docs/gallery/research/robustness/null-calibration.png)

**Overall discordance in the atlas feasibility analysis**

![Overall discordance in the atlas feasibility analysis](docs/gallery/research/overall/overall-discordance.png)

**Genes ranked by discordance in the atlas feasibility analysis**

![Genes ranked by discordance in the atlas feasibility analysis](docs/gallery/research/attribution/top-discordance-genes.png)

**Biological replicate support in the research report**

![Biological replicate support in the research report](docs/gallery/research/robustness/support-missingness.png)

#### State matching and gene-panel validation

**Cross-species state matching in the emergence simulation**

![Cross-species state matching in the emergence simulation](docs/gallery/research/landscape/state-matching-sankey.png)

**Disease-associated occupancy of emergent and unmatched simulated states**

![Disease-associated occupancy of emergent and unmatched simulated states](docs/gallery/research/landscape/emergent-state.png)

**Panel size and coverage in the atlas and reporter simulation**

![Panel size and coverage in the atlas and reporter simulation](docs/gallery/research/panels/panel-size-coverage.png)

**Gene selection across control references and donor resamples**

![Gene selection across control references and donor resamples](docs/gallery/research/panels/gene-selection-stability.png)

**Direct molecular coverage versus held-out reporter error reduction**

![Direct molecular coverage versus held-out reporter error reduction](docs/gallery/research/panels/attribution-reconstruction-pareto.png)

**Observed and predicted held-out reporter coordinates**

![Observed and predicted held-out reporter coordinates](docs/gallery/research/robustness/observed-reconstructed.png)
