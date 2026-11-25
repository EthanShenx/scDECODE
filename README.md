# scDECODE

scDECODE estimates how the transcriptional response to disease differs between
two species. It standardizes disease–control responses on shared controls and
decomposes the contrast into cell-type composition, state occupancy, conditional
mean expression, marginal variability, and within-state coexpression.

The Python package accepts count-like AnnData matrices and an explicit one-to-one
ortholog registry. The biological unit is the donor or animal, plus any
independently processed pool whose constituent animals cannot be resolved.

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
