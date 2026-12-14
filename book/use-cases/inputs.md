# Bring your own data

You have an annotated count matrix for each species. Before replacing the
demo inputs, check that the same donor, cell state, and gene labels mean
what you intend them to mean. Start with the [notebook](../python.ipynb)
open at **Inputs and analysis settings**.

## Identify the biological units

Use one H5AD file per species and a stable identifier for every independent
donor or animal. Reuse that identifier across technical replicates and paired
conditions. If individual animals cannot be distinguished in a pooled sample,
count the independently processed pool once.

| Field in `.obs` | Expected values |
| --- | --- |
| `donor_id` | Stable identifier within a species |
| `condition` | Integer 0 for control, 1 for disease |
| `cell_type` | Comparable labels across species |
| `state` | Comparable subpopulations within each cell type when using annotations |
| `study` | Study identifier for adjustment. Set `study=None` in Python if inapplicable. |

Use `OBS_RENAME` and `CONDITION_CODES` in the notebook if your column names
or codes differ. For example, `{"healthy": 0, "lesional": 1}` maps two text
labels to the expected integers. Inspect the donor counts by arm before
interpreting a contrast. If all controls come from one study and all disease
samples from another, the study and condition effects cannot be separated.

## Match genes across species

Supply a tab-separated registry with one row per one-to-one ortholog.
Here are two rows from the demo.

| ortholog_id | Species A | Species B |
| --- | --- | --- |
| response_1 | a_response_1 | b_response_1 |
| reference_1 | a_reference_1 | b_reference_1 |

Set `SPECIES` to the two species column names in order. Each value in a
species column must match an exact `.var_names` entry in its H5AD file.
Keep all three columns unique. Use **ortholog IDs** in the analysis settings.

Choose separate genes for `molecular_genes` and `normalization_genes`. The
second list sets the scaling for each cell. A cell with zero total across
these genes drops out of the analysis. Check `excluded_zero_depth` in the
notebook's quality-control table.

## Check the files before fitting

Try this check on the demo and then update the paths and labels. For files
with renamed columns, use the notebook's mapping step first.

```python
from pathlib import Path
import anndata as ad
import pandas as pd

folder = Path("examples/demo")
registry = pd.read_csv(folder / "orthologs.tsv", sep="\t", dtype=str)
assert registry.notna().all().all()
assert all(registry[col].is_unique for col in registry)
for species, filename in [("Species A", "species-a.h5ad"),
                          ("Species B", "species-b.h5ad")]:
    data = ad.read_h5ad(folder / filename, backed="r")
    try:
        assert data.var_names.is_unique
        assert registry[species].isin(data.var_names).all()
        assert set(data.obs["condition"]) == {0, 1}
        print(species, data.obs.groupby("condition")["donor_id"].nunique())
    finally:
        data.file.close()
```

The demo prints 16 donors for each condition in both species. For your
analysis, set `H5AD`, `ORTHOLOGS` and `ANALYSIS` to your own files, gene
sets and state levels. Supply finite, nonnegative counts in `.X` or name a
count layer with `ANALYSIS["layer"]`. The [workflow guide](https://github.com/EthanShenx/scDECODE/blob/main/docs/workflow.md)
covers learned states and discovery donors.
