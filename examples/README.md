# Synthetic disease-response example

The bundled example contains 7,168 simulated cells from 64 independent
biological units. Each of the two simulated species has 16 control units and
16 disease units. The count matrices have eight deliberately named synthetic
features, four resolved subtypes across two cell types, and small unresolved
populations. In Species A, disease shifts captured epithelial composition
and raises the basal epithelial expression of `response_1`. Species B has a
weaker composition change and decreases that gene's basal expression.

| Input | Contents |
| --- | --- |
| [species-a.h5ad](demo/species-a.h5ad) | Sparse Species A counts and cell annotations |
| [species-b.h5ad](demo/species-b.h5ad) | Sparse Species B counts and cell annotations |
| [orthologs.tsv](demo/orthologs.tsv) | One-to-one feature map with two reference features |
| [population.json](demo/population.json) | Labelled Hellinger fit with a two-gene panel and private unassigned subtypes |
| [config.json](demo/config.json) | Five-source moment fit and bootstrap seed |

Run the population estimator on these files from the repository root.

```bash
scdecode validate examples/demo/population.json
scdecode fit examples/demo/population.json --output results/demo/population.json
scdecode plot --results results/demo/population.json --all --format png
```

Read the fitted H² amounts, percentages and donor intervals from the printed
table or `decomposition.rows` in the saved JSON. The table gives two abundance
contributions, followed by mean expression, within-gene variability and shape,
and gene–gene dependence. The `by_mapping` breakdown localizes discrepancy to
the contributing types and states.

The earlier moment-based example uses the explicit moment configuration and the default Python renderer.

```bash
scdecode validate examples/demo/config.json
python examples/run_demo.py --output results/tutorial
```

Open `results/tutorial/figures/index.html` for the available plots. The fit
and plotting data are in `results/tutorial/fit.json` and
`results/tutorial/fit.plot-data.json`. The integrated notebook uses the
same example and shows how to substitute your own H5AD inputs.
[H5AD-to-figures notebook](../tutorials/getting-started.ipynb)

Regenerate the three synthetic example figures using the bundled inputs.

```bash
python examples/run_demo.py --output results/tutorial --gallery examples/gallery
```

The curated SVGs show fitted response concordance, the source waterfall,
and source-by-gene attribution at the balanced reference. Each plot uses the serialized output of the fitted example.
Rebuild the synthetic inputs with `python examples/generate_demo.py`.
