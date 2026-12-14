# Command line

Run the example from the directory containing `examples/demo/` after
[installation](installation.md). This route produces a reusable fit, a set
of plotting tables, and a gallery you can open in a browser.

## Fit both species

```bash
scdecode fit examples/demo/config.json --output results/demo/fit.json
```

The [configuration](https://github.com/EthanShenx/scDECODE/blob/main/examples/demo/config.json)
points to two H5AD files and an ortholog table. It fixes the seed at 1729
and requests 99 donor bootstrap draws. Input paths resolve relative to
the configuration file.

## Read the balanced result

Run this small Python check from the same directory.

```python
import json
from pathlib import Path

fit = json.loads(Path("results/demo/fit.json").read_text())
balanced = fit["references"]["0.5"]
print(fit["species_order"])
print(round(balanced["energy"], 3))
print(balanced["signed_source_energy"])
print(fit["inference"]["status"])
```

The example should give **16.924** and bootstrap status `interior`.
The five values in `signed_source_energy` sum to that total before rounding.
If a study has limited support, read the status and the `support` section
before interpreting its intervals.

## Export the gallery

```bash
scdecode plot --results results/demo/fit.json --all --format svg
```

Open `results/demo/figures-python/index.html` in a browser. Start with the
source waterfall and then open the source-by-gene heatmap. Check
`manifest.json` for any skipped figures. The demo CLI fit renders 12 types.
Its plotting tables lack the cell embedding and the independent measurements
needed for the two reporter plots.

Keep `fit.plot-data.json` beside `fit.json`. To render just one figure in
a separate directory, reuse those plotting tables.

```bash
scdecode plot --results results/demo/fit.plot-data.json \
  --type source-waterfall --format pdf --output results/demo/waterfall
```

:::{note} Before sharing a fit
Quality-control records can include donor identifiers. Review the files
and follow the sharing rules for your study.
:::

See [Checkpoints and export](api/export.md) for saving intermediate calculations.
