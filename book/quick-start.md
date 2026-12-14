# Quick start

Which species shows a larger change in the fraction of epithelial cells?
Use the [installed package](installation.md) and the included synthetic data
to answer this question before fitting a disease model.

## Load the example

Start Python in the repository root or in the extracted
{download}`demo folder <scdecode-demo.zip>`. Run the blocks on this page in the same session.

```python
import scdecode as scd

inputs = scd.prepare_cross_species_inputs("examples/demo/config.json")
print(inputs.qc.groupby(["species", "condition"])["retained_cells"].sum())
```

You should see **1,792 retained cells** in each of four groups.
Each group contains 16 donors. Condition `0` means control and `1` means disease.
The example already has matching cell-type and state annotations.

## Plot each donor

```python
states = scd.use_annotated_cell_states(inputs)
donors = scd.summarize_donor_state_profiles(inputs, states)
composition = scd.summarize_cell_type_composition(donors)
fig = scd.pl.plot_cell_type_composition(composition, view="donor")
fig.savefig("donor-composition.png", dpi=150, bbox_inches="tight")
```

Open `donor-composition.png`. Each bar represents a donor. Compare the
epithelial fraction in control and disease samples within each species.

![Donor bars show a lower epithelial fraction in diseased samples from Species A and a smaller change in Species B.](images/demo-composition.png)

## Check the difference

```python
epithelial = composition.query("view == 'group' and cell_type == 'Epithelial'")
print(epithelial[["species", "condition", "fraction"]])
```

| Species | Control | Disease | Change in percentage points |
| --- | ---: | ---: | ---: |
| A | 57.92% | 40.96% | −16.96 |
| B | 52.23% | 53.74% | +1.51 |

The epithelial fraction fell in **Species A** and rose slightly in Species B.
These fractions describe captured cells. Differences in cell recovery can
also change the mix you observe.

Keep `donors` in memory to [decompose the two responses](use-cases/decomposition.md).
The [Python notebook](python.ipynb) shows the full analysis with outputs.
