# Source recovery

Can scDECODE identify the source of a difference when we know exactly what
changed? In the `state` simulation, disease increases the fraction of activated
epithelial cells within the epithelial population in species A and decreases it
in species B. The simulation holds the molecular profiles of both states fixed.

## Compare the sign and the rank

Run this example from the repository root to inspect the eight saved runs
with 18 donors per arm and a target of 280 cells per donor.

```python
import json
from pathlib import Path

path = Path("results/simulation/cell_scenarios.json")
runs = json.loads(path.read_text())["state"]["runs"]
print(sum(row["sign_agreement"]["state"] == 1 for row in runs))
print(sum(row["active_source_recovered"] for row in runs))
```

The first line prints **8**. In every run, the estimated state contribution
had the same sign as the contribution calculated from the simulation's true
parameters. The second prints **0**. State occupancy never had the largest
component energy, the squared length of a source's contribution vector.

Sampling noise can make a squared length positive even when the underlying
effect is zero. Here, estimates of variability and dependence were noisy
enough to outrank the source that actually changed.

## Vary donors and cell depth

The [sampling experiment](https://github.com/EthanShenx/scDECODE/blob/main/results/simulation/state_power.json)
reuses the same eight seeds at four combinations of depth and sample size.
The simulator varies the cell count around each target.

| Donors per arm | Target cells per donor | Runs with state ranked first |
|---:|---:|---:|
| 18 | 280 | 0 of 8 |
| 18 | 1,120 | 6 of 8 |
| 36 | 280 | 4 of 8 |
| 36 | 1,120 | 8 of 8 |

At 18 donors per arm, increasing cell depth reduced the median dependence
energy from 0.0367 to 0.0157. The state energy stayed near 0.02. That change
helps explain why the ranking improved. Treat these eight runs as an
illustration of ranking uncertainty. They cannot establish a sample size
requirement for another dataset.

## Repeat the comparison

The command reads the seeds in the
[cell simulations](https://github.com/EthanShenx/scDECODE/blob/main/results/simulation/cell_scenarios.json)
and saves new ranks and median energies.

```bash
python -m experiments.state_power --output results/tutorial/state_power.json
```

Compare `state_top_rank` with `median_component_energy` for each setting.
The rank counts individual runs, so ranking the medians alone can give
a different impression.
