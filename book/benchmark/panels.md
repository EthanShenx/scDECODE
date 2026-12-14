# Gene panel validation

Which genes would you keep if you could measure only one or two? In this
synthetic example, one gene carries much of the disease-response difference.
A second gene predicts two other genes, called reporters. The best choice
depends on what you want the panel to measure.

## Read the trade-off

**Direct coverage** on the horizontal axis measures how much of the molecular
discordance the selected genes retain. A gene pair's correlation contributes
only when both genes are in the panel. Cell-type and state proportions have
no gene owner and stay outside this fraction.

**Reporter gain** on the vertical axis measures the reduction in prediction
error relative to a model that uses the study design alone. The experiment
measures panel genes and reporters in separate subsets of each donor's cells.
It uses independent donors for discovery, tuning and final testing.

![The proxy gene retains about 2% of molecular discordance and reduces reporter error by about 50%. Both genes together retain 87%, with a wide interval for prediction gain.](../../docs/gallery/research/panels/attribution-reconstruction-pareto.png)

| Panel on test donors | Direct coverage | Reporter gain | 95% interval for gain |
|---|---:|---:|---:|
| Direct gene | 84.4% | 0.4% | −21.8% to 15.1% |
| Correlated proxy | 2.1% | 50.1% | −16.0% to 84.6% |
| Both genes | 87.0% | 46.2% | −37.5% to 80.5% |

## Check the decision rule

The experiment requires at least 80% coverage on test donors and a lower
confidence limit above zero for reporter gain. The two-gene panel passes the
coverage threshold, but its interval includes zero. All three intervals allow
for worse predictions than the baseline. **No panel met both criteria.**

The experiment also repeated selection after resampling discovery donors,
keeping the tuning donors fixed. The two-gene panel qualified in 7 of 12
resamples. In the remaining five, no candidate qualified.

## Inspect the saved results

Run this example from the repository root to check the
[panel report](https://github.com/EthanShenx/scDECODE/blob/main/results/simulation/panel_validation.json).
The keys `faithful`, `reconstruction` and `joint` correspond to the three rows
above, in order.

```python
import json
from pathlib import Path

report = json.loads(Path("results/simulation/panel_validation.json").read_text())
for name, panel in report["fixed_panel_validation"].items():
    genes = [report["genes"][i] for i in panel["selected"]]
    print(name, genes, panel["joint_confirmation"])
```

To regenerate the report along with the cell simulations, run
`python -m experiments.validation --output results/tutorial/simulation`.
