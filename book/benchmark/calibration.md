# Null calibration

If two species start from different control profiles but respond to disease
in the same way, how often does scDECODE report a difference? The calibration
experiment simulates two cases. In one, neither species responds to disease.
In the other, both respond by the same amount on each modeled scale. The true
cross-species discordance is zero in both cases.

## Read the two panels

Each point summarizes 500 simulated comparisons with 199 donor bootstrap
draws per comparison. An arm is one combination of species and condition.

![False-positive rates exceed 7% at eight donors per arm and reach 4.4% at twelve. Interval coverage rises from about 92% to about 95%.](../../docs/gallery/research/robustness/null-calibration.png)

On the **left**, compare the fraction of false positives with the 5% target.
At eight donors per arm, the test rejected 41 of 500 comparisons with no
response (8.2%) and 37 of 500 with equal responses (7.4%). At twelve donors
per arm, it rejected 22 of 500 in each case (4.4%).

On the **right**, check how often the 95% interval for squared discordance
included zero. At twelve donors the rates were 94.8% and 95.2%. The vertical
bars show uncertainty in the simulated rates across the 500 comparisons.

## Check donor support

The eight-donor results come from a simulation that evaluates the test below
its usual threshold. In a routine fit, the bootstrap returns
`insufficient_donors` if any contributing arm has fewer than twelve eligible
donors, including within supported molecular states. Check the donor counts
in each state even if the study as a whole is large.

These simulations used balanced independent arms, positive state proportions
and no covariates. Paired samples, covariate adjustment and states with zero
occupancy require separate calibration.

## Reproduce the experiment

Run from the repository root to write a new report alongside the
[published results](https://github.com/EthanShenx/scDECODE/blob/main/results/calibration/interior_monte_carlo.json).

```bash
python -m experiments.calibration --output results/tutorial/calibration.json
```

In the report, follow `results` → `12` → `equal_response`. The figure uses
`type_i_error` and `coverage`. The fields starting with `size_corrected_`
describe a separate sensitivity analysis.
