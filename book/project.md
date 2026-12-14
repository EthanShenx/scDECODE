# Reproducibility and support

## Record your analysis

Keep the input checksums, ortholog registry version, gene roles, condition
coding, and state definitions with the fit. Record which donors were used
for discovery and estimation. Save the configuration and bootstrap seed,
along with the package revision and dependency versions.

From your scDECODE checkout you can capture the environment with

```bash
git rev-parse HEAD
python -m pip freeze > analysis-environment.txt
```

The [command-line fit](command-line.md) records input digests and versions
under `provenance`. The [checkpoint guide](api/export.md) explains which
files let you resume a calculation.

## Reproduce the benchmarks

The [research notes](https://github.com/EthanShenx/scDECODE/blob/main/docs/research.md)
describe the assumptions behind the comparisons. The benchmark chapters
include commands to regenerate the [calibration study](benchmark/calibration.md),
[recovery experiment](benchmark/validation.md), and [panel comparison](benchmark/panels.md).
For the full research environment and package tests, run

```bash
python -m pip install -e ".[research]" "pandas>=2.1,<3"
python -m pytest -q
```

## Report a problem

[Open a GitHub issue](https://github.com/EthanShenx/scDECODE/issues)
with the package version, the command you ran, and the error message.
If possible, reproduce the problem using the synthetic demo. Remove identifying
sample information before posting any output.

This tutorial uses the MyST book template from
[Single-cell best practices](https://github.com/theislab/single-cell-best-practices)
and follows the chapter organization of the
[DensiCell documentation](https://github.com/EthanShenx/densicell-docs).
