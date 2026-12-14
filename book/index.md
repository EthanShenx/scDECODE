# Comparing disease responses across species

How closely does a mouse model reproduce the changes seen in human disease?
**scDECODE** compares single-cell expression in disease and control samples
within each species, then measures where the two responses differ.

:::{div}
:class: start-links

[Quick start](quick-start.md)
[Python notebook](python.ipynb)
{download}`Download demo (.zip) <scdecode-demo.zip>`
:::

![Two species' disease responses are compared at a shared control reference. Five branches show cell-type composition, state occupancy, mean expression, variability and dependence.](images/overview.svg)

## What can you learn from a comparison?

Suppose a gene appears less active in diseased tissue. The sample may contain
fewer cells of the type that expresses it, or the same cells may express less
of it. Both changes can happen together.

scDECODE separates five contributions to the difference between species.
Two describe **which cells were captured** and the states they occupy. Three
describe **expression within each state** — the average, the variation around
it, and how genes vary together.

## Start with the example

[Install scDECODE](installation.md) and follow the [quick start](quick-start.md)
to draw your first figure from 64 simulated donors. The
[notebook](python.ipynb) walks through each calculation. The
[command-line tutorial](command-line.md) fits the same data and exports a gallery.

For your own study, start with [two annotated count matrices](use-cases/inputs.md)
and a table matching genes across species. The [analysis API](api/analysis.md)
lists the functions you can run separately.

## How the comparison works

The independent unit is a donor, an animal, or a separately processed pool.
scDECODE summarizes its cells, estimates each species’ disease response, and
applies both responses to the same mix of control profiles. Their squared
distance is called **discordance**. The five signed contributions add up to
that distance.

[Work through the decomposition](use-cases/decomposition.md) or see how
[captured cell types shaped the psoriasis result](use-cases/psoriasis.md).
