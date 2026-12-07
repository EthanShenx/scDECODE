# Install and reproduce scDECODE

scDECODE uses Python 3.11 or later for estimation and default visualization.
System R enables the optional ggplot2 backend. Rust accelerates one numerical
transform. The wheel includes the estimator, CLI, and both renderers. The source distribution
also includes the environment locks, tutorial, and synthetic example.

## Install the Python package

From a clone, or from the unpacked source distribution, run these commands
using the Python interpreter you want to use for analysis.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
scdecode --version
scdecode doctor
```

To add the notebook tools, install `".[tutorial]"` in the same virtual
environment. To install from a wheel, pass the wheel path to `pip install`.
Keep a copy of the matching source release if you plan to use its example
datasets or environment locks.

## Use the locked Python environment

The lock records dependencies for the supported Python versions and
platforms. The development dependencies include the build and test tools.

```bash
python -m pip install uv==0.13.10
uv sync --locked
uv run --locked scdecode doctor
uv run --locked pytest -q
```

Include `--extra tutorial` when running `uv sync` or `uv run` for a session
that uses Jupyter. Use the same Python minor release and record the platform
when comparing results across machines.

## Set up the optional R renderer

Install system R 4.4.0 to match the lock. From the project root, restore the
recorded packages to your user library and verify that the CLI can load them.

```bash
Rscript --vanilla scripts/install-r-dependencies.R
scdecode doctor --require-r
```

For a dedicated library, set `R_LIBS_USER` before running both the installer
and scDECODE. The installer reads `dependencies/r/packages.lock` and
checks each CRAN source archive against its recorded checksum before
installing into the selected library. `SCDECODE_CRAN` selects the CRAN mirror
and `SCDECODE_R_SOURCE_CACHE` lets subsequent runs reuse verified archives.
Source builds on Linux and macOS need a C/C++ toolchain, `pkg-config`,
and development libraries for Fontconfig, FreeType, HarfBuzz, FriBidi,
PNG, TIFF, JPEG, WebP, and ICU. On macOS, use build libraries that match
the system R architecture. [Ubuntu CI setup](https://github.com/EthanShenx/scDECODE/blob/main/.github/workflows/ci.yml)

Select the R renderer with `scdecode plot --backend r`. It uses `Rscript` on
`PATH`. Set `SCDECODE_RSCRIPT` if you use a
different installation, or pass `--rscript /path/to/Rscript` to `doctor`
or `plot` for one command. The figure settings record package versions.
Use the same font and graphics libraries when comparing exported images.
[Figure options](visualization.md)

The native CAMO and singIST research comparators have a separate dependency
and licensing setup. [Comparator versions](research.md) | [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Enable optional Rust acceleration

From a source checkout or the unpacked source distribution, install Rust
via rustup and run the helper in the Python environment that contains
scDECODE.

```bash
python scripts/install-rust-accelerator.py
python -c "from scdecode import core; print(core._gft_to_correlation_rust is not None)"
```

The helper uses the crate's pinned toolchain and `Cargo.lock` to build
the shared library for the current platform. Set `FAST_ANYTHING_DISABLE=1`
before running Python to use the reference implementation. The release
wheel uses the Python implementation by default.

## Verify a distribution build

From the source tree, build both distributions and check their metadata.

```bash
uv sync --locked --no-install-project
uv build --no-build-isolation --python .venv/bin/python
.venv/bin/python -m twine check --strict dist/*
```

Install the resulting wheel in a fresh virtual environment outside the
source tree. Run `scdecode validate`, `scdecode fit`, and `scdecode plot`
on the [bundled synthetic example](../examples/README.md). The
[workflow guide](workflow.md) describes expected outputs and checks.
