# Installation

The examples use **Python 3.11 or newer** and Git. Python 3.12 with pandas 2.3
is a tested combination. The default plotting backend runs in Python.

## Install from GitHub

Clone the repository to get the package, the notebook, and the example data
together. Run the remaining commands from the `scDECODE` directory.

```bash
git clone https://github.com/EthanShenx/scDECODE.git
cd scDECODE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . "pandas>=2.1,<3"
```

On Windows, create the environment with `py -m venv .venv` and activate it
in PowerShell with `.\.venv\Scripts\Activate.ps1`. The same pip command works
after activation.

## Check the installation

```bash
python -c "import scdecode as scd; print(scd.__version__)"
scdecode plot --list
```

The first command prints the package version. The second lists the available
plot types. If the shell cannot find `scdecode`, activate the environment again
or run `python -m scdecode.cli plot --list`.

## Open the notebook

```bash
python -m pip install jupyterlab
jupyter lab tutorials/getting-started.ipynb
```

Select the kernel from the environment where you installed scDECODE.
Run the cells in order with the default settings before switching to your
own files.

If you already have scDECODE installed, {download}`download just the notebook and example data <scdecode-demo.zip>`.
Extract the archive and open the notebook from its `tutorials` folder.
Keep the adjacent `examples` directory in place so the notebook can find the data.

You can also [run the quick start](quick-start.md) in a Python script or
[use the command line](command-line.md) without Jupyter.
