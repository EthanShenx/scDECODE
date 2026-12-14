# Building the scDECODE tutorials

The [published book](https://ethanshenx.github.io/scDECODE/) uses Jupyter Book 2
and the MyST `book-theme` template. Edit the Markdown chapters here and use
[`myst.yml`](myst.yml) to add chapters or change the sidebar order.

## Preview locally

Use Python 3.12 and Node.js 22 with npm. Run these commands from the repository
root. The first build downloads the theme.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r book/requirements.txt
cd book
python prepare.py
jupyter-book start
```

Edit [the original notebook](../tutorials/getting-started.ipynb) to change
the Python walkthrough. Run it with the synthetic example and save the
outputs before committing. The site renders the saved outputs. Rerun
`python prepare.py` after changing the notebook or [demo files](../examples/demo/).
This stages a copy with standalone installation instructions and bundles
it with the two H5AD files, ortholog table and configuration.

## Publish

Run `BASE_URL=/scDECODE jupyter-book build --html --strict --ci` inside
`book/` to test the production build. On pushes to `main` that change
the tutorial sources, the [Pages workflow](../.github/workflows/pages.yml)
builds and deploys `book/_build/html`. You can also run it from GitHub
Actions. Leave the generated notebook, ZIP and build directory out of Git.
