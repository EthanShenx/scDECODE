"""Stage the existing notebook and its four synthetic inputs for the book."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

book = Path(__file__).resolve().parent
root = book.parent
source = root / "tutorials/getting-started.ipynb"
notebook = json.loads(source.read_text(encoding="utf-8"))
repo = "https://github.com/EthanShenx/scDECODE"
notebook["metadata"]["source_url"] = f"{repo}/blob/main/tutorials/getting-started.ipynb"
notebook["metadata"]["edit_url"] = f"{repo}/edit/main/tutorials/getting-started.ipynb"
notebook["metadata"]["downloads"] = [
    {"file": "scdecode-demo.zip", "title": "Notebook and example data"},
    {"file": "python.ipynb", "title": "Notebook only"},
]

# Keep the notebook runnable in a standalone download. Its original relative
# links to GitHub guides and local results don't exist on a static host.
for cell in notebook["cells"]:
    if cell["cell_type"] == "markdown":
        cell["source"] = [
            line.replace("(../docs/", f"({repo}/blob/main/docs/")
            .replace("python -m pip install -e . ", f"python -m pip install git+{repo}.git ")
            .replace("From the scDECODE checkout", "From the extracted demo folder")
            for line in cell["source"]
        ]
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        if "../results/h5ad-workflow/" in "".join(data.get("text/markdown", [])):
            data["text/markdown"] = [
                "Running this cell creates local links to the files in `results/h5ad-workflow/`."
            ]

staged = book / "python.ipynb"
staged.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
with ZipFile(book / "scdecode-demo.zip", "w", compression=ZIP_DEFLATED) as archive:
    archive.write(staged, source.relative_to(root))
    for name in ("config.json", "species-a.h5ad", "species-b.h5ad", "orthologs.tsv"):
        path = root / "examples/demo" / name
        archive.write(path, path.relative_to(root))
