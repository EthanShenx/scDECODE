"""Headless Python worker for the versioned scDECODE plot request."""

from html import escape
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from .colorbars import draw_with_colorbars
from .theme import PaletteMeta, clean_text, palette_names

_MODULES = {"overall": "overall", "decomposition": "overall", "landscape": "cells",
            "attribution": "genes", "panels": "reporters", "robustness": "reporters"}
_SECTIONS = {"overall": "Disease response", "decomposition": "Source decomposition",
             "landscape": "Cellular landscape", "attribution": "Gene attribution",
             "panels": "Gene-set evaluation", "robustness": "Statistical robustness"}
_NULLABLE_NUMBERS = {
    "estimate", "lower", "upper", "share", "value", "rank_score", "magnitude", "fraction",
    "response_a", "response_b", "order", "order_a", "order_b", "x", "y", "observed",
    "reconstructed", "baseline", "size", "coverage", "improvement", "nominal", "donors",
    "fitted_low", "fitted_high", "share_low", "share_high", "interval_low", "interval_high",
    "finite_sample_low", "finite_sample_high", "direct_low", "direct_high", "direct_share_low",
    "direct_share_high", "finite_sample_share_low", "finite_sample_share_high", "confidence",
}


def build_plot(job, meta):
    renderer = job.get("renderer", job["name"])
    module_name = "population" if renderer.startswith("population-") else _MODULES[job["category"]]
    module = import_module("." + module_name, __package__)
    function = getattr(module, "sc_plot_" + renderer.replace("-", "_"))
    tables = {}
    for key, rows in job["data"].items():
        frame = pd.DataFrame.from_records(rows)
        for col in frame.select_dtypes(include=["object", "string"]):
            if col in _NULLABLE_NUMBERS and frame[col].isna().all():
                frame[col] = pd.Series(float("nan"), index=frame.index)
            else:
                frame[col] = frame[col].map(clean_text)
        tables[key] = frame
    return function(tables, meta, {**job["opts"], "name": job["name"]})


def render_job(job, meta):
    plot = build_plot(job, meta)
    dest = {fmt: Path(file) for fmt, file in job["outputs"].items()}
    directory = next(iter(dest.values())).parent
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp, mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        try:
            figure = draw_with_colorbars(plot, job["opts"])
            for fmt, path in dest.items():
                figure.savefig(Path(temp) / path.name, format=fmt, dpi=job["opts"]["dpi"], facecolor="white")
            for path in dest.values():
                (Path(temp) / path.name).replace(path)
        finally:
            plt.close("all")  # This worker owns its Matplotlib session.


def _link(path, label):
    return f'<a href="{escape(path)}">{escape(label)}</a>'


def write_gallery(path, jobs, skipped, failed, metadata):
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
            '<title>scDECODE figures</title><style>body{font:14px/1.45 system-ui;margin:auto;padding:1.5rem;'
            'max-width:78rem;background:#f7f8f9;color:#222b31}.grid{display:grid;gap:.8rem;'
            'grid-template-columns:repeat(auto-fit,minmax(min(25rem,100%),1fr))}article{min-width:0;background:white;'
            'padding:.55rem;border:1px solid #dfe4e7}img,object{display:block;width:100%;border:0}object{height:26rem}'
            'a{color:#215289}</style><h1>scDECODE figures</h1><main>']
    for category, heading in _SECTIONS.items():
        subset = [j for j in jobs if j["category"] == category and j["name"] not in failed]
        if not subset:
            continue
        html.append(f'<section id="{category}"><h2>{heading}</h2><div class="grid">')
        for job in subset:
            name = job["name"]
            title = "Cell subtype embedding" if name == "cell-state-embedding" else escape(name.replace("-", " ").title())
            html.append(f'<article aria-label="{title}">')
            prefix = f"{category}/{name}"
            formats = job["outputs"]
            preview = next((f"{prefix}.{fmt}" for fmt in ("svg", "png") if fmt in formats), None)
            if preview:
                html.append(f'<a href="{preview}"><img loading="lazy" src="{preview}" alt="{title}"></a>')
            else:
                html.append(f'<object data="{prefix}.pdf" type="application/pdf" aria-label="{title}"></object>')
            comparisons = dict.fromkeys(row["comparison"] for rows in job["data"].values() for row in rows)
            links = [_link(f"{prefix}.{fmt}", fmt.upper()) for fmt in formats]
            links += [_link(prefix + ".data.json", "Data"), _link(prefix + ".plot.json", "Configuration")]
            html.append(f'<p>{escape(", ".join(comparisons))}</p><p>{" · ".join(links)}</p></article>')
        html.append("</div></section>")
    unavailable = {**skipped, **failed}
    if unavailable:
        html.append("<h2>Unavailable plots</h2><ul>")
        html.extend(f"<li><strong>{escape(name)}</strong> {escape(reason)}</li>" for name, reason in unavailable.items())
        html.append("</ul>")
    notes = []
    for name, value in metadata.get("comparisons", {}).items():
        limitations = value.get("limitations")
        if limitations:
            description = limitations if isinstance(limitations, str) else " ".join(map(str, limitations))
            notes.append(f"<h3>{escape(name)}</h3><p>{escape(description)}</p>")
    if notes:
        html += ["<details><summary>Analysis notes</summary>", *notes, "</details>"]
    Path(path).write_text("\n".join([*html, "</main></html>"]), encoding="utf-8")


def render(request):
    jobs = request["jobs"]
    names = palette_names(jobs[0]["opts"] if jobs else {})
    failed, messages, used = {}, {}, {}
    for job in jobs:
        meta = PaletteMeta(request["levels"], job["opts"])
        name = job["name"]
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", UserWarning)
            try:
                render_job(job, meta)
            except Exception as exc:
                failed[name] = f"{type(exc).__name__}: {exc}"
            used[name] = meta.used
        if recorded:
            messages[name] = list(dict.fromkeys(str(w.message) for w in recorded))
    if request.get("gallery"):
        write_gallery(request["gallery"], jobs, request.get("skipped", {}), failed, request["metadata"])
    return {"failed": failed, "warnings": messages, "plot_palettes": used, "palettes": {},
            "palette_names": names, "python": {"version": platform.python_version(),
            "packages": {name: version(name) for name in ("plotnine", "matplotlib", "mizani", "pandas", "numpy")}}}


if __name__ == "__main__":
    request_path, response_path = map(Path, sys.argv[1:])
    try:
        response = render(json.loads(request_path.read_text(encoding="utf-8")))
    except ValueError as error:
        sys.exit(str(error))
    response_path.write_text(json.dumps(response, allow_nan=False), encoding="utf-8")
