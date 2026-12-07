from io import StringIO
from xml.etree import ElementTree

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import pandas as pd
import plotnine as pn
import pytest

from scdecode import pl, viz
from scdecode.plotting.colorbars import draw_with_colorbars
from scdecode.plotting.theme import PaletteMeta, brewer_gradient, labels, theme_scdecode


def test_native_colorbar_spans_facets_without_covering_their_labels():
    opts = {"base_size": 11, "width": 5, "height": 3.8, "dpi": 100, "caption": "Saved data"}
    table = pd.DataFrame({"panel": ["Group A", "Group B"], "x": [1, 1], "y": [1, 1],
                          "estimate": [-.5, .5]})
    palette = PaletteMeta({}, {})
    p = (pn.ggplot(table, pn.aes("x", "y", fill="estimate"))
         + pn.geom_tile() + pn.facet_grid(rows="panel")
         + brewer_gradient(palette.diverging, limits=(-.5, .5), breaks=[-.5, 0, .5],
                           name="Signed contribution")
         + theme_scdecode(opts))
    figure = draw_with_colorbars(labels(p, opts, "Example"), opts)
    try:
        figure.canvas.draw()
        *panels, colorbar = figure.axes
        bounds = Bbox.union([panel.get_position() for panel in panels])
        assert colorbar.get_position().intervaly == pytest.approx(bounds.intervaly)
        side_strips = figure.get_layout_engine().plot.theme.targets.strip_background_y
        for strip in side_strips:
            width = strip.get_window_extent(figure.canvas.get_renderer())
            assert width.transformed(figure.transFigure.inverted()).x1 < colorbar.get_position().x0
        assert colorbar.get_yticks() == pytest.approx([-.5, 0, .5])
        assert colorbar.get_ylabel() == "Signed contribution"
        assert figure.get_size_inches() == pytest.approx((5, 3.8))
        svg = StringIO()
        with mpl.rc_context({"svg.fonttype": "none"}):
            figure.savefig(svg, format="svg")
        assert "Saved data" in "".join(ElementTree.fromstring(svg.getvalue()).itertext())
    finally:
        plt.close(figure)


@pytest.mark.parametrize("component, expected", [
    ("mean", {"B", "skin", "basal", "+1", "-2", "+3"}),
    ("variability", {"A", "immune", "myeloid", "+4", "-1", "+5"}),
])
def test_rank_uses_signed_state_responses_independently_of_tissue_attribution(component, expected):
    rows = []
    for gene, cell_type, state, mean, variability in (
        ("A", "immune", "myeloid", (1, 1), (4, -1)),
        ("B", "skin", "basal", (1, -2), (0, 0)),
        ("C", "immune", "myeloid", (2, 1), (1, 2)),
    ):
        for name, (a, b) in [("mean", mean), ("variability", variability)]:
            rows.append({"comparison": "Pilot", "gene": gene, "cell_type": cell_type, "state": state,
                         "component": name, "species_a": "human", "species_b": "mouse",
                         "response_a": a, "response_b": b})
    # The separate tissue attribution would put A first even though its mean changes agree.
    attribution = [{"comparison": "Pilot", "source": "composition", "gene": "A", "estimate": 1000}]
    tables = {"responses": rows, "attribution": attribution}
    figure = pl.plot_top_discordance_genes(tables, source=() if component == "mean" else component, top_genes=1)
    try:
        labels = {item.get_text() for item in figure.findobj(mpl.text.Text)}
        assert expected | {"human", "mouse", "human − mouse", "Cell type", "Subtype", "Gene"} <= labels
    finally:
        plt.close(figure)
    with pytest.raises(viz.VisualizationError, match="choose one component"):
        pl.plot_top_discordance_genes(tables, source=["mean", "variability"])


def test_rank_row_markers_match_their_legend_and_share_the_gene_row():
    pairs = [{"comparison": "Pilot", "species_a": "human", "species_b": "mouse", "component": "mean",
              "gene": gene, "cell_type": kind, "state": subtype, "response_a": estimate, "response_b": 0}
             for gene, kind, subtype, estimate in [("G1", "skin", "basal", 3), ("G1", "immune", "myeloid", 2)]]
    custom_title = "Comparison of changes in the expression of a gene across two species in distinct cellular subtypes"
    figure = pl.plot_top_discordance_genes({"responses": pairs}, width=5.8, title=custom_title)
    try:
        figure.canvas.draw()
        type_marks, subtype_marks = [artist for artist in figure.axes[0].collections if isinstance(artist, PathCollection)]
        legend = [item for item in figure.findobj(Line2D) if item.get_marker() in ("s", "o")]
        for marks, shape in [(type_marks, "s"), (subtype_marks, "o")]:
            colors = {to_hex(color) for color in marks.get_facecolors()}
            assert len(colors) == 2
            assert colors == {to_hex(key.get_markerfacecolor()) for key in legend if key.get_marker() == shape}
        types = type_marks.get_offset_transform().transform(type_marks.get_offsets())
        subtypes = subtype_marks.get_offset_transform().transform(subtype_marks.get_offsets())
        key_spacing_pt = (subtypes[:, 0] - types[:, 0]) * 72 / figure.dpi
        assert ((key_spacing_pt > 17) & (key_spacing_pt < 19)).all()
        assert types[:, 1].tolist() == pytest.approx(subtypes[:, 1].tolist())
        assert len(set(types[:, 1])) == len(pairs)
        axis = figure.axes[0]
        gene_labels = axis.get_yticklabels()
        assert [label.get_text() for label in gene_labels] == ["G1", "G1"]
        names = [label.get_text() for label in figure.findobj(mpl.text.Text)]
        assert all(names.count(name) == 1 for name in ("skin", "immune", "basal", "myeloid"))
        renderer = figure.canvas.get_renderer()
        assert axis.bbox.width * 72 / figure.dpi / len(axis.get_xticks()) < 110
        title, = [text for text in figure.findobj(mpl.text.Text) if "Comparison of changes" in text.get_text()]
        assert "\n" in title.get_text() and " ".join(title.get_text().splitlines()) == custom_title
        assert title.get_window_extent(renderer).x1 <= figure.bbox.x1
        tick_length = axis.yaxis.get_major_ticks()[0].tick1line.get_markersize()
        tick_tip = axis.bbox.x0 - tick_length * figure.dpi / 72
        for label in gene_labels:
            box = label.get_window_extent(renderer)
            assert subtypes[:, 0].max() < box.x0 < box.x1 <= tick_tip - 6 * figure.dpi / 72
        for ticks in (axis.xaxis.get_major_ticks(), axis.yaxis.get_major_ticks()):
            assert all(tick.tick1line.get_visible() and tick.tick1line.get_markersize() > 0 for tick in ticks)
        headings = {label.get_text(): label for label in axis.texts}
        x_label = axis.get_xticklabels()[0].get_window_extent(renderer)
        tick_length = axis.xaxis.get_major_ticks()[0].tick1line.get_markersize()
        gap = (axis.bbox.y0 - x_label.y1) * 72 / figure.dpi - tick_length
        assert gap >= 5 - 1e-6
        x_text = [*axis.get_xticklabels(), *(headings[name] for name in ("Cell type", "Subtype", "Gene"))]
        for label in x_text:
            assert label.get_rotation() == 45
            box = label.get_window_extent(renderer)
            assert box.y1 == pytest.approx(x_label.y1, abs=1)
            assert 0 < box.x0 < box.x1 < figure.bbox.x1
    finally:
        plt.close(figure)


def test_rank_requires_within_state_responses():
    data = {"attribution": [{"comparison": "Pilot", "source": "overall", "gene": "A", "estimate": 1.0}]}
    with pytest.raises(viz.VisualizationError, match="paired within-subtype disease responses"):
        pl.plot_top_discordance_genes(data)

def test_equal_state_responses_report_the_null_even_with_a_large_composition_difference():
    pair = {"comparison": "Composition only", "gene": "G", "cell_type": "immune", "state": "myeloid",
            "component": "mean", "species_a": "human", "species_b": "mouse", "response_a": 3, "response_b": 3}
    figure = pl.plot_top_discordance_genes({
        "responses": [pair],
        "attribution": [{"comparison": pair["comparison"], "source": "composition", "gene": "G", "estimate": 99}],
    })
    try:
        labels = {item.get_text() for item in figure.findobj(mpl.text.Text)}
        assert "Equal within-subtype responses in both species" in labels
        assert labels.isdisjoint({"Cell type", "Subtype"})
    finally:
        plt.close(figure)
