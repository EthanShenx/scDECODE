from io import StringIO
from xml.etree import ElementTree

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import pandas as pd
import plotnine as pn
import pytest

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
