"""The source charts carry the fitted partition and the selected donor region through to artists."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scdecode.plotting.population import (
    sc_plot_population_source_forest,
    sc_plot_population_source_heatmap,
    sc_plot_population_source_waterfall,
)
from scdecode.plotting.theme import PaletteMeta


def _components(identified=True):
    keys = ["type", "within_type", "molecular_location", "molecular_variability", "molecular_dependence", "total"]
    rows = []
    for key, point in zip(keys, [.1, 0, .05, .03, .02, .2], strict=True):
        interval = [point, point] if identified else [point, point + .04]
        rows.append(dict(key=key, label=key, comparison="Human and mouse", is_leaf=key != "total", leaf_count=5,
                         estimate=point if identified else None, fitted_low=interval[0], fitted_high=interval[1],
                         share=100*point/.2 if identified else None, share_low=100*point/.2,
                         share_high=min(100, 100*interval[1]/.2), confidence=.9, interval_method="Finite-sample",
                         interval_low=0., interval_high=1., finite_sample_low=0., finite_sample_high=1.,
                         direct_low=.01, direct_high=.22, finite_sample_share_low=None, finite_sample_share_high=None,
                         direct_share_low=10., direct_share_high=90.))
    return {"population_components": pd.DataFrame(rows)}


def _render(function, data, **opts):
    return function(data, PaletteMeta({}, {}), dict(width=9, height=4.3, base_size=10, **opts))


@pytest.mark.parametrize(("share", "bounds"), [(False, [.01, .22]), (True, [10., 90.])])
def test_forest_selects_the_same_donor_family_on_both_scales(share, bounds):
    fig = _render(sc_plot_population_source_forest, _components(), statistic="direct", view="share" if share else None)
    assert len(fig.axes) == 2
    assert "90% direct donor interval" in fig.axes[1].get_xlabel()
    assert all(list(line.get_xdata()) == bounds for line in fig.axes[1].lines)
    assert len(fig.axes[1].lines) == 5
    plt.close(fig)


def test_undefined_donor_percentages_do_not_create_zero_or_midpoint_markers():
    fig = _render(sc_plot_population_source_forest, _components(), view="share")
    fitted, donor = fig.axes
    assert len(fitted.lines) == 5 and not donor.lines
    assert donor.get_title() == "Donor shares unavailable"
    assert [item.get_text() for item in donor.texts] == ["Unavailable"]*5
    plt.close(fig)


def test_waterfall_requires_identified_unfiltered_components_of_the_reported_total():
    data = _components()
    fig = _render(sc_plot_population_source_waterfall, data)
    # The zero component is a tick at its cumulative position. The grand total starts at zero.
    bars = fig.axes[0].patches
    assert np.allclose([bar.get_x() for bar in bars], [0, .1, .15, .18, 0])
    assert np.allclose([bar.get_width() for bar in bars], [.1, .05, .03, .02, .2])
    plt.close(fig)
    for filtered in (_components(False), {k: v.iloc[[0, 1]] for k, v in data.items()}):
        fig = _render(sc_plot_population_source_waterfall, filtered)
        assert not fig.axes[0].patches and "fitted bounds" in fig.axes[0].get_xlabel()
        plt.close(fig)


def test_heatmap_shows_each_mapping_and_bound_within_a_common_color_scale():
    data = pd.DataFrame(
        [dict(comparison="A vs B", mapping=mapping, level="state", cell_type="T", state_label=label,
              key="molecular_location", estimate=None, fitted_low=lo, fitted_high=hi)
         for mapping, label, lo, hi in (("one", "T / x", .03, .09), ("two", "T / y", 0., .07))]
    )
    fig = _render(sc_plot_population_source_heatmap, {"population_locations": data})
    panels = [ax for ax in fig.axes if ax.images]
    assert [ax.images[0].get_array()[0, 0] for ax in panels] == pytest.approx([.03, .09, 0., .07])
    assert all(ax.images[0].get_clim() == (0., .09) for ax in panels)
    assert [ax.get_yticklabels()[0].get_text() for ax in panels[::2]] == ["T / x", "T / y"]
    assert "one" in panels[0].get_title(loc="left") and "two" in panels[2].get_title(loc="left")
    plt.close(fig)
