import numpy as np
import pytest

from experiments.validation import _panel_cells
from scdecode.core import Schema
from scdecode.reporters import evaluate_reporter_panel, split_aliquots


SCHEMA = Schema(("type",), (("state",),), ("driver", "proxy", "reporter1", "reporter2"),
                ((0, 1), (2, 3)), (True,))


def test_independent_reporter_predictions_use_frozen_disjoint_biological_units():
    training = split_aliquots(*_panel_cells(27, 12, "train", 0), SCHEMA)
    validation = split_aliquots(*_panel_cells(42, 12, "test", .8), SCHEMA)
    discovery_total = [summary.counts.sum() for summary in training]
    assert sum(discovery_total) == 120 * 12 * 4
    assert all(value > 0 for value in discovery_total)
    res = evaluate_reporter_panel(training, validation, SCHEMA, (1,), ((2, 3),))
    assert res.scores["overall"]["relative_improvement"] > 0
    assert set(res.scores) == {"overall", "composition", "state", "mean", "variability", "dependence"}
    assert res.scores["state"]["relative_improvement"] is None
    with pytest.raises(ValueError, match="disjoint biological"):
        evaluate_reporter_panel(training, training, SCHEMA, (1,), ((2, 3),))
    with pytest.raises(ValueError, match="modules must be disjoint"):
        evaluate_reporter_panel(training, validation, SCHEMA, (1, 2), ((2, 3),))
