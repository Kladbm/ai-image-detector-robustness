from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "analyze_stratified_results.py"
SPEC = importlib.util.spec_from_file_location("analyze_stratified_results", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_resolution_band_boundaries() -> None:
    assert MODULE.resolution_band(256, 256) == "lt_0_15mp"
    assert MODULE.resolution_band(300, 500) == "0_15_0_50mp"
    assert MODULE.resolution_band(500, 1000) == "0_15_0_50mp"
    assert MODULE.resolution_band(500001, 1) == "0_50_1_30mp"
    assert MODULE.resolution_band(1000, 1300) == "0_50_1_30mp"
    assert MODULE.resolution_band(1301, 1000) == "gt_1_30mp"


def test_wilson_interval_and_empty_group() -> None:
    low, high = MODULE.wilson_interval(5, 10)
    assert math.isclose(low, 0.236593090512564, rel_tol=1e-12)
    assert math.isclose(high, 0.7634069094874361, rel_tol=1e-12)
    empty = MODULE.proportion_record(0, 0)
    assert math.isnan(empty["value"])
    assert empty["unstable_n_lt_10"] is True


def test_average_ranks_and_spearman_with_ties() -> None:
    assert MODULE.average_ranks([10.0, 20.0, 20.0, 40.0]) == [1.0, 2.5, 2.5, 4.0]
    assert math.isclose(
        MODULE.spearman_correlation([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 20.0, 40.0]),
        1.0,
    )
    assert math.isclose(
        MODULE.spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]),
        -1.0,
    )
    assert math.isnan(MODULE.spearman_correlation([1.0, 1.0], [2.0, 3.0]))
