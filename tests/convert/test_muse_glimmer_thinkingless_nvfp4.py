"""Recipe-level tests for the Thinkingless NVFP4 Muse Glimmer recipe."""

import pytest

from tools.convert import muse_glimmer_thinkingless_nvfp4 as t
from tools.convert import thinkingless_adapter as ta
from tools.convert.methods import import_encoded, nvfp4_mse


def test_patched_set_is_exactly_the_adapter_layers():
    assert len(ta.PATCHED) == 11
    assert {logical for logical, _, _ in ta.PATCHED} == {
        f"text/layers/{i}/attention/output" for i in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    } | {"text/layers/51/attention/gate"}
    assert t._PATCHED_LOGICALS == {logical for logical, _, _ in ta.PATCHED}


def test_recipe_constants():
    assert t.RECIPE == "muse_glimmer_1_5_thinkingless_nvfp4"
    assert t.PRECISION == "nvfp4_modelopt"


@pytest.mark.parametrize("logical", [
    "text/layers/3/attention/output",
    "text/layers/39/attention/output",
    "text/layers/51/attention/gate",
])
def test_method_for_patched_logicals_is_nvfp4_mse(logical):
    assert t._method_for(logical) is nvfp4_mse


@pytest.mark.parametrize("logical", [
    "text/layers/0/attention/query",
    "text/layers/3/attention/gate",
    "text/layers/51/attention/output",
    "text/layers/0/mlp/gate",
    "text/token_embedding",
    "text/output_head",
])
def test_method_for_unpatched_logicals_is_import_encoded(logical):
    assert t._method_for(logical) is import_encoded


def test_patched_delta_lookup():
    deltas = {logical: f"delta:{logical}" for logical, _, _ in ta.PATCHED}
    assert t._patched_delta(deltas, "text/layers/7/attention/output") == "delta:text/layers/7/attention/output"
    assert t._patched_delta(deltas, "text/layers/0/attention/query") is None
