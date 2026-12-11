"""M0.4: the original code gives the checked-in reference outputs under the installed versions."""

import importlib.util
from pathlib import Path

import torch

FIXTURES = Path(__file__).parent / "fixtures"


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_tiny_flow", FIXTURES / "make_tiny_flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_same(actual, expected, path):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_same(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, pair in enumerate(zip(actual, expected)):
            _assert_same(*pair, f"{path}/{index}")
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6, msg=path)
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-6, path


def test_reference_reproduces_fixtures():
    expected = torch.load(FIXTURES / "tiny_flow_v1.pt", weights_only=False)
    actual, _ = _load_generator().generate()
    # backbone_config holds version strings, so only numbers are compared.
    for key in ("noise_sigma", "weights", "input_ids", "labels", "cases"):
        _assert_same(actual[key], expected[key], key)
