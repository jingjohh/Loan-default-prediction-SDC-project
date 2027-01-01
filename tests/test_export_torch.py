"""Tests for the TorchScript scoring module (no Spark required)."""

from __future__ import annotations

import torch

from src.export_torch import LoanDefaultScorer, jit_script


def _load(path):
    try:
        return torch.jit.load(path)
    except AttributeError:  # some builds do not re-export load from torch.jit
        from torch.jit._serialization import load

        return load(path)


def _linear_module() -> LoanDefaultScorer:
    # 3 numeric features + one-hot blocks of width 2 and 1.
    ohe = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    return LoanDefaultScorer(
        ohe_matrix=ohe,
        ohe_offsets=[0, 3],
        ohe_dims=[2, 1],
        numeric_mean=torch.zeros(3),
        numeric_std=torch.ones(3),
        use_scaler=True,
        is_linear=True,
        linear_weights=torch.ones(6),
        linear_intercept=0.0,
        tree_feature=torch.zeros((1, 1), dtype=torch.long),
        tree_threshold=torch.zeros((1, 1)),
        tree_left=torch.zeros((1, 1), dtype=torch.long),
        tree_right=torch.zeros((1, 1), dtype=torch.long),
        tree_value=torch.zeros((1, 1)),
        tree_root=torch.zeros((1, 1), dtype=torch.long),
        sum_trees=False,
        apply_sigmoid=True,
        max_depth=1,
        tree_init=0.0,
        prob_scale=1.0,
        prob_bias=0.0,
    )


def _tree_module(apply_sigmoid: bool = True) -> LoanDefaultScorer:
    # Two identical depth-1 trees: split at 0.5, leaves 0.2 / 0.8.
    n_trees, n_nodes = 2, 3
    return LoanDefaultScorer(
        ohe_matrix=torch.zeros((1, 1)),
        ohe_offsets=[],
        ohe_dims=[],
        numeric_mean=torch.zeros(1),
        numeric_std=torch.ones(1),
        use_scaler=False,
        is_linear=False,
        linear_weights=torch.zeros(1),
        linear_intercept=0.0,
        tree_feature=torch.zeros((n_nodes, n_trees), dtype=torch.long),
        tree_threshold=torch.full((n_nodes, n_trees), 0.5),
        tree_left=torch.tensor([[1, 1], [1, 1], [2, 2]]),
        tree_right=torch.tensor([[2, 2], [2, 2], [2, 2]]),
        tree_value=torch.tensor([[0.0, 0.0], [0.2, 0.2], [0.8, 0.8]]),
        tree_root=torch.zeros((1, n_trees), dtype=torch.long),
        sum_trees=False,
        apply_sigmoid=apply_sigmoid,
        max_depth=2,
        tree_init=0.0,
        prob_scale=1.0,
        prob_bias=0.0,
    )


def test_linear_module_is_scriptable_and_exact():
    module = jit_script(_linear_module())
    numeric = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    categorical = torch.tensor([[0, 0], [2, 1]])
    out = module(numeric, categorical)
    expected = torch.sigmoid(torch.tensor([2.0, 3.0]))
    assert torch.allclose(out, expected, atol=1e-6)


def test_tree_module_is_scriptable_and_exact():
    module = jit_script(_tree_module())
    numeric = torch.tensor([[0.2], [0.9]])
    empty = torch.zeros((2, 0), dtype=torch.long)
    out = module(numeric, empty)
    expected = torch.sigmoid(torch.tensor([0.2, 0.8]))
    assert torch.allclose(out, expected, atol=1e-6)


def test_tree_module_identity_output():
    module = jit_script(_tree_module(apply_sigmoid=False))
    numeric = torch.tensor([[0.2], [0.9]])
    empty = torch.zeros((2, 0), dtype=torch.long)
    out = module(numeric, empty)
    assert torch.allclose(out, torch.tensor([0.2, 0.8]), atol=1e-6)


def test_platt_calibration_branch():
    module = _linear_module()
    module.apply_platt = True
    module.platt_scale = 0.5
    module.platt_bias = 0.1
    scripted = jit_script(module)
    numeric = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    categorical = torch.tensor([[0, 0], [2, 1]])
    raw = torch.sigmoid(torch.tensor([2.0, 3.0]))
    clipped = raw.clamp(1e-7, 1 - 1e-7)
    expected = torch.sigmoid(0.5 * torch.log(clipped / (1 - clipped)) + 0.1)
    assert torch.allclose(scripted(numeric, categorical), expected, atol=1e-6)


def test_save_and_load_roundtrip(tmp_path):
    module = jit_script(_tree_module())
    path = tmp_path / "scorer.pt"
    module.save(str(path))
    loaded = _load(str(path))
    numeric = torch.tensor([[0.2], [0.9]])
    empty = torch.zeros((2, 0), dtype=torch.long)
    assert torch.allclose(loaded(numeric, empty), module(numeric, empty), atol=1e-7)
