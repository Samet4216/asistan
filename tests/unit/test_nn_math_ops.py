"""Unit tests for Milestone B0: tensor shape assertions, ops, and numerical gradcheck."""

from __future__ import annotations

import math

import numpy as np
import pytest

from neural_network.math_ops import (
    FloatArray,
    ShapeError,
    assert_matmul_compatible,
    assert_ndim,
    assert_shape,
    check_gradients,
    cross_entropy_backward,
    cross_entropy_forward,
    layer_norm_backward,
    layer_norm_forward,
    matmul_backward,
    matmul_forward,
    numerical_gradient,
    softmax_backward,
    softmax_forward,
)


def test_shape_assertions_validate_and_reject_mismatches() -> None:
    """Verify explicit tensor rank, shape, and matmul compatibility guards."""
    a = np.zeros((2, 3, 4), dtype=np.float64)
    b = np.zeros((2, 4, 5), dtype=np.float64)

    assert_ndim(a, 3, name="a")
    assert_shape(a, (2, None, 4), name="a")
    assert assert_matmul_compatible(a, b) == (2, 3, 5)

    with pytest.raises(ShapeError):
        assert_ndim(a, 2, name="a")
    with pytest.raises(ShapeError):
        assert_shape(a, (2, 3, 9), name="a")
    with pytest.raises(ShapeError, match="inner dimension mismatch"):
        assert_matmul_compatible(a, np.zeros((2, 7, 5), dtype=np.float64))


def test_matmul_backward_matches_numerical_gradient_batched() -> None:
    """Verify analytical matmul gradients on batched 3D tensors via finite differences."""
    rng = np.random.default_rng(42)
    a: FloatArray = rng.normal(size=(2, 3, 4))
    b: FloatArray = rng.normal(size=(1, 4, 5))  # tests batch broadcasting too
    weights: FloatArray = rng.normal(size=(2, 3, 5))

    out = matmul_forward(a, b)
    assert out.shape == (2, 3, 5)

    grad_a, grad_b = matmul_backward(weights, a, b)

    num_a = numerical_gradient(lambda x: float(np.sum(matmul_forward(x, b) * weights)), a)
    num_b = numerical_gradient(lambda y: float(np.sum(matmul_forward(a, y) * weights)), b)

    res_a = check_gradients(grad_a, num_a)
    res_b = check_gradients(grad_b, num_b)
    assert res_a.passed, res_a
    assert res_b.passed, res_b


def test_softmax_numerical_stability_and_backward_gradcheck() -> None:
    """Verify max-shifted softmax avoids overflow and backward matches numerical grad."""
    huge_logits: FloatArray = np.array([[1000.0, 1001.0, 999.0]], dtype=np.float64)
    probs_huge = softmax_forward(huge_logits)
    assert np.isfinite(probs_huge).all()
    assert np.isclose(np.sum(probs_huge), 1.0)

    rng = np.random.default_rng(7)
    logits: FloatArray = rng.normal(size=(3, 6))
    upstream: FloatArray = rng.normal(size=(3, 6))

    probs = softmax_forward(logits)
    grad_logits = softmax_backward(upstream, probs)
    num_logits = numerical_gradient(
        lambda x: float(np.sum(softmax_forward(x) * upstream)),
        logits,
    )

    res = check_gradients(grad_logits, num_logits)
    assert res.passed, res


def test_cross_entropy_uniform_loss_and_backward_gradcheck() -> None:
    """Verify uniform logits yield ln(V) loss and backward matches numerical grad."""
    vocab_size = 8
    uniform_logits: FloatArray = np.zeros((4, vocab_size), dtype=np.float64)
    targets = np.array([0, 3, 5, 7], dtype=np.int64)

    uniform_loss = cross_entropy_forward(uniform_logits, targets)
    assert math.isclose(uniform_loss, math.log(vocab_size), rel_tol=1e-7)

    rng = np.random.default_rng(13)
    logits: FloatArray = rng.normal(size=(4, vocab_size))
    grad = cross_entropy_backward(logits, targets)
    num_grad = numerical_gradient(lambda x: cross_entropy_forward(x, targets), logits)

    res = check_gradients(grad, num_grad)
    assert res.passed, res


def test_layer_norm_backward_gradcheck_for_input_gamma_and_beta() -> None:
    """Verify LayerNorm analytical gradients for x, gamma, and beta."""
    rng = np.random.default_rng(99)
    x: FloatArray = rng.normal(size=(2, 3, 5))
    gamma: FloatArray = rng.normal(loc=1.0, scale=0.2, size=(5,))
    beta: FloatArray = rng.normal(scale=0.2, size=(5,))
    upstream: FloatArray = rng.normal(size=(2, 3, 5))

    out, cache = layer_norm_forward(x, gamma, beta)
    assert out.shape == x.shape

    grad_x, grad_gamma, grad_beta = layer_norm_backward(upstream, cache)

    num_x = numerical_gradient(
        lambda inp: float(np.sum(layer_norm_forward(inp, gamma, beta)[0] * upstream)),
        x,
    )
    num_gamma = numerical_gradient(
        lambda g: float(np.sum(layer_norm_forward(x, g, beta)[0] * upstream)),
        gamma,
    )
    num_beta = numerical_gradient(
        lambda b: float(np.sum(layer_norm_forward(x, gamma, b)[0] * upstream)),
        beta,
    )

    assert check_gradients(grad_x, num_x).passed
    assert check_gradients(grad_gamma, num_gamma).passed
    assert check_gradients(grad_beta, num_beta).passed
