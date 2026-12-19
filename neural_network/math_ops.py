"""Milestone B0: Explicit tensor shape checks, core math ops, and numerical gradient checking.

Every operation validates tensor dimensions explicitly and pairs a forward pass
with an analytical backward pass that can be verified against central-difference
numerical gradients.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class ShapeError(ValueError):
    """Raised when a tensor rank or dimension violates an operation contract."""


@dataclass(frozen=True)
class LayerNormCache:
    """Intermediate tensors saved during LayerNorm forward for exact backprop."""

    x_hat: FloatArray
    inv_std: FloatArray
    gamma: FloatArray


@dataclass(frozen=True)
class GradientCheckResult:
    """Quantitative comparison between analytical and numerical gradients."""

    passed: bool
    max_abs_error: float
    max_rel_error: float
    rtol: float
    atol: float


def assert_ndim(
    array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    ndim: int,
    name: str = "tensor",
) -> None:
    """Assert that ``array`` has exact rank ``ndim``."""
    if array.ndim != ndim:
        raise ShapeError(f"{name} must have {ndim} dimensions, got shape {array.shape}.")


def assert_shape(
    array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    expected: tuple[int | None, ...],
    name: str = "tensor",
) -> None:
    """Assert ``array.shape`` matches ``expected`` (``None`` matches any size on that axis)."""
    if array.ndim != len(expected):
        raise ShapeError(
            f"{name} expected rank {len(expected)} (shape {expected}), got shape {array.shape}."
        )
    for axis, (actual_dim, expected_dim) in enumerate(zip(array.shape, expected, strict=True)):
        if expected_dim is not None and actual_dim != expected_dim:
            raise ShapeError(
                f"{name} mismatch on axis {axis}: expected {expected_dim}, "
                f"got {actual_dim} (full shape {array.shape})."
            )


def assert_matmul_compatible(a: FloatArray, b: FloatArray) -> tuple[int, ...]:
    """Validate matrix multiplication compatibility ``(..., M, K) @ (..., K, N) -> (..., M, N)``."""
    if a.ndim < 2 or b.ndim < 2:
        raise ShapeError(
            f"matmul requires at least 2D tensors, got shapes {a.shape} and {b.shape}."
        )
    if a.shape[-1] != b.shape[-2]:
        raise ShapeError(
            f"matmul inner dimension mismatch: {a.shape} @ {b.shape} "
            f"(K={a.shape[-1]} != {b.shape[-2]})."
        )
    try:
        batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except ValueError as exc:
        raise ShapeError(
            f"matmul batch dimensions are not broadcastable: {a.shape[:-2]} vs {b.shape[:-2]}."
        ) from exc
    return (*batch_shape, a.shape[-2], b.shape[-1])


def matmul_forward(a: FloatArray, b: FloatArray) -> FloatArray:
    """Compute ``a @ b`` with explicit shape validation.

    Shapes:
        a: ``(..., M, K)``
        b: ``(..., K, N)``
        out: ``(..., M, N)``
    """
    expected_out = assert_matmul_compatible(a, b)
    out = np.asarray(np.matmul(a, b), dtype=np.float64)
    assert_shape(out, expected_out, name="matmul_out")
    return out


def _reduce_broadcast_grad(grad: FloatArray, target_shape: tuple[int, ...]) -> FloatArray:
    """Sum gradient axes that were broadcast during the forward pass."""
    while grad.ndim > len(target_shape):
        grad = np.asarray(grad.sum(axis=0), dtype=np.float64)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = np.asarray(grad.sum(axis=axis, keepdims=True), dtype=np.float64)
    return grad


def matmul_backward(
    grad_out: FloatArray,
    a: FloatArray,
    b: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Analytical backward pass for ``out = a @ b``.

    Shapes:
        grad_out: ``(..., M, N)``
        a: ``(..., M, K)`` -> ``grad_a`` has shape ``a.shape``
        b: ``(..., K, N)`` -> ``grad_b`` has shape ``b.shape``
    """
    expected_out = assert_matmul_compatible(a, b)
    assert_shape(grad_out, expected_out, name="grad_out")

    raw_grad_a = np.asarray(np.matmul(grad_out, np.swapaxes(b, -1, -2)), dtype=np.float64)
    raw_grad_b = np.asarray(np.matmul(np.swapaxes(a, -1, -2), grad_out), dtype=np.float64)
    grad_a = _reduce_broadcast_grad(raw_grad_a, a.shape)
    grad_b = _reduce_broadcast_grad(raw_grad_b, b.shape)
    return grad_a, grad_b


def softmax_forward(logits: FloatArray, axis: int = -1) -> FloatArray:
    """Numerically stable softmax: ``exp(x - max(x)) / sum(exp(x - max(x)))``.

    Shapes:
        logits: ``(..., C)``
        out: ``(..., C)`` with probabilities summing to 1 along ``axis``.
    """
    if logits.ndim < 1:
        raise ShapeError(f"softmax requires at least 1D tensor, got shape {logits.shape}.")
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=axis, keepdims=True)
    return np.asarray(probs, dtype=np.float64)


def softmax_backward(grad_out: FloatArray, probs: FloatArray, axis: int = -1) -> FloatArray:
    """Analytical backward pass for softmax: ``p * (g - sum(g * p))``.

    Shapes:
        grad_out, probs, grad_logits: ``(..., C)``
    """
    assert_shape(grad_out, probs.shape, name="grad_out")
    dot = np.sum(grad_out * probs, axis=axis, keepdims=True)
    return np.asarray(probs * (grad_out - dot), dtype=np.float64)


def cross_entropy_forward(logits: FloatArray, targets: IntArray) -> float:
    """Mean cross-entropy loss using the log-sum-exp trick.

    Shapes:
        logits: ``(N, V)`` unnormalized class scores
        targets: ``(N,)`` integer class indices in ``[0, V)``
    """
    assert_ndim(logits, 2, name="logits")
    assert_shape(targets, (logits.shape[0],), name="targets")
    batch_size, vocab_size = logits.shape
    if batch_size == 0:
        raise ShapeError("cross_entropy requires non-empty batch (N >= 1).")
    if int(np.min(targets)) < 0 or int(np.max(targets)) >= vocab_size:
        raise ValueError(f"targets must be in [0, {vocab_size - 1}].")

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
    correct_logits = shifted[np.arange(batch_size), targets]
    losses = log_sum_exp - correct_logits
    return float(np.mean(losses))


def cross_entropy_backward(logits: FloatArray, targets: IntArray) -> FloatArray:
    """Analytical gradient of mean cross-entropy w.r.t. ``logits``: ``(softmax - y) / N``.

    Shapes:
        logits: ``(N, V)``
        targets: ``(N,)``
        grad_logits: ``(N, V)``
    """
    assert_ndim(logits, 2, name="logits")
    assert_shape(targets, (logits.shape[0],), name="targets")
    batch_size = logits.shape[0]
    probs = softmax_forward(logits, axis=-1)
    grad = probs.copy()
    grad[np.arange(batch_size), targets] -= 1.0
    grad /= float(batch_size)
    return np.asarray(grad, dtype=np.float64)


def layer_norm_forward(
    x: FloatArray,
    gamma: FloatArray,
    beta: FloatArray,
    *,
    eps: float = 1e-5,
) -> tuple[FloatArray, LayerNormCache]:
    """Layer normalization over the last dimension ``D``.

    Shapes:
        x: ``(..., D)``
        gamma: ``(D,)``
        beta: ``(D,)``
        out: ``(..., D)``
    """
    if x.ndim < 1:
        raise ShapeError(f"layer_norm requires at least 1D input, got shape {x.shape}.")
    feature_dim = x.shape[-1]
    assert_shape(gamma, (feature_dim,), name="gamma")
    assert_shape(beta, (feature_dim,), name="beta")

    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = np.asarray(1.0 / np.sqrt(var + eps), dtype=np.float64)
    x_hat = np.asarray((x - mean) * inv_std, dtype=np.float64)
    out = np.asarray(x_hat * gamma + beta, dtype=np.float64)
    return out, LayerNormCache(x_hat=x_hat, inv_std=inv_std, gamma=gamma)


def layer_norm_backward(
    grad_out: FloatArray,
    cache: LayerNormCache,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Analytical backward pass for LayerNorm.

    Shapes:
        grad_out: ``(..., D)``
        grad_x: ``(..., D)``
        grad_gamma, grad_beta: ``(D,)``
    """
    assert_shape(grad_out, cache.x_hat.shape, name="grad_out")
    reduce_axes = tuple(range(grad_out.ndim - 1))
    feature_dim = float(grad_out.shape[-1])

    grad_gamma = np.asarray(np.sum(grad_out * cache.x_hat, axis=reduce_axes), dtype=np.float64)
    grad_beta = np.asarray(np.sum(grad_out, axis=reduce_axes), dtype=np.float64)

    dx_hat = grad_out * cache.gamma
    sum_dx_hat = np.sum(dx_hat, axis=-1, keepdims=True)
    sum_dx_hat_xhat = np.sum(dx_hat * cache.x_hat, axis=-1, keepdims=True)
    grad_x = (
        cache.inv_std
        / feature_dim
        * (feature_dim * dx_hat - sum_dx_hat - cache.x_hat * sum_dx_hat_xhat)
    )
    return np.asarray(grad_x, dtype=np.float64), grad_gamma, grad_beta


def numerical_gradient(
    fn: Callable[[FloatArray], float],
    x: FloatArray,
    *,
    eps: float = 1e-6,
) -> FloatArray:
    """Compute central-difference numerical gradient ``(f(x+eps) - f(x-eps)) / (2*eps)``."""
    grad = np.zeros_like(x, dtype=np.float64)
    x_work = x.astype(np.float64, copy=True)

    for idx in np.ndindex(x_work.shape):
        original = float(x_work[idx])

        x_work[idx] = original + eps
        pos = fn(x_work)

        x_work[idx] = original - eps
        neg = fn(x_work)

        x_work[idx] = original
        grad[idx] = (pos - neg) / (2.0 * eps)

    return grad


def check_gradients(
    analytical: FloatArray,
    numerical: FloatArray,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> GradientCheckResult:
    """Compare analytical and numerical gradients element-wise."""
    assert_shape(analytical, numerical.shape, name="analytical_grad")
    abs_diff = np.abs(analytical - numerical)
    denom = np.maximum(np.abs(analytical) + np.abs(numerical), 1e-12)
    rel_diff = abs_diff / denom

    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    max_rel = float(np.max(rel_diff)) if rel_diff.size else 0.0
    passed = bool(np.allclose(analytical, numerical, rtol=rtol, atol=atol))

    return GradientCheckResult(
        passed=passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        rtol=rtol,
        atol=atol,
    )
