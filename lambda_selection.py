"""Choosing the regularization weight without the ground truth (add-on).

Two classical rules that use only the data y, the blur K and the noise level sigma:

  * Discrepancy principle (Morozov): choose lambda so that the residual matches
    the noise,  ||K x_lam - y||^2 = tau * n * sigma^2,  n = number of pixel values.
    For a convex prior the residual grows with lambda, so this is root-finding in
    log lambda.

  * SURE (Stein's unbiased risk estimate): choose lambda minimizing an unbiased
    estimate of the prediction risk E||K(x_lam - x)||^2,
        SURE(lam) = ||y - K x_lam||^2 - n sigma^2 + 2 sigma^2 div_y(K x_lam),
    with the divergence estimated from one extra solve on randomly perturbed data
    (Monte-Carlo SURE, Ramani, Blu and Unser, 2008).

Both are evaluated on the same lambda grid as the oracle, and the chosen value is
refined between grid points before a final solve.
"""

import numpy as np
import torch

from deblur_priors import psnr


def blur(x, H):
    return torch.fft.ifft2(H * torch.fft.fft2(x)).real


def sweep(y, H, solve, lambdas, sigma, eps=1e-3, seed=2026, x_gt=None):
    """Solve at every lambda and record what the two rules (and the oracle) need.

    :param solve: function (data, lam) -> estimate x_lam.
    :param eps: size of the random perturbation used for the Monte-Carlo divergence.
    :param seed: seed of the random probe. It must differ from the seed that drew the noise
        (the experiments use torch.manual_seed(0)): with the same seed the probe would be the
        noise itself, not an independent direction, and the divergence estimate is biased.
    :return: list of dicts with lambda, residual, sure, x_hat, and with x_gt also psnr and
        the true prediction risk ||K(x_lam - x)||^2 that SURE estimates.
    """
    n = y.numel()
    generator = torch.Generator().manual_seed(seed)
    probe = torch.randn(y.shape, generator=generator, dtype=y.dtype).to(y.device)
    rows = []
    for lam in lambdas:
        x_hat = solve(y, float(lam))
        kx = blur(x_hat, H)
        kx_probe = blur(solve(y + eps * probe, float(lam)), H)
        divergence = (probe * (kx_probe - kx)).sum().item() / eps
        residual = ((kx - y) ** 2).sum().item()
        row = {"lambda": float(lam), "residual": residual, "x_hat": x_hat,
               "sure": residual - n * sigma**2 + 2 * sigma**2 * divergence}
        if x_gt is not None:
            row["psnr"] = psnr(x_hat, x_gt).item()
            row["risk"] = ((kx - blur(x_gt, H)) ** 2).sum().item()
        rows.append(row)
    return rows


def discrepancy_lambda(rows, target):
    """lambda where the residual reaches the target, interpolated linearly in log lambda.

    Returns (lambda, at_edge); at_edge is True when the target lies outside the grid.
    """
    logs = np.log([r["lambda"] for r in rows])
    residuals = np.array([r["residual"] for r in rows])
    above = np.nonzero(residuals >= target)[0]
    if len(above) == 0:
        return rows[-1]["lambda"], True
    i = above[0]
    if i == 0:
        return rows[0]["lambda"], True
    t = (target - residuals[i - 1]) / (residuals[i] - residuals[i - 1])
    return float(np.exp(logs[i - 1] + t * (logs[i] - logs[i - 1]))), False


def sure_lambda(rows):
    """Grid minimizer of SURE, refined by a parabola through it and its neighbours in log lambda.

    Returns (lambda, at_edge).
    """
    values = np.array([r["sure"] for r in rows])
    i = int(np.argmin(values))
    if i in (0, len(rows) - 1):
        return rows[i]["lambda"], True
    logs = np.log([rows[j]["lambda"] for j in (i - 1, i, i + 1)])
    a, b, _ = np.polyfit(logs, values[i - 1 : i + 2], 2)
    best = logs[1] if a <= 0 else float(np.clip(-b / (2 * a), logs[0], logs[2]))
    return float(np.exp(best)), False


def oracle_lambda(rows):
    """Grid lambda with the best PSNR against the ground truth (the reference choice)."""
    i = int(np.argmax([r["psnr"] for r in rows]))
    return rows[i]["lambda"], i in (0, len(rows) - 1)
