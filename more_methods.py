"""Classical deblurring methods to compare with the MAP priors in deblur_priors.py.

All assume deepinv's BlurFFT (circular blur), Gaussian noise and images in [0, 1]:
  - inverse filter: least squares (ML) with no prior,
  - Wiener filter: the LMMSE estimate for a given image power spectrum,
  - Landweber and Richardson-Lucy: iterative ML, regularized only by stopping early,
  - unsupervised Wiener-Hunt (scikit-image): posterior mean with the noise and prior
    precisions estimated by a Gibbs sampler,
  - l1 sparsity in an undecimated Haar wavelet frame, solved by ADMM,
  - plug-and-play with a non-local means denoiser in place of an explicit prior.
"""

import math
import time

import numpy as np
import torch
from skimage.restoration import denoise_nl_means, unsupervised_wiener

from deblur_priors import psnr, transfer_function

fft2, ifft2 = torch.fft.fft2, torch.fft.ifft2


def blur_transfer(physics, y):
    """Transfer function H of the circular blur in ``physics``, shaped like y."""
    return transfer_function(physics.A, y.shape, y.device, y.dtype)


def inverse_filter(y, H, eps=1e-12):
    """X = Y / H: the least-squares (ML) estimate with no prior."""
    return ifft2(H.conj() * fft2(y) / (H.abs() ** 2).clamp_min(eps)).real


def wiener_filter(y, H, power_spectrum, sigma):
    """LMMSE estimate X = conj(H) S Y / (|H|^2 S + N sigma^2).

    S(w) = E|X(w)|^2 is the image power spectrum for the unnormalized FFT, so white
    noise of standard deviation sigma has power N sigma^2 at every frequency (N pixels).
    """
    n = y.shape[-2] * y.shape[-1]
    gain = H.conj() * power_spectrum / (H.abs() ** 2 * power_spectrum + n * sigma**2)
    return ifft2(gain * fft2(y)).real


def radial_power_spectrum(images, n_bins=128):
    """Power spectrum averaged over images, channels and rings of equal |w|.

    :param images: training images (N, C, H, W), none of which is the test image.
    :return: (H, W) estimate of E|X(w)|^2 for the Wiener filter.
    """
    power = (fft2(images).abs() ** 2).mean(dim=(0, 1))
    h, w = power.shape
    fy = torch.fft.fftfreq(h, device=images.device, dtype=images.dtype)[:, None]
    fx = torch.fft.fftfreq(w, device=images.device, dtype=images.dtype)[None, :]
    radius = torch.sqrt(fx**2 + fy**2)
    bins = (radius / radius.max() * (n_bins - 1)).round().long().flatten()
    sums = torch.zeros(n_bins, dtype=power.dtype, device=power.device).scatter_add_(0, bins, power.flatten())
    counts = torch.zeros_like(sums).scatter_add_(0, bins, torch.ones_like(power).flatten())
    return (sums / counts.clamp_min(1))[bins].reshape(h, w)


class _BestIterate:
    """Keeps the iterate with the highest PSNR (oracle early stopping), or the last one without x_gt."""

    def __init__(self, x_gt):
        self.x_gt, self.history = x_gt, []
        self.x, self.iteration, self.value = None, 0, -math.inf

    def update(self, x, iteration):
        if self.x_gt is None:
            self.x, self.iteration = x, iteration
            return
        value = psnr(x, self.x_gt).item()
        self.history.append(value)
        if value > self.value:
            self.x, self.iteration, self.value = x, iteration, value


def landweber(y, H, n_iter=500, step=1.0, x_gt=None):
    """Gradient descent on 1/2 ||A x - y||^2 starting from y.

    Left to converge, it tends to the inverse filter; the number of iterations acts as
    the regularization. With x_gt, returns the iterate with the best PSNR (oracle stopping).
    """
    Y = fft2(y)
    X = Y.clone()
    best = _BestIterate(x_gt)
    start = time.perf_counter()
    for it in range(1, n_iter + 1):
        X = X + step * H.conj() * (Y - H * X)
        best.update(ifft2(X).real, it)
    return best.x, {"psnr": best.history, "best_iter": best.iteration, "time": time.perf_counter() - start}


def richardson_lucy(y, H, n_iter=300, offset=0.25, x_gt=None):
    """Richardson-Lucy: the EM algorithm for the Poisson ML estimate, stopped early.

    Gaussian noise can make y negative, so y and x are shifted up by a constant (the blur
    keeps constants unchanged) and shifted back at the end. With x_gt, returns the iterate
    with the best PSNR (oracle stopping).
    """
    def blur(x, T):
        return ifft2(T * fft2(x)).real

    y_pos = (y + offset).clamp_min(1e-6)
    x = y_pos.clone()
    best = _BestIterate(x_gt)
    start = time.perf_counter()
    for it in range(1, n_iter + 1):
        x = x * blur(y_pos / blur(x, H).clamp_min(1e-6), H.conj())
        best.update(x - offset, it)
    return best.x, {"psnr": best.history, "best_iter": best.iteration, "time": time.perf_counter() - start}


def unsupervised_wiener_hunt(y, kernel, seed=0):
    """Wiener-Hunt deconvolution with unknown hyperparameters (Orieux et al., 2010).

    scikit-image's Gibbs sampler draws the image, the noise precision and the prior
    precision (Laplacian smoothness prior) and returns the posterior mean (MMSE). It is
    run on each color channel separately; nothing is tuned against the ground truth.
    """
    psf = kernel.squeeze().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    channels = []
    for c in range(y.shape[1]):
        estimate, _ = unsupervised_wiener(y[0, c].cpu().numpy().astype(np.float64), psf, clip=False, rng=rng)
        channels.append(estimate)
    return torch.from_numpy(np.stack(channels)[None]).to(y.dtype).to(y.device)


def haar_frame(shape, levels=3, device="cpu", dtype=torch.float32):
    """Transfer functions of an undecimated (shift-invariant) Haar wavelet frame.

    Returns a complex tensor (3 * levels + 1, H, W): three detail bands per level, then the
    coarse approximation. The bands satisfy sum_k |F_k(w)|^2 = 1 (a Parseval frame).
    """
    h, w = shape
    wy = 2 * math.pi * torch.fft.fftfreq(h, device=device, dtype=dtype)[:, None]
    wx = 2 * math.pi * torch.fft.fftfreq(w, device=device, dtype=dtype)[None, :]

    def low(om, scale):
        return (1 + torch.exp(-1j * om * scale)) / 2

    def high(om, scale):
        return (1 - torch.exp(-1j * om * scale)) / 2

    bands = []
    approx = torch.ones(h, w, dtype=torch.complex64 if dtype == torch.float32 else torch.complex128, device=device)
    for j in range(levels):
        s = 2**j
        ly, hy, lx, hx = low(wy, s), high(wy, s), low(wx, s), high(wx, s)
        bands += [approx * ly * hx, approx * hy * lx, approx * hy * hx]
        approx = approx * ly * lx
    bands.append(approx)
    return torch.stack(bands)


def admm_wavelet_l1(y, physics, lam, levels=3, rho=None, max_iter=500, tol=1e-5, x_gt=None):
    """MAP estimate with an l1 (Laplace) prior on Haar wavelet detail coefficients.

    Solves min_x 1/2 ||A x - y||^2 + lam * sum |detail coefficients of x| by ADMM with
    z = W x. Because the frame is Parseval (W^T W = I), the x-step divides by |H|^2 + rho;
    the z-step soft-thresholds the detail bands and leaves the coarse band alone.
    Returns (x, metrics) in the same format as ``deblur_priors.admm_deblur``.
    rho defaults to 30 * lam, which converged to the same point as smaller values, faster.
    """
    rho = 30 * lam if rho is None else rho
    H = blur_transfer(physics, y)
    F = haar_frame(y.shape[-2:], levels, y.device, y.dtype)
    hty = H.conj() * fft2(y)
    denom = H.abs() ** 2 + rho

    def analysis(X):
        return ifft2(F * X.unsqueeze(-3)).real

    x = y.clone()
    z = analysis(fft2(x))
    u = torch.zeros_like(z)
    metrics = {"psnr": [[]], "cost": [[]], "residual": [[]]}
    start = time.perf_counter()
    for it in range(max_iter):
        x_prev = x
        X = (hty + rho * (F.conj() * fft2(z - u)).sum(dim=-3)) / denom
        x = ifft2(X).real
        coeffs = analysis(X)
        v = coeffs + u
        z = v.clone()
        z[..., :-1, :, :] = v[..., :-1, :, :].sign() * (v[..., :-1, :, :].abs() - lam / rho).clamp_min(0)
        u = v - z

        residual = ((x - x_prev).norm() / x_prev.norm()).item()
        data = 0.5 * (ifft2(H * X).real - y).pow(2).sum()
        cost = data + lam * coeffs[..., :-1, :, :].abs().sum()
        metrics["residual"][0].append(residual)
        metrics["cost"][0].append(cost.item())
        if x_gt is not None:
            metrics["psnr"][0].append(psnr(x, x_gt).item())
        if residual < tol:
            break
    metrics["time"] = time.perf_counter() - start
    metrics["iterations"] = it + 1
    return x, metrics


def pnp_nlm(y, physics, sigma, strength=0.2, n_iter=24, sigma_max=0.2, sigma_end=None, x_gt=None):
    """Plug-and-play half-quadratic splitting with a non-local means denoiser.

    Alternates a least-squares step, x = argmin ||A x - y||^2 + mu_k ||x - z||^2 (one FFT
    solve), with z = NLM(x) at noise level sigma_k. sigma_k falls geometrically from
    sigma_max to sigma_end and mu_k = strength * sigma^2 / sigma_k^2, as in DPIR
    (Zhang et al., 2021). No explicit prior is written down: the denoiser plays its role.
    sigma_end defaults to 2 * sigma: annealing all the way to sigma let noise amplified by
    the least-squares step through, and 2 * sigma did best on Set3C.
    """
    sigma_end = 2 * sigma if sigma_end is None else sigma_end
    H = blur_transfer(physics, y)
    hty = H.conj() * fft2(y)
    z = y.clone()
    history = []
    start = time.perf_counter()
    for s in np.geomspace(sigma_max, sigma_end, n_iter):
        mu = strength * sigma**2 / s**2
        x = ifft2((hty + mu * fft2(z)) / (H.abs() ** 2 + mu)).real
        image = x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy().astype(np.float64)
        gray = image.shape[-1] == 1
        denoised = denoise_nl_means(image[..., 0] if gray else image, h=0.8 * s, sigma=s, patch_size=5,
                                    patch_distance=6, fast_mode=True, channel_axis=None if gray else -1)
        denoised = denoised[..., None] if gray else denoised
        z = torch.from_numpy(denoised).permute(2, 0, 1)[None].to(y.dtype).to(y.device)
        if x_gt is not None:
            history.append(psnr(z, x_gt).item())
    return z, {"psnr": history, "time": time.perf_counter() - start}
